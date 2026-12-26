# SPDX-License-Identifier: Apache-2.0
"""Unified multi-format model loader (`--load-format qwen4_ext`) for Qwen4-35B-A3B.

Supports exact load-time BF16 reconstruction (zero re-quantization, native vLLM FusedMoE + CUDA graphs +
0-VRAM CPU-offloaded Engram) for:
  1. `qwen4_fitq`       : FITQ 1.0 `.fitq` (e.g. `aktor-lab/Qwen4-35B-A3B-FITQ-*`)
  2. `qwen4_sushi_stq`  : Sushi-STQ safetensors packs (`beamster/Qwen4-35B-A3B-Sushi-STQ-*`)
  3. `qwen4_basalt_stq` : Basalt v2 MoE STQ `.basalt` (`florian862-art/Qwen4-35B-A3B-STQ-Basalt`)
"""
from __future__ import annotations

import json
import mmap
import os
import re
import shutil
import struct
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open

from ..glimmer_formats.cuda_ops import FITQ_CODE_TO_ID
from ..weights_adapter.qwen35 import qwen35_v_head_permutations
from ..weights_adapter.qwen4 import QWEN4_GEMMA_NORM_SUFFIXES, qwen4_name_map
from .stq_tables import (
    decode_stq_matrix_bf16,
    dequant_ggml_iq4_nl_rows,
    dequant_ggml_q8_0_rows,
    fwht_sign_apply,
    mlx_affine_dequant_bf16,
)

try:
    from vllm.config import LoadConfig, VllmConfig
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    _HAS_VLLM = True
except ImportError:
    _HAS_VLLM = False
    BaseModelLoader = object  # type: ignore[assignment,misc]
    LoadConfig = Any  # type: ignore[assignment,misc]
    VllmConfig = Any  # type: ignore[assignment,misc]


def _is_qwen4_fitq(fitq_path: Path) -> bool:
    try:
        with fitq_path.open("rb") as f:
            magic, ver, jlen = struct.unpack("<4sIQ", f.read(16))
            if magic != b"FITQ" or ver != 1:
                return False
            # Peek first 16 KB of JSON header for Qwen4 markers (`qwen4x` or `experts_per_token`)
            peek = f.read(min(jlen, 16384)).decode("utf-8", "ignore")
            return ("qwen4" in peek.lower()) or ('"experts_per_token"' in peek)
    except Exception:
        return False


def _is_qwen4_basalt(basalt_path: Path) -> bool:
    try:
        with basalt_path.open("rb") as f:
            hdr = f.read(4096)
            if len(hdr) < 64 or hdr[:8] != b"BASALTMF":
                return False
            ver, nent = struct.unpack_from("<II", hdr, 8)
            if ver != 2:
                return False
            names = set()
            for i in range(nent):
                o = 64 + i * 128
                if o + 80 > len(hdr):
                    break
                names.add(hdr[o : o + 64].split(b"\x00", 1)[0].decode("utf-8", "ignore"))
            return "experts.layout" in names and "hc_fp8" in names
    except Exception:
        return False


def detect_qwen4_ext_format(path: str | Path) -> tuple[str, Path] | None:
    """Return `(format_name, resolved_path)` if `path` is a Qwen4 extended format."""
    p = Path(str(path)).expanduser()
    if p.is_file():
        suf = p.suffix.lower()
        if suf == ".fitq" and _is_qwen4_fitq(p):
            return ("qwen4_fitq", p)
        if suf == ".basalt" and _is_qwen4_basalt(p):
            return ("qwen4_basalt_stq", p)
        return None
    if not p.is_dir():
        return None
    marker = p / "qwen4_ext_source.json"
    if marker.is_file():
        m = json.loads(marker.read_text())
        return (str(m["format"]), Path(m["source_path"]))
    if (p / "model.fitq").is_file() and _is_qwen4_fitq(p / "model.fitq"):
        return ("qwen4_fitq", p / "model.fitq")
    if (p / "model-trunk.safetensors").is_file() and (p / "trunk-stq.safetensors").is_file():
        cfg_p = p / "config.json"
        if cfg_p.is_file():
            cfg = json.loads(cfg_p.read_text())
            if str(cfg.get("model_type", "")).lower().startswith("qwen4"):
                return ("qwen4_sushi_stq", p)
    basalts = sorted(p.glob("*.basalt"))
    if len(basalts) == 1 and _is_qwen4_basalt(basalts[0]):
        return ("qwen4_basalt_stq", basalts[0])
    return None


def _bridge_qwen4_exp_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Convert any HF `qwen4_moe` / `qwen4_exp` config into BF16 `Qwen4ExpForConditionalGeneration` config.

    Preserves `vision_config` so `Qwen4ExpForConditionalGeneration` loads cleanly with
    `language_model_only=True` (identical to official `Qwen/Qwen4-35B-A3B` BF16).
    """
    out = json.loads(json.dumps(cfg))
    out["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    out["model_type"] = "qwen4_exp"
    out["language_model_only"] = False
    out["tie_word_embeddings"] = False
    for drop_k in (
        "quantization_config",
        "quantization",
        "expert_quant",
        "trunk_quant",
        "mtp_quant",
        "pack_revision",
    ):
        out.pop(drop_k, None)
    tc = out.get("text_config")
    if isinstance(tc, dict):
        tc["model_type"] = "qwen4_exp_text"
        tc["dtype"] = "bfloat16"
        tc.pop("quantization_config", None)
        tc["mtp_num_hidden_layers"] = 0
        tc.pop("mtp", None)
    vc = out.get("vision_config")
    if isinstance(vc, dict) and str(vc.get("model_type", "")).lower() == "qwen4_moe_vision":
        vc["model_type"] = "qwen4_exp_vision"
    return out


def _to_qwen4_hf_name(name: str) -> str:
    """Normalize Qwen4 text tensor names to official HF `Qwen4ExpForConditionalGeneration` convention.

    `Qwen4ExpForConditionalGeneration.hf_to_vllm_mapper` maps:
      - `model.language_model.<rest>` -> `language_model.model.<rest>`
      - `lm_head.<rest>`              -> `language_model.lm_head.<rest>`
    """
    if name.startswith("language_model.lm_head."):
        return name[len("language_model.") :]
    if name.startswith("lm_head."):
        return name
    if name.startswith("model.language_model."):
        return name
    if name.startswith("language_model.model."):
        return "model.language_model." + name[len("language_model.model.") :]
    if name.startswith("model."):
        return "model.language_model." + name[len("model.") :]
    return name


def prepare_qwen4_ext_compat_dir(
    path: str | Path,
    tmp_dir: Path,
    *,
    reference_config_path: str | Path,
    tokenizer_fallback_dir: str | Path | None = None,
) -> Path:
    """Create a lightweight compatibility directory for `--load-format qwen4_ext`."""
    det = detect_qwen4_ext_format(path)
    if det is None:
        raise ValueError(f"Unsupported Qwen4 extended format path: {path}")
    fmt, resolved = det
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Prefer reference Qwen4Exp config (ensures all QSA/GDN/HC/PLE fields are exact)
    ref_cfg = json.loads(Path(reference_config_path).read_text())
    bridged = _bridge_qwen4_exp_config(ref_cfg)
    (tmp_dir / "config.json").write_text(json.dumps(bridged, indent=2) + "\n")
    (tmp_dir / "qwen4_ext_source.json").write_text(
        json.dumps({"format": fmt, "source_path": str(resolved.resolve())}, indent=2) + "\n"
    )

    tok_src = Path(tokenizer_fallback_dir) if tokenizer_fallback_dir else (
        resolved if resolved.is_dir() else resolved.parent
    )
    for fn in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
        "tiktoken.model",
        "encoding_qwen4.py",
        "vocab.json",
        "merges.txt",
    ):
        src = tok_src / fn
        dst = tmp_dir / fn
        if src.is_file() and not dst.exists():
            os.symlink(src.resolve(), dst)
    return tmp_dir


# ============================================================================
# 1. Qwen4 FITQ 1.0 (`model.fitq`) exact BF16 weight iterator
# ============================================================================
def _fitq_dequant_tensor(
    mm: mmap.mmap,
    data_base: int,
    tensors_meta: dict[str, dict[str, Any]],
    m: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    kind = str(m["kind"])
    shape = tuple(int(x) for x in m["shape"])

    def _mv(part: str) -> memoryview:
        off, sz = m["parts"][part]
        s = data_base + int(off)
        return memoryview(mm)[s : s + int(sz)]

    if kind == "exact":
        dt = str(m.get("dtype", "BF16")).upper()
        mv = _mv("data")
        if dt == "BF16":
            arr = np.frombuffer(mv, dtype=np.uint16).reshape(shape).copy()
            return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
        if dt == "F32":
            return torch.from_numpy(np.frombuffer(mv, dtype=np.float32).reshape(shape).copy())
        if dt == "F16":
            return torch.from_numpy(np.frombuffer(mv, dtype=np.float16).reshape(shape).copy())
        raise ValueError(f"Unsupported FITQ exact dtype {dt}")

    if kind == "int8row":
        N, K = shape
        sc = np.frombuffer(_mv("scale"), dtype=np.float16).astype(np.float32)
        u8 = np.frombuffer(_mv("u8"), dtype=np.uint8).reshape(N, K)
        out = torch.empty((N, K), dtype=torch.bfloat16, device="cpu")
        step = 32768
        for r0 in range(0, N, step):
            r1 = min(r0 + step, N)
            vals = (u8[r0:r1].astype(np.float32) - 128.0) * sc[r0:r1, None]
            out[r0:r1].copy_(torch.from_numpy(vals).to(torch.bfloat16))
        return out

    N, K = shape
    rot_in = int(m.get("rot_in", 1))
    rot_out = int(m.get("rot_out", 1))
    s_row = torch.from_numpy(np.frombuffer(_mv("s_row"), dtype=np.float16).copy()).to(device)
    sign_in_t: torch.Tensor | None = None
    if m.get("sign_in") and rot_in > 1:
        sm = tensors_meta[str(m["sign_in"])]
        off_s, sz_s = sm["parts"]["bits"]
        s_np = np.frombuffer(memoryview(mm)[data_base + int(off_s) : data_base + int(off_s) + int(sz_s)], dtype=np.uint8).copy()
        sign_in_t = torch.from_numpy(s_np).to(device)
    sign_out_t: torch.Tensor | None = None
    if rot_out > 1 and "out_signs" in m["parts"]:
        so_np = np.frombuffer(_mv("out_signs"), dtype=np.uint8).copy()
        sign_out_t = torch.from_numpy(so_np).to(device)

    if kind == "plain8":
        u8_np = np.frombuffer(_mv("u8"), dtype=np.uint8).reshape(N, K).copy()
        out = torch.empty((N, K), dtype=torch.bfloat16, device="cpu" if N > 32768 else device)
        step = 16384
        for r0 in range(0, N, step):
            r1 = min(r0 + step, N)
            rc = r1 - r0
            wc = ((torch.from_numpy(u8_np[r0:r1]).to(device, dtype=torch.float32) - 128.0) * s_row[r0:r1].float().unsqueeze(1)).to(torch.bfloat16)
            if rot_in > 1:
                wc = fwht_sign_apply(wc, block_size=rot_in, apply_before=False, sign_bits=sign_in_t)
            if rot_out > 1:
                so = sign_out_t[r0 // 8 : r1 // 8] if sign_out_t is not None else None
                wc = fwht_sign_apply(wc.T.contiguous(), block_size=rot_out, apply_before=False, sign_bits=so).T.contiguous()
            out[r0:r1].copy_(wc.to(out.device))
        return out

    if kind == "packed":
        from ..glimmer_formats.cuda_ops import fitq10_dequant_bf16

        code_id = FITQ_CODE_TO_ID[str(m["code"])]
        unit_val = float(m["unit"])
        st_np = np.frombuffer(_mv("streams"), dtype=np.uint32).copy()
        streams = torch.from_numpy(st_np.view(np.int32)).to(device).contiguous()
        wc = fitq10_dequant_bf16(streams, s_row, N=N, K=K, code_id=code_id, unit_val=unit_val)
        if rot_in > 1:
            wc = fwht_sign_apply(wc, block_size=rot_in, apply_before=False, sign_bits=sign_in_t)
        if rot_out > 1:
            wc = fwht_sign_apply(wc.T.contiguous(), block_size=rot_out, apply_before=False, sign_bits=sign_out_t).T.contiguous()
        return wc

    raise ValueError(f"Unsupported FITQ kind {kind!r}")


def iter_qwen4_fitq_weights(fitq_path: Path, device: torch.device) -> Iterator[tuple[str, torch.Tensor]]:
    fp = fitq_path.open("rb")
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        magic, ver, jlen = struct.unpack_from("<4sIQ", mm, 0)
        if magic != b"FITQ" or ver != 1:
            raise ValueError(f"Invalid FITQ file {fitq_path}")
        data_base = 16 + jlen
        hdr = json.loads(bytes(mm[16:data_base]).decode("utf-8"))
        tensors = hdr["tensors"]
        for name, m in tensors.items():
            kind = m.get("kind")
            role = str(m.get("role") or "")
            if kind == "signs" or role in ("mtp", "vision", "table_const") or name.startswith("mtp.") or "visual" in name or "vision" in name:
                continue
            w = _fitq_dequant_tensor(mm, data_base, tensors, m, device)
            # Map Qwen4 FITQ expert names (`...experts.{e}.gate_up` & `...experts.{e}.down`) -> HF names
            hf_base = _to_qwen4_hf_name(name)
            if hf_base.endswith(".gate_up"):
                half = int(w.shape[0]) // 2
                base = hf_base[: -len(".gate_up")]
                yield f"{base}.gate_proj.weight", w[:half].contiguous()
                yield f"{base}.up_proj.weight", w[half:].contiguous()
            elif hf_base.endswith(".down"):
                base = hf_base[: -len(".down")]
                yield f"{base}.down_proj.weight", w
            else:
                yield hf_base, w
    finally:
        try:
            mm.close()
        except BufferError:
            pass
        fp.close()


# ============================================================================
# 2. Qwen4 Sushi-STQ (`beamster/Qwen4-35B-A3B-Sushi-STQ-*`) exact BF16 iterator
# ============================================================================
def iter_qwen4_sushi_stq_weights(model_dir: Path, device: torch.device) -> Iterator[tuple[str, torch.Tensor]]:
    cfg = json.loads((model_dir / "config.json").read_text())
    qc = cfg.get("quantization") or cfg.get("quantization_config") or {}
    aff_bits = int(qc.get("bits", 8))
    aff_gs = int(qc.get("group_size", 64))
    tq = cfg.get("trunk_quant") or {}
    trunk_cb = str(tq.get("codebook", "spec1"))
    trunk_win = int(tq.get("window", 15))
    trunk_tbl = str(tq.get("codebook_table", "spec1-w15"))
    eq = cfg.get("expert_quant") or {}
    exp_cb = str(eq.get("codebook", "pair1"))
    exp_win = int(eq.get("window", 16))

    # 1. model-trunk.safetensors (exact BF16/F32 + MLX 8-bit affine)
    trunk_p = model_dir / "model-trunk.safetensors"
    with safe_open(str(trunk_p), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        affine_bases = {k[: -len(".scales")] for k in keys if k.endswith(".scales")}
        for base in sorted(affine_bases):
            if "vision" in base or "visual" in base or base.startswith("mtp."):
                continue
            w_u32 = f.get_tensor(f"{base}.weight")
            sc = f.get_tensor(f"{base}.scales")
            bi = f.get_tensor(f"{base}.biases")
            w = mlx_affine_dequant_bf16(w_u32, sc, bi, bits=aff_bits, group_size=aff_gs)
            yield _to_qwen4_hf_name(f"{base}.weight"), w
        for k in sorted(keys):
            if any(k.endswith(suf) for suf in (".scales", ".biases")):
                continue
            if k.endswith(".weight") and k[: -len(".weight")] in affine_bases:
                continue
            if "vision" in k or "visual" in k or k.startswith("mtp."):
                continue
            t = f.get_tensor(k)
            out_name = _to_qwen4_hf_name(k)
            # MLX Conv1d weight is [C_out, K_conv, 1]; PyTorch/vLLM expects [C_out, 1, K_conv]
            if out_name.endswith(".conv1d.weight") and t.ndim == 3 and t.shape[2] == 1 and t.shape[1] > 1:
                t = t.transpose(1, 2).contiguous()
            # MLX GemmaRMSNorm weights fold +1.0 (like GGUF); HF/vLLM expects w around 0 (1 + w in kernel).
            elif out_name.endswith(QWEN4_GEMMA_NORM_SUFFIXES):
                t = (t.float() - 1.0).to(t.dtype)
            yield out_name, t

    # 2. trunk-stq.safetensors (SPEC1/PAIR1 STQ attention + shared experts + lm_head)
    tstq_p = model_dir / "trunk-stq.safetensors"
    with safe_open(str(tstq_p), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        cb = str(meta.get("codebook", trunk_cb))
        win = int(meta.get("window", trunk_win))
        tbl = trunk_tbl if win == 15 else "spec1-w16"
        t_bases = sorted(k[: -len(".trellis")] for k in f.keys() if k.endswith(".trellis"))
        for base in t_bases:
            if "vision" in base or "visual" in base or base.startswith("mtp."):
                continue
            tr = f.get_tensor(f"{base}.trellis").to(device)
            su = f.get_tensor(f"{base}.suh").to(device)
            sv = f.get_tensor(f"{base}.svh").to(device)
            rate_n = int(tr.shape[-1])
            w = decode_stq_matrix_bf16(tr, su, sv, codebook=cb, rate_n=rate_n, window=win, table=tbl, pair_major=False)
            yield _to_qwen4_hf_name(f"{base}.weight"), w

    # 3. layer-{0..39}.safetensors (routed MoE experts in PAIR1 STQ)
    layer_files = sorted(
        model_dir.glob("layer-*.safetensors"),
        key=lambda p: int(re.search(r"layer-(\d+)\.safetensors$", p.name).group(1)),
    )
    for lp in layer_files:
        l_idx = int(re.search(r"layer-(\d+)\.safetensors$", lp.name).group(1))
        with safe_open(str(lp), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            cb = str(meta.get("codebook", exp_cb))
            win = int(meta.get("window", exp_win))
            for proj in ("gate_proj", "up_proj", "down_proj"):
                # Locate either ungrouped (`...{proj}.trellis`) or rate-grouped (`...{proj}.g{i}.trellis`),
                # where the checkpoint router `mlp.gate.weight` is already ordered by g0, g1, ..., g{G-1}.
                match_k = next((k for k in f.keys() if k.endswith(f".{proj}.trellis")), None)
                if match_k is not None:
                    group_keys = [match_k]
                else:
                    pat = re.compile(rf"\.{re.escape(proj)}\.g(\d+)\.trellis$")
                    matched = []
                    for k in f.keys():
                        m = pat.search(k)
                        if m is not None:
                            matched.append((int(m.group(1)), k))
                    matched.sort(key=lambda pair: pair[0])
                    group_keys = [k for _, k in matched]
                if not group_keys:
                    continue
                e_out = 0
                for gk in group_keys:
                    base = gk[: -len(".trellis")]
                    tr_all = f.get_tensor(f"{base}.trellis")
                    su_all = f.get_tensor(f"{base}.suh")
                    sv_all = f.get_tensor(f"{base}.svh")
                    num_exp = int(tr_all.shape[0])
                    rate_n = int(tr_all.shape[-1])
                    for e in range(num_exp):
                        w = decode_stq_matrix_bf16(
                            tr_all[e].to(device), su_all[e].to(device), sv_all[e].to(device),
                            codebook=cb, rate_n=rate_n, window=win, pair_major=False,
                        )
                        yield f"model.language_model.layers.{l_idx}.mlp.experts.{e_out}.{proj}.weight", w
                        e_out += 1

    # 4. ngram-*.safetensors (exact BF16 host Engram shards)
    for ngp in sorted(model_dir.glob("ngram-*.safetensors")):
        with safe_open(str(ngp), framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                yield _to_qwen4_hf_name(k), f.get_tensor(k)


# ============================================================================
# 3. Qwen4 Basalt v2 MoE STQ (`florian862-art/Qwen4-35B-A3B-STQ-Basalt`) iterator
# ============================================================================
def iter_qwen4_basalt_stq_weights(
    basalt_path: Path,
    text_config: Any,
    device: torch.device,
) -> Iterator[tuple[str, torch.Tensor]]:
    fp = basalt_path.open("rb")
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        magic, ver, nent, _ = struct.unpack_from("<8sIIQ", mm, 0)
        if magic != b"BASALTMF" or ver != 2:
            raise ValueError(f"Invalid BASALTMF file {basalt_path}")
        sections: dict[str, tuple[int, int]] = {}
        for i in range(nent):
            o = 64 + i * 128
            sname = bytes(mm[o : o + 64]).split(b"\x00", 1)[0].decode("utf-8")
            off, sz = struct.unpack_from("<QQ", mm, o + 64)
            sections[sname] = (int(off), int(sz))

        moff, msz = sections["meta"]
        meta = json.loads(bytes(mm[moff : moff + msz]).decode("utf-8"))

        num_layers = int(text_config.num_hidden_layers)
        layer_types = list(text_config.layer_types)
        ple_ids = list(getattr(text_config, "ple_layer_ids", [2]))
        name_map = qwen4_name_map(num_layers, layer_types, ple_ids)
        perms = qwen35_v_head_permutations(text_config)
        row_perm_map: dict[str, torch.Tensor] = {}
        col_perm_map: dict[str, torch.Tensor] = {}
        if perms is not None:
            for l_idx, ltype in enumerate(layer_types):
                if ltype != "linear_attention":
                    continue
                for g_suf, pidx in (
                    ("attn_qkv.weight", perms["qkv"]),
                    ("attn_gate.weight", perms["v"]),
                    ("ssm_alpha.weight", perms["heads"]),
                    ("ssm_beta.weight", perms["heads"]),
                    ("ssm_conv1d.weight", perms["qkv"]),
                    ("ssm_dt.bias", perms["heads"]),
                    ("ssm_a", perms["heads"]),
                ):
                    row_perm_map[f"blk.{l_idx}.{g_suf}"] = pidx
                col_perm_map[f"blk.{l_idx}.ssm_out.weight"] = perms["v"]

        def _apply_gguf_post(gname: str, hf_name: str, w: torch.Tensor) -> torch.Tensor:
            if gname in row_perm_map:
                w = w[row_perm_map[gname]].contiguous()
            if gname in col_perm_map:
                w = w[:, col_perm_map[gname]].contiguous()
            if hf_name.endswith(".A_log"):
                w = torch.log(-w.float())
            elif hf_name.endswith(".conv1d.weight") and w.ndim == 2:
                w = w.unsqueeze(1)
            elif hf_name.endswith(".shared_expert_gate.weight") and w.ndim == 1:
                w = w.unsqueeze(0)
            elif hf_name.endswith(QWEN4_GEMMA_NORM_SUFFIXES):
                w = w.float() - 1.0
            return w

        # Buffer indexer.q_proj / indexer.k_proj to concat into indexer.index_qk_proj
        pending_indexer: dict[int, dict[str, torch.Tensor]] = {}
        emitted_gnames: set[str] = set()

        # 1. `dense` section (F32 / BF16 / F16 small tensors)
        d_base, _ = sections["dense"]
        di_off, di_sz = sections["dense.index"]
        for ln in bytes(mm[di_off : di_off + di_sz]).decode("utf-8").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            ps = ln.split()
            gname, c2, rel_off, nbytes = ps[0], int(ps[2]), int(ps[3]), int(ps[4])
            if nbytes <= 0 or gname.startswith("mtp."):
                continue
            dims_gguf = [int(x) for x in ps[7:11] if int(x) > 0]
            shape_pt = tuple(reversed(dims_gguf))
            mv = memoryview(mm)[d_base + rel_off : d_base + rel_off + nbytes]
            if c2 == 2:
                t = torch.from_numpy(np.frombuffer(mv, dtype=np.float32).reshape(shape_pt).copy())
            elif c2 == 4:
                t = torch.from_numpy(np.frombuffer(mv, dtype=np.uint16).reshape(shape_pt).copy().view(np.int16)).view(torch.bfloat16)
            elif c2 == 5:
                t = torch.from_numpy(np.frombuffer(mv, dtype=np.float16).reshape(shape_pt).copy()).to(torch.bfloat16)
            else:
                raise ValueError(f"Unknown Basalt dense c2={c2} for {gname}")

            m_idx = re.fullmatch(r"blk\.(\d+)\.indexer\.(q|k)_proj\.weight", gname)
            if m_idx:
                li, qk = int(m_idx.group(1)), m_idx.group(2)
                pending_indexer.setdefault(li, {})[qk] = t.to(torch.bfloat16)
                emitted_gnames.add(gname)
                continue
            if gname not in name_map:
                continue
            hf_name = _to_qwen4_hf_name(name_map[gname])
            emitted_gnames.add(gname)
            yield hf_name, _apply_gguf_post(gname, hf_name, t)

        # 2. `dense_i8` section (per-row int8 * fp32 scale)
        d8_base, _ = sections["dense_i8"]
        for gname, info in meta["dense_i8"]["tensors"].items():
            if gname.startswith("mtp.") or gname in emitted_gnames:
                continue
            rows, cols = int(info["out"]), int(info["in"])
            c_off, s_off = d8_base + int(info["offset"]), d8_base + int(info["scales_offset"])
            q = np.frombuffer(mm, dtype=np.int8, count=rows * cols, offset=c_off).reshape(rows, cols)
            sc = np.frombuffer(mm, dtype=np.float32, count=rows, offset=s_off)
            t = (torch.from_numpy(q.copy()).to(device, dtype=torch.float32) * torch.from_numpy(sc.copy()).to(device).unsqueeze(1)).to(torch.bfloat16)
            m_idx = re.fullmatch(r"blk\.(\d+)\.indexer\.(q|k)_proj\.weight", gname)
            if m_idx:
                li, qk = int(m_idx.group(1)), m_idx.group(2)
                pending_indexer.setdefault(li, {})[qk] = t
                continue
            if gname not in name_map:
                continue
            hf_name = _to_qwen4_hf_name(name_map[gname])
            yield hf_name, _apply_gguf_post(gname, hf_name, t)

        for li, pair in sorted(pending_indexer.items()):
            if "q" in pair and "k" in pair:
                qk_w = torch.cat([pair["q"].to(device), pair["k"].to(device)], dim=0).contiguous()
                yield f"model.language_model.layers.{li}.self_attn.indexer.index_qk_proj.weight", qk_w

        # 3. `head_i8` section (`lm_head.weight`)
        h8_base, _ = sections["head_i8"]
        h8 = meta["head_i8"]
        h_rows, h_cols = int(h8["out"]), int(h8["in"])
        h_sc = np.frombuffer(mm, dtype=np.float32, count=h_rows, offset=h8_base + int(h8["scales_offset"]))
        head_out = torch.empty((h_rows, h_cols), dtype=torch.bfloat16, device="cpu")
        step = 16384
        for r0 in range(0, h_rows, step):
            r1 = min(r0 + step, h_rows)
            q = np.frombuffer(mm, dtype=np.int8, count=(r1 - r0) * h_cols, offset=h8_base + r0 * h_cols).reshape(r1 - r0, h_cols)
            wc = (torch.from_numpy(q.copy()).to(device, dtype=torch.float32) * torch.from_numpy(h_sc[r0:r1].copy()).to(device).unsqueeze(1)).to(torch.bfloat16)
            head_out[r0:r1].copy_(wc.cpu())
        yield "lm_head.weight", head_out

        # 4. `hc_fp8` section (`float8_e4m3fn * bf16 scale`)
        hc_base, _ = sections["hc_fp8"]
        for gname, info in meta["hc_fp8"]["tensors"].items():
            if gname.startswith("mtp.") or gname not in name_map:
                continue
            rows, cols = int(info["rows"]), int(info["cols"])
            c_raw = np.frombuffer(mm, dtype=np.uint8, count=rows * cols, offset=hc_base + int(info["codes"])).reshape(rows, cols).copy()
            s_raw = np.frombuffer(mm, dtype=np.uint16, count=rows, offset=hc_base + int(info["scales"])).copy()
            codes_t = torch.from_numpy(c_raw).view(torch.float8_e4m3fn).to(device, dtype=torch.float32)
            scales_t = torch.from_numpy(s_raw.view(np.int16)).view(torch.bfloat16).to(device, dtype=torch.float32)
            yield _to_qwen4_hf_name(name_map[gname]), (codes_t * scales_t.unsqueeze(1)).to(torch.bfloat16)

        # 5. `gguf` section (`token_embd.weight` Q8_0 + `per_layer_token_embd.weight` IQ4_NL -> 128 CPU Engram shards)
        g_base, _ = sections["gguf"]
        gt = meta["tensors"]
        if "token_embd.weight" in gt:
            te = gt["token_embd.weight"]
            cols, rows = int(te["shape"][0]), int(te["shape"][1])
            mv = memoryview(mm)[g_base + int(te["offset"]) : g_base + int(te["offset"]) + int(te["bytes"])]
            if int(te["type_id"]) == 8:
                yield "model.language_model.embed_tokens.weight", dequant_ggml_q8_0_rows(mv, rows, cols)
            elif int(te["type_id"]) == 20:
                yield "model.language_model.embed_tokens.weight", dequant_ggml_iq4_nl_rows(mv, rows, cols)
            else:
                raise ValueError(f"Unsupported Basalt token_embd type_id={te['type_id']}")
        if "per_layer_token_embd.weight" in gt:
            ple = gt["per_layer_token_embd.weight"]
            cols, total_rows = int(ple["shape"][0]), int(ple["shape"][1])
            tid = int(ple["type_id"])
            ple_base = g_base + int(ple["offset"])
            split_parts = int(getattr(text_config, "split_ngram_parts", 128))
            shard_rows = (total_rows + split_parts - 1) // split_parts
            bpr = (cols // 32) * (18 if tid == 20 else 34)
            ple_layer = int(ple_ids[0]) - 1  # ple_layer_ids=[2] -> model.language_model.layers.1
            for si in range(split_parts):
                r0 = si * shard_rows
                rc = min(shard_rows, total_rows - r0)
                if rc <= 0:
                    break
                mv = memoryview(mm)[ple_base + r0 * bpr : ple_base + (r0 + rc) * bpr]
                sh_w = dequant_ggml_iq4_nl_rows(mv, rc, cols) if tid == 20 else dequant_ggml_q8_0_rows(mv, rc, cols)
                yield f"model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_{si}.weight", sh_w

        # 6. `experts` section (`experts.layout` v8 per-expert PAIR1 STQ)
        e_base, _ = sections["experts"]
        el_off, el_sz = sections["experts.layout"]
        H = int(text_config.hidden_size)
        I = int(text_config.moe_intermediate_size)
        tiles_gu = (I // 16) * (H // 16)
        tiles_d = (H // 16) * (I // 16)
        layer_off: dict[int, int] = {}
        cur_off: dict[int, int] = {}
        for ln in bytes(mm[el_off : el_off + el_sz]).decode("utf-8").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            ps = ln.split()
            if ps[0] != "e":
                li = int(ps[0])
                layer_off[li] = e_base + int(ps[3])
                cur_off[li] = layer_off[li]
                continue
            li, ei = int(ps[1]), int(ps[2])
            g_tid, d_tid, u_tid, blob_sz = int(ps[3]), int(ps[4]), int(ps[5]), int(ps[6])
            ng = 2 * (g_tid - 180)
            nd = 2 * (d_tid - 180)
            nu = 2 * (u_tid - 180)
            pos = cur_off[li]
            cur_off[li] = pos + blob_sz
            gb = tiles_gu * ng * 2
            ub = tiles_gu * nu * 2
            db = tiles_d * nd * 2
            g_tr = torch.from_numpy(np.frombuffer(mm, dtype=np.uint16, count=tiles_gu * ng, offset=pos).copy()).to(device)
            u_tr = torch.from_numpy(np.frombuffer(mm, dtype=np.uint16, count=tiles_gu * nu, offset=pos + gb).copy()).to(device)
            d_tr = torch.from_numpy(np.frombuffer(mm, dtype=np.uint16, count=tiles_d * nd, offset=pos + gb + ub).copy()).to(device)
            vpos = pos + gb + ub + db
            g_su = torch.from_numpy(np.frombuffer(mm, dtype=np.float16, count=H, offset=vpos).copy()).to(device)
            g_sv = torch.from_numpy(np.frombuffer(mm, dtype=np.float16, count=I, offset=vpos + H * 2).copy()).to(device)
            u_su = torch.from_numpy(np.frombuffer(mm, dtype=np.float16, count=H, offset=vpos + (H + I) * 2).copy()).to(device)
            u_sv = torch.from_numpy(np.frombuffer(mm, dtype=np.float16, count=I, offset=vpos + (2 * H + I) * 2).copy()).to(device)
            d_su = torch.from_numpy(np.frombuffer(mm, dtype=np.float16, count=I, offset=vpos + 2 * (H + I) * 2).copy()).to(device)
            d_sv = torch.from_numpy(np.frombuffer(mm, dtype=np.float16, count=H, offset=vpos + (2 * H + 3 * I) * 2).copy()).to(device)

            wg = decode_stq_matrix_bf16(g_tr, g_su, g_sv, codebook="pair1", rate_n=ng, window=16, pair_major=True)
            wu = decode_stq_matrix_bf16(u_tr, u_su, u_sv, codebook="pair1", rate_n=nu, window=16, pair_major=True)
            wd = decode_stq_matrix_bf16(d_tr, d_su, d_sv, codebook="pair1", rate_n=nd, window=16, pair_major=True)
            yield f"model.language_model.layers.{li}.mlp.experts.{ei}.gate_proj.weight", wg
            yield f"model.language_model.layers.{li}.mlp.experts.{ei}.up_proj.weight", wu
            yield f"model.language_model.layers.{li}.mlp.experts.{ei}.down_proj.weight", wd
    finally:
        try:
            mm.close()
        except BufferError:
            pass
        fp.close()


# ============================================================================
# vLLM BaseModelLoader implementation (`--load-format qwen4_ext`)
# ============================================================================
class Qwen4ExtModelLoader(BaseModelLoader):  # type: ignore[misc]
    def __init__(self, load_config: LoadConfig) -> None:
        super().__init__(load_config)

    def download_model(self, model_config: Any) -> None:
        pass

    def load_weights(self, model: nn.Module, model_config: Any) -> None:
        model_path = Path(str(model_config.model))
        det = detect_qwen4_ext_format(model_path)
        if det is None:
            raise ValueError(f"Qwen4ExtModelLoader cannot detect format for {model_path}")
        fmt, src_path = det
        device = next(
            (p.device for p in model.parameters() if p.device.type == "cuda"),
            torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        text_cfg = getattr(model_config.hf_config, "text_config", model_config.hf_config)
        if fmt == "qwen4_fitq":
            it = iter_qwen4_fitq_weights(src_path, device)
        elif fmt == "qwen4_sushi_stq":
            it = iter_qwen4_sushi_stq_weights(src_path, device)
        elif fmt == "qwen4_basalt_stq":
            it = iter_qwen4_basalt_stq_weights(src_path, text_cfg, device)
        else:
            raise ValueError(f"Unsupported Qwen4 extended format: {fmt}")
        loaded = model.load_weights(it)
        if not loaded:
            raise RuntimeError(f"Qwen4ExtModelLoader loaded 0 parameters from {src_path} ({fmt})")
