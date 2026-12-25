# SPDX-License-Identifier: Apache-2.0
"""Unified readers & format auto-detection for Muse-Glimmer multi-format dense checkpoints.

Supported formats (`--quantization glimmer_ext --load-format glimmer_ext`):
  1. `fractional_q4` : Official Meta QAT packed INT4 (`meta-models/Muse-Glimmer-1.5-30B-INT4`)
  2. `fitq`          : FITQ 1.0 trellis container (`*.fitq`, e.g. `pora1245`, `karwin7664`)
  3. `basalt_stq`    : Basalt v2 dense STQ `PAIR1` archive (`*.basalt`, e.g. `florian862-art`, `LoSboccacc`)
  4. `honey_e8`      : Milk Labs RHT-512 16D E8xE8 lattice (`milk-labs/Honey-30B-Muse-Glimmer-1.5-E8`)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Iterator

import numpy as np
import torch
from safetensors import safe_open

from .cuda_ops import FITQ_CODE_TO_ID

# Exact E2M1 FP4 decode lookup table (NVFP4: 0..7 positive, 8..15 negative)
_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# Exact UE4M3 (unsigned E4M3, bias=7) LUT for NVFP4 block-16 scales (0..126 valid; 127=NaN)
def _build_ue4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(127):
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0:
            lut[b] = (man / 8.0) * (2.0 ** -6)
        else:
            lut[b] = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return lut


_UE4M3_LUT = _build_ue4m3_lut()

# Frozen FP32 chi16_lloyd_max(k) centroids from milk-labs-ai/honey
HONEY_CENTROIDS: dict[int, list[float]] = {
    7: [
        0.6563217639923096, 0.7906457185745239, 0.8936077952384949,
        0.9876739978790283, 1.084679126739502, 1.1988236904144287,
        1.3543899059295654,
    ],
    8: [
        0.6491996645927429, 0.7750564813613892, 0.8673197627067566,
        0.9493861198425293, 1.0328408479690552, 1.1184321641921997,
        1.2218173742294312, 1.3696362972259521,
    ],
    9: [
        0.6363206505775452, 0.7536524534225464, 0.8392951488494873,
        0.9153347611427307, 0.989181637763977, 1.0656468868255615,
        1.149783730506897, 1.2473708391189575, 1.3866276741027832,
    ],
    10: [
        0.6193380355834961, 0.7253730297088623, 0.8053994178771973,
        0.8761860132217407, 0.9427327513694763, 1.0127671957015991,
        1.085208535194397, 1.166269302368164, 1.2603334188461304,
        1.3944209814071655,
    ],
}

_HONEY_UNPACK_FN = None


def _get_honey_unpack_fn():
    global _HONEY_UNPACK_FN
    if _HONEY_UNPACK_FN is not None:
        return _HONEY_UNPACK_FN
    src = Path(__file__).resolve().with_name("honey_e8_pack.c")
    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "kaillm" / "honey_c"
    cache_dir.mkdir(parents=True, exist_ok=True)
    h8 = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    so_path = cache_dir / f"libhoney_e8_pack_{h8}.so"
    if not so_path.exists():
        tmp = cache_dir / f"libhoney_e8_pack_{h8}.{os.getpid()}.so"
        cc = os.environ.get("CC", "cc")
        cmd = [cc, "-O3", "-fPIC", "-shared", str(src), "-o", str(tmp)]
        subprocess.run(cmd, check=True)
        os.replace(tmp, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.honey_e8_init_tables.argtypes = []
    lib.honey_e8_init_tables.restype = None
    lib.honey_e8_init_tables()
    fn = lib.honey_e8_unpack_batch
    fn.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    _HONEY_UNPACK_FN = fn
    return fn


def _honey_signs_f16(key: str, width: int) -> torch.Tensor:
    seed = int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little")
    bits = np.random.RandomState(seed & 0xFFFFFFFF).randint(0, 2, width, dtype=np.int64)
    return torch.from_numpy((bits * 2 - 1).astype(np.float16)).contiguous()


def detect_glimmer_ext_format(path: str | Path) -> tuple[str, Path] | None:
    """Return `(format_name, resolved_path)` if `path` is one of the 4 extended Glimmer formats."""
    p = Path(str(path)).expanduser()
    if p.is_file():
        suf = p.suffix.lower()
        if suf == ".fitq":
            return ("fitq", p)
        if suf == ".basalt":
            return ("basalt_stq", p)
        return None
    if p.is_dir():
        marker = p / "glimmer_ext_source.json"
        if marker.is_file():
            info = json.loads(marker.read_text())
            return (str(info["format"]), Path(info["source_path"]))
        if (p / "packed_quant_config.json").is_file():
            return ("fractional_q4", p)
        if (p / "honey_e8_codec_manifest.json").is_file():
            return ("honey_e8", p)
        if (p / "model.fitq").is_file():
            return ("fitq", p / "model.fitq")
        basalts = sorted(p.glob("*.basalt"))
        if len(basalts) == 1:
            return ("basalt_stq", basalts[0])
    return None


def prepare_glimmer_ext_compat_dir(
    source: str | Path,
    compat_dir: str | Path,
    *,
    tokenizer_fallback_dir: str | Path | None = None,
) -> Path:
    """Prepare a lightweight directory with text-only `config.json`, tokenizer, and `glimmer_ext_source.json`."""
    det = detect_glimmer_ext_format(source)
    if det is None:
        raise ValueError(f"Unrecognized glimmer_ext checkpoint: {source}")
    fmt, src_path = det
    out = Path(compat_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Locate config.json & tokenizer files
    cfg_dict: dict[str, Any] | None = None
    tok_src: Path | None = None
    if src_path.is_dir():
        if (src_path / "config.json").is_file():
            cfg_dict = json.loads((src_path / "config.json").read_text())
        if (src_path / "tokenizer.json").is_file():
            tok_src = src_path
    elif fmt == "fitq":
        if (src_path.parent / "config.json").is_file():
            cfg_dict = json.loads((src_path.parent / "config.json").read_text())
        else:
            with src_path.open("rb") as f:
                _, _, jlen = struct.unpack("<4sIQ", f.read(16))
                hdr = json.loads(f.read(jlen).decode("utf-8"))
                cfg_dict = hdr["meta"]["model"]["config"]
        if (src_path.parent / "tokenizer.json").is_file():
            tok_src = src_path.parent

    if cfg_dict is None and tokenizer_fallback_dir is not None:
        fb = Path(tokenizer_fallback_dir)
        if (fb / "config.json").is_file():
            cfg_dict = json.loads((fb / "config.json").read_text())
    if tok_src is None and tokenizer_fallback_dir is not None:
        tok_src = Path(tokenizer_fallback_dir)

    if cfg_dict is None:
        raise ValueError(f"Could not locate Muse-Glimmer config.json for {source}; pass tokenizer_fallback_dir")

    # Flatten to text-only MuseGlimmerForCausalLM with glimmer_ext quantization config
    text_cfg = dict(cfg_dict.get("text_config") or cfg_dict)
    text_cfg["architectures"] = ["MuseGlimmerForCausalLM"]
    text_cfg["model_type"] = "muse_glimmer_text"
    text_cfg["dtype"] = "bfloat16"
    text_cfg["torch_dtype"] = "bfloat16"
    text_cfg["quantization_config"] = {
        "quant_method": "glimmer_ext",
        "format": fmt,
        "source_path": str(src_path.resolve()),
    }
    (out / "config.json").write_text(json.dumps(text_cfg, indent=2) + "\n")
    (out / "glimmer_ext_source.json").write_text(
        json.dumps({"format": fmt, "source_path": str(src_path.resolve())}, indent=2) + "\n"
    )
    tok_dirs: list[Path] = []
    if tok_src is not None:
        tok_dirs.append(tok_src)
    if tokenizer_fallback_dir is not None:
        fb_dir = Path(tokenizer_fallback_dir)
        if fb_dir not in tok_dirs:
            tok_dirs.append(fb_dir)
    for fn in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "special_tokens_map.json",
    ):
        dp = out / fn
        if dp.exists():
            continue
        for cand_dir in tok_dirs:
            sp = cand_dir / fn
            if sp.is_file():
                os.symlink(sp.resolve(), dp)
                break
    return out


def _canon_glimmer_prefix(name: str) -> str:
    """Normalize HF or GGUF prefix to vLLM MuseGlimmerForCausalLM module prefix (no `.weight`)."""
    s = name.removesuffix(".weight")
    if s.startswith("model.language_model."):
        s = "model." + s[len("model.language_model."):]
    elif s.startswith("language_model."):
        s = "model." + s[len("language_model."):]
    s = s.replace(".self_attn.gate_proj", ".self_attn.output_gate_proj")
    return s


def _unpack_nvfp4_planes_chunk(
    codes_u8: np.ndarray,
    scales_ue4m3: np.ndarray,
    tensor_scale: float,
) -> torch.Tensor:
    """Dequantize [rows, K/2] E2M1 codes + [rows, K/16] UE4M3 scales -> BF16 [rows, K]."""
    rows, half_k = codes_u8.shape
    K = half_k * 2
    lo = _E2M1_LUT[codes_u8 & 0x0F]
    hi = _E2M1_LUT[codes_u8 >> 4]
    vals = np.empty((rows, K), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    sc = _UE4M3_LUT[scales_ue4m3] * float(tensor_scale)
    vals = (vals.reshape(rows, K // 16, 16) * sc[:, :, None]).reshape(rows, K)
    return torch.from_numpy(vals).to(torch.bfloat16)


class BaseGlimmerExtSource:
    format_name: str = ""

    def has_quant_linear(self, prefix: str) -> bool:
        raise NotImplementedError

    def load_quant_part(self, prefix: str, device: torch.device) -> dict[str, Any]:
        raise NotImplementedError

    def load_embed_tokens_bf16_cpu(self) -> torch.Tensor:
        raise NotImplementedError

    def iter_unquantized_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        raise NotImplementedError

    def close(self) -> None:
        pass


# ============================================================================
# 1. Meta Official QAT INT4 (`fractional_q4`, group_size=256)
# ============================================================================
class MetaInt4Source(BaseGlimmerExtSource):
    format_name = "fractional_q4"

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        pqc = json.loads((model_dir / "packed_quant_config.json").read_text())
        self.group_size = int(pqc["language_model"].get("group_size", 256))
        self.quant_prefixes: dict[str, str] = {}  # canon_prefix -> raw_hf_prefix
        self.norm_keys: dict[str, str] = {}       # canon_weight_name -> raw_hf_key
        for k in self.weight_map:
            if ".vision_" in k or k.startswith("model.vision"):
                continue
            if k.endswith(".weight_packed"):
                raw_pref = k[: -len(".weight_packed")]
                canon = _canon_glimmer_prefix(raw_pref)
                if canon == "model.embed_tokens":
                    self._embed_raw_prefix = raw_pref
                else:
                    self.quant_prefixes[canon] = raw_pref
            elif k.endswith(".weight"):
                # Keep canonical `model.language_model.*` prefix so MuseGlimmerForCausalLM's
                # hf_to_vllm_mapper strips `model.language_model.` cleanly without hitting legacy `^model\.layers\.` rules.
                self.norm_keys[k] = k
        self._handles: dict[str, Any] = {}

    def _get(self, key: str) -> torch.Tensor:
        fn = self.weight_map[key]
        h = self._handles.get(fn)
        if h is None:
            h = safe_open(str(self.model_dir / fn), framework="pt", device="cpu")
            self._handles[fn] = h
        return h.get_tensor(key)

    def has_quant_linear(self, prefix: str) -> bool:
        return prefix in self.quant_prefixes

    def load_quant_part(self, prefix: str, device: torch.device) -> dict[str, Any]:
        rp = self.quant_prefixes[prefix]
        packed = self._get(f"{rp}.weight_packed").to(device=device, non_blocking=False).contiguous()
        scale = self._get(f"{rp}.weight_scale").to(device=device, dtype=torch.float16).contiguous()
        offset = self._get(f"{rp}.weight_offset").to(device=device, dtype=torch.float16).contiguous()
        return {
            "kind": "fractional_q4",
            "packed": packed,
            "scale": scale,
            "offset": offset,
            "group_size": self.group_size,
            "out_features": int(packed.shape[0]),
            "in_features": int(packed.shape[1]) * 2,
        }

    def load_embed_tokens_bf16_cpu(self) -> torch.Tensor:
        rp = self._embed_raw_prefix
        packed = self._get(f"{rp}.weight_packed")
        scale = self._get(f"{rp}.weight_scale").float()
        offset = self._get(f"{rp}.weight_offset").float()
        N, half_k = int(packed.shape[0]), int(packed.shape[1])
        K = half_k * 2
        gs = self.group_size
        out = torch.empty((N, K), dtype=torch.bfloat16, device="cpu")
        chunk = 16384
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            p = packed[s:e]
            q = torch.stack([(p & 0x0F), (p >> 4)], dim=-1).reshape(e - s, K // gs, gs).float()
            w = ((q + offset[s:e].unsqueeze(-1)) * scale[s:e].unsqueeze(-1)).reshape(e - s, K)
            out[s:e].copy_(w.to(torch.bfloat16))
        return out

    def iter_unquantized_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        for canon_w, raw_k in sorted(self.norm_keys.items()):
            yield canon_w, self._get(raw_k)

    def close(self) -> None:
        self._handles.clear()


# ============================================================================
# 2. FITQ 1.0 (`model.fitq`)
# ============================================================================
class FitqSource(BaseGlimmerExtSource):
    format_name = "fitq"

    def __init__(self, fitq_path: Path) -> None:
        self.fitq_path = fitq_path
        self._fp = fitq_path.open("rb")
        magic, ver, jlen = struct.unpack("<4sIQ", self._fp.read(16))
        if magic != b"FITQ" or ver != 1:
            raise ValueError(f"Invalid FITQ file {fitq_path}: magic={magic!r} ver={ver}")
        self.data_base = 16 + jlen
        self.header = json.loads(self._fp.read(jlen).decode("utf-8"))
        self.tensors: dict[str, dict[str, Any]] = self.header["tensors"]
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)

        self.quant_prefixes: dict[str, str] = {}
        self.exact_norms: dict[str, str] = {}
        self._embed_key: str | None = None
        for k, meta in self.tensors.items():
            kind = meta.get("kind")
            if kind == "signs":
                continue
            if "vision" in k or "multi_modal_projector" in k or "audio" in k:
                continue
            canon = _canon_glimmer_prefix(k)
            if kind == "exact":
                if canon == "model.embed_tokens":
                    self._embed_key = k
                else:
                    # Keep raw HF canonical `model.language_model.*` key for MuseGlimmerForCausalLM.hf_to_vllm_mapper
                    self.exact_norms[k] = k
            elif kind == "int8row":
                if canon == "model.embed_tokens":
                    self._embed_key = k
            elif kind in ("packed", "plain8"):
                self.quant_prefixes[canon] = k

    def _read_part_bytes(self, meta: dict[str, Any], part_name: str) -> memoryview:
        off, sz = meta["parts"][part_name]
        start = self.data_base + int(off)
        return memoryview(self._mm)[start : start + int(sz)]

    def has_quant_linear(self, prefix: str) -> bool:
        return prefix in self.quant_prefixes

    def load_quant_part(self, prefix: str, device: torch.device) -> dict[str, Any]:
        raw_k = self.quant_prefixes[prefix]
        m = self.tensors[raw_k]
        N, K = int(m["shape"][0]), int(m["shape"][1])
        rot_in = int(m.get("rot_in", 1))
        rot_out = int(m.get("rot_out", 1))
        s_row_np = np.frombuffer(self._read_part_bytes(m, "s_row"), dtype=np.float16).copy()
        s_row = torch.from_numpy(s_row_np).to(device=device, dtype=torch.float16).contiguous()

        sign_in_key = m.get("sign_in")
        sign_in_t: torch.Tensor | None = None
        if sign_in_key and rot_in > 1:
            sm = self.tensors[str(sign_in_key)]
            s_np = np.frombuffer(self._read_part_bytes(sm, "bits"), dtype=np.uint8).copy()
            sign_in_t = torch.from_numpy(s_np).to(device=device).contiguous()

        sign_out_t: torch.Tensor | None = None
        if rot_out > 1 and "out_signs" in m["parts"]:
            so_np = np.frombuffer(self._read_part_bytes(m, "out_signs"), dtype=np.uint8).copy()
            sign_out_t = torch.from_numpy(so_np).to(device=device).contiguous()

        if m.get("kind") == "plain8":
            u8_np = np.frombuffer(self._read_part_bytes(m, "u8"), dtype=np.uint8).reshape(N, K).copy()
            u8_t = torch.from_numpy(u8_np).to(device=device).contiguous()
            return {
                "kind": "fitq_plain8",
                "u8": u8_t,
                "s_row": s_row,
                "sign_in": sign_in_t,
                "sign_in_key": str(sign_in_key or ""),
                "sign_out": sign_out_t,
                "rot_in": rot_in,
                "rot_out": rot_out,
                "out_features": N,
                "in_features": K,
            }

        code_id = FITQ_CODE_TO_ID[str(m["code"])]
        unit_val = float(m["unit"])
        streams_np = np.frombuffer(self._read_part_bytes(m, "streams"), dtype=np.uint32).copy()
        streams = torch.from_numpy(streams_np.view(np.int32)).to(device=device).contiguous()

        return {
            "kind": "fitq",
            "streams": streams,
            "s_row": s_row,
            "sign_in": sign_in_t,
            "sign_in_key": str(sign_in_key or ""),
            "sign_out": sign_out_t,
            "rot_in": rot_in,
            "rot_out": rot_out,
            "code_id": code_id,
            "unit": unit_val,
            "out_features": N,
            "in_features": K,
        }

    def load_embed_tokens_bf16_cpu(self) -> torch.Tensor:
        assert self._embed_key is not None
        m = self.tensors[self._embed_key]
        N, K = int(m["shape"][0]), int(m["shape"][1])
        if m.get("kind") == "int8row":
            sc_f32 = np.frombuffer(self._read_part_bytes(m, "scale"), dtype=np.float16).astype(np.float32)
            u8_mv = np.frombuffer(self._read_part_bytes(m, "u8"), dtype=np.uint8).reshape(N, K)
            out = torch.empty((N, K), dtype=torch.bfloat16, device="cpu")
            step = 16384
            for r0 in range(0, N, step):
                r1 = min(r0 + step, N)
                vals = (u8_mv[r0:r1].astype(np.float32) - 128.0) * sc_f32[r0:r1, None]
                out[r0:r1].copy_(torch.from_numpy(vals).to(torch.bfloat16))
            return out
        raw_u16 = np.frombuffer(self._read_part_bytes(m, "data"), dtype=np.uint16).reshape(N, K).copy()
        return torch.from_numpy(raw_u16.view(np.int16)).view(torch.bfloat16)

    def iter_unquantized_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        for canon_w, raw_k in sorted(self.exact_norms.items()):
            m = self.tensors[raw_k]
            sh = tuple(int(x) for x in m["shape"])
            dt = str(m.get("dtype", "BF16")).upper()
            mv = self._read_part_bytes(m, "data")
            if dt == "BF16":
                arr = np.frombuffer(mv, dtype=np.uint16).reshape(sh).copy()
                t = torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
            elif dt == "F32":
                t = torch.from_numpy(np.frombuffer(mv, dtype=np.float32).reshape(sh).copy())
            elif dt == "F16":
                t = torch.from_numpy(np.frombuffer(mv, dtype=np.float16).reshape(sh).copy())
            else:
                raise ValueError(f"Unsupported FITQ exact dtype {dt} for {raw_k}")
            yield canon_w, t

    def close(self) -> None:
        try:
            self._mm.close()
        except BufferError:
            pass
        self._fp.close()


# ============================================================================
# 3. Basalt v2 Dense STQ (`PAIR1`, `.basalt` archive)
# ============================================================================
class BasaltStqSource(BaseGlimmerExtSource):
    format_name = "basalt_stq"

    def __init__(self, basalt_path: Path) -> None:
        self.basalt_path = basalt_path
        self._fp = basalt_path.open("rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)

        magic, ver, nent, _ = struct.unpack_from("<8sIIQ", self._mm, 0)
        if magic != b"BASALTMF" or ver != 2:
            raise ValueError(f"Invalid BASALTMF file {basalt_path}: magic={magic!r} ver={ver}")
        self.sections: dict[str, tuple[int, int]] = {}
        for i in range(nent):
            o = 64 + i * 128
            name = bytes(self._mm[o : o + 64]).split(b"\x00", 1)[0].decode("utf-8")
            off, sz = struct.unpack_from("<QQ", self._mm, o + 64)
            self.sections[name] = (int(off), int(sz))

        moff, msz = self.sections["meta"]
        self.meta = json.loads(bytes(self._mm[moff : moff + msz]).decode("utf-8"))
        self.gguf_tensors: dict[str, dict[str, Any]] = self.meta["tensors"]

        # Parse stq.layout for all 260 STQ PAIR1 matrices
        soff, ssz = self.sections["stq.layout"]
        stq_base, _ = self.sections["stq"]
        self.stq_entries: dict[str, dict[str, Any]] = {}
        for line in bytes(self._mm[soff : soff + ssz]).decode("utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tname = parts[0]
            self.stq_entries[tname] = {
                "type_id": int(parts[1]),
                "rows": int(parts[2]),
                "K": int(parts[3]),
                "rate_n": int(parts[4]),
                "trellis_bytes": int(parts[5]),
                "vec_bytes": int(parts[6]),
                "blob_bytes": int(parts[7]),
                "abs_offset": stq_base + int(parts[8]),
            }

        # Map canonical vLLM prefixes -> (stq_entry_name, row_start, row_count)
        self.quant_map: dict[str, tuple[str, int, int]] = {}
        num_layers = int(self.meta["gguf_kv"]["museglimmer.block_count"])
        qd = int(self.meta["gguf_kv"]["museglimmer.attention.head_count"]) * int(
            self.meta["gguf_kv"]["museglimmer.attention.key_length"]
        )
        kd = int(self.meta["gguf_kv"]["museglimmer.attention.head_count_kv"]) * int(
            self.meta["gguf_kv"]["museglimmer.attention.key_length"]
        )
        for i in range(num_layers):
            qgkv_key = f"blk.{i}.attn_qgkv.weight"
            if qgkv_key in self.stq_entries:
                # QGKV order: ("q_proj", "gate_proj", "k_proj", "v_proj")
                self.quant_map[f"model.layers.{i}.self_attn.q_proj"] = (qgkv_key, 0, qd)
                self.quant_map[f"model.layers.{i}.self_attn.output_gate_proj"] = (qgkv_key, qd, qd)
                self.quant_map[f"model.layers.{i}.self_attn.k_proj"] = (qgkv_key, 2 * qd, kd)
                self.quant_map[f"model.layers.{i}.self_attn.v_proj"] = (qgkv_key, 2 * qd + kd, kd)
            for src_s, dst_s in (
                ("attn_output.weight", "self_attn.o_proj"),
                ("ffn_gate.weight", "mlp.gate_proj"),
                ("ffn_up.weight", "mlp.up_proj"),
                ("ffn_down.weight", "mlp.down_proj"),
            ):
                k = f"blk.{i}.{src_s}"
                if k in self.stq_entries:
                    self.quant_map[f"model.layers.{i}.{dst_s}"] = (k, 0, self.stq_entries[k]["rows"])

        self.vocab_size = len(self.meta["gguf_kv"]["tokenizer.ggml.tokens"])
        self.hidden_size = int(self.meta["gguf_kv"]["museglimmer.embedding_length"])
        self.num_layers = num_layers

    def _read_nvfp4_planes(self, name: str, valid_rows: int) -> torch.Tensor:
        t = self.gguf_tensors[f"{name}.weight"]
        sc_t = self.gguf_tensors[f"{name}.scale"]
        sec_base, _ = self.sections[t.get("section", "gguf")]
        sc_base, _ = self.sections[sc_t.get("section", "gguf")]
        K, R = int(t["shape"][0]), int(t["shape"][1])
        off = sec_base + int(t["offset"])
        tensor_scale = float(struct.unpack_from("<f", self._mm, sc_base + int(sc_t["offset"]))[0])

        code_bytes = R * (K // 2)
        groups = K // 16
        codes = np.frombuffer(self._mm, dtype=np.uint8, count=code_bytes, offset=off).reshape(R, K // 2)
        sc_tiled = np.frombuffer(
            self._mm, dtype=np.uint8, count=R * groups, offset=off + code_bytes
        )
        # Invert checkpoint_museglimmer.scale_tiles:
        #   forward: [R//128, 4, 32, groups//4, 4] -> transpose(0, 3, 2, 1, 4) -> [R//128, groups//4, 32, 4, 4]
        sc = (
            sc_tiled.reshape(R // 128, groups // 4, 32, 4, 4)
            .transpose(0, 3, 2, 1, 4)
            .reshape(R, groups)
        )
        out = torch.empty((valid_rows, K), dtype=torch.bfloat16, device="cpu")
        chunk = 16384
        for s in range(0, valid_rows, chunk):
            e = min(s + chunk, valid_rows)
            out[s:e].copy_(_unpack_nvfp4_planes_chunk(codes[s:e], sc[s:e], tensor_scale))
        return out

    def has_quant_linear(self, prefix: str) -> bool:
        return prefix in self.quant_map

    def load_quant_part(self, prefix: str, device: torch.device) -> dict[str, Any]:
        entry_name, r0, rc = self.quant_map[prefix]
        e = self.stq_entries[entry_name]
        rows_full, K, n = e["rows"], e["K"], e["rate_n"]
        abs_off = e["abs_offset"]
        trellis_bytes = e["trellis_bytes"]
        assert r0 % 32 == 0 and rc % 32 == 0, f"Unaligned STQ slice {r0}:{r0+rc} on {entry_name}"

        # Pair-major trellis [rows_full/32][K/16][2][n] u16 -> contiguous slice along pair-band dim!
        pair_band_bytes = (K // 16) * 4 * n
        t_start = abs_off + (r0 // 32) * pair_band_bytes
        t_len = (rc // 32) * pair_band_bytes
        trellis_np = np.frombuffer(self._mm, dtype=np.uint32, count=t_len // 4, offset=t_start).copy()

        vec_off = abs_off + trellis_bytes
        suh_np = np.frombuffer(self._mm, dtype=np.float16, count=K, offset=vec_off).copy()
        svh_np = np.frombuffer(self._mm, dtype=np.float16, count=rc, offset=vec_off + 2 * K + 2 * r0).copy()

        return {
            "kind": "basalt_stq",
            "trellis_u32": torch.from_numpy(trellis_np.view(np.int32)).to(device=device).contiguous(),
            "suh": torch.from_numpy(suh_np).to(device=device, dtype=torch.float16).contiguous(),
            "svh": torch.from_numpy(svh_np).to(device=device, dtype=torch.float16).contiguous(),
            "suh_key": entry_name,
            "rate_n": n,
            "out_features": rc,
            "in_features": K,
        }

    def load_embed_tokens_bf16_cpu(self) -> torch.Tensor:
        return self._read_nvfp4_planes("token_embd", self.vocab_size)

    def iter_unquantized_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        # Output head (NVFP4_PLANES -> BF16) + all BF16 norms (already HF raw centered norms!)
        yield "lm_head.weight", self._read_nvfp4_planes("output", self.vocab_size)
        gguf_base, _ = self.sections["gguf"]

        def _bf16(tname: str) -> torch.Tensor:
            t = self.gguf_tensors[tname]
            sec_base, _ = self.sections[t.get("section", "gguf")]
            off = sec_base + int(t["offset"])
            arr = np.frombuffer(self._mm, dtype=np.uint16, count=self.hidden_size, offset=off).copy()
            return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)

        yield "model.language_model.norm.weight", _bf16("output_norm.weight")
        norm_map = {
            "attn_norm.weight": "input_layernorm.weight",
            "post_attention_norm.weight": "post_attention_layernorm.weight",
            "ffn_norm.weight": "pre_feedforward_layernorm.weight",
            "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
        }
        for i in range(self.num_layers):
            for src_s, dst_s in norm_map.items():
                yield f"model.language_model.layers.{i}.{dst_s}", _bf16(f"blk.{i}.{src_s}")

    def close(self) -> None:
        try:
            self._mm.close()
        except BufferError:
            pass
        self._fp.close()


# ============================================================================
# 4. Milk Labs Honey E8xE8 Lattice (`honey_e8_codec_manifest.json`)
# ============================================================================
class HoneyE8Source(BaseGlimmerExtSource):
    format_name = "honey_e8"

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.manifest = json.loads((model_dir / "honey_e8_codec_manifest.json").read_text())
        self.specs: dict[str, dict[str, Any]] = self.manifest["tensors"]
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        self.quant_prefixes: dict[str, str] = {}
        self.norm_keys: dict[str, str] = {}
        for raw_pref in self.specs:
            self.quant_prefixes[_canon_glimmer_prefix(raw_pref)] = raw_pref
        for k in self.weight_map:
            if k.endswith(".weight") and not k.endswith("embed_tokens.weight"):
                self.norm_keys[k] = k
        self._handles: dict[str, Any] = {}
        self._unpack = _get_honey_unpack_fn()
        self._workers = min(16, os.cpu_count() or 4)
        self._pool = ThreadPoolExecutor(max_workers=self._workers)

    def _get(self, key: str) -> torch.Tensor:
        fn = self.weight_map[key]
        h = self._handles.get(fn)
        if h is None:
            h = safe_open(str(self.model_dir / fn), framework="pt", device="cpu")
            self._handles[fn] = h
        return h.get_tensor(key)

    def has_quant_linear(self, prefix: str) -> bool:
        return prefix in self.quant_prefixes

    def load_quant_part(self, prefix: str, device: torch.device) -> dict[str, Any]:
        rp = self.quant_prefixes[prefix]
        s = self.specs[rp]
        rows, cols = int(s["shape"][0]), int(s["shape"][1])
        width = cols // 16
        row_bytes = (width // 8) * int(s["packed_bits"])
        packed_np = self._get(f"{rp}.packed").numpy()
        packed_np = np.ascontiguousarray(packed_np.view(np.uint8))
        row_s = self._get(f"{rp}.row_s").to(device=device, dtype=torch.float16).contiguous()

        q = np.empty((rows, cols), dtype=np.int8)
        g = np.empty((rows, width), dtype=np.uint8)
        stride = max(1, (rows + self._workers - 1) // self._workers)
        k_g, max_r2, pbits = int(s["k_g"]), int(s["max_r2"]), int(s["packed_bits"])

        def _worker(r0: int) -> int:
            rn = min(rows - r0, stride)
            if rn <= 0:
                return 0
            return int(
                self._unpack(
                    packed_np.ctypes.data + r0 * row_bytes,
                    rn * width,
                    k_g,
                    max_r2,
                    pbits,
                    q.ctypes.data + r0 * cols,
                    g.ctypes.data + r0 * width,
                )
            )

        errs = list(self._pool.map(_worker, range(0, rows, stride)))
        if any(errs):
            raise ValueError(f"Honey E8 unpack failed for {rp}: {errs}")

        centroids = torch.tensor(HONEY_CENTROIDS[k_g], dtype=torch.float32, device=device)
        # Note: inverse.c computes `signs(key + ".weight", cols)` where key is the raw HF prefix (`rp`).
        signs_f16 = _honey_signs_f16(rp + ".weight", cols).to(device=device)

        return {
            "kind": "honey_e8",
            "q": torch.from_numpy(q).to(device=device).contiguous(),
            "g": torch.from_numpy(g).to(device=device).contiguous(),
            "row_s": row_s,
            "centroids": centroids,
            "signs_f16": signs_f16,
            "out_features": rows,
            "in_features": cols,
        }

    def load_embed_tokens_bf16_cpu(self) -> torch.Tensor:
        return self._get("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()

    def iter_unquantized_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        for canon_w, raw_k in sorted(self.norm_keys.items()):
            yield canon_w, self._get(raw_k)

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        self._handles.clear()


def open_glimmer_ext_source(path: str | Path) -> BaseGlimmerExtSource:
    det = detect_glimmer_ext_format(path)
    if det is None:
        raise ValueError(f"Not a glimmer_ext checkpoint: {path}")
    fmt, resolved = det
    if fmt == "fractional_q4":
        return MetaInt4Source(resolved)
    if fmt == "fitq":
        return FitqSource(resolved)
    if fmt == "basalt_stq":
        return BasaltStqSource(resolved)
    if fmt == "honey_e8":
        return HoneyE8Source(resolved)
    raise ValueError(f"Unsupported glimmer_ext format: {fmt}")
