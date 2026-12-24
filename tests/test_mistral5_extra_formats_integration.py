# SPDX-License-Identifier: Apache-2.0
"""End-to-end CPU integration tests for Mistral 5 extra formats wiring:
  - `kaillm.mistral5_launcher.is_mistral5_model` / `is_mistral5_quant_dir` / `_gguf_serve_dir_key`
  - `kaillm.models.resolve_model` (`params.json` + `config.json` directories)
  - `vllm_gguf_plugin.mistral5.serve`: `make_serve_dir`, `gguf_record`, `_gguf_path`,
    `open_checkpoint_view`, `M5LinearMethod`, `M5Router`, `M5ExpertsMethod`, `M5Loader`
    across Maya, Gyro, EXL3, OXIL-Q3, OXIL-FITQ, and Sushi-STQ.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime-source"), str(ROOT / "runtime-source/gguf-reader")]

from safetensors.torch import save_file  # noqa: E402
from kaillm.mistral5_launcher import (  # noqa: E402
    _gguf_serve_dir_key,
    is_mistral5_model,
    is_mistral5_quant_dir,
)
from kaillm.models import resolve_model  # noqa: E402


def _mini_m5_params(**extra) -> dict:
    p = {
        "dim": 128,
        "n_layers": 2,
        "head_dim": 64,
        "hidden_dim": 256,
        "n_heads": 2,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 32,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "hybrid_layer_pattern": "M*",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "dsa": {"topk": 16, "n_heads": 2, "head_dim": 64, "norm_eps": 1e-6, "sharing": "off,full"},
        "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 64, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        "moe": {"num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 1.0, "expert_hidden_dim": 128, "expert_latent_dim": 128, "num_shared_experts": 1},
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    }
    p.update(extra)
    return p


def test_launcher_detection_and_resolve_model(tmp_path):
    # 1. EXL3 directory
    exl3_dir = tmp_path / "m5_exl3"
    exl3_dir.mkdir()
    (exl3_dir / "config.json").write_text(json.dumps({
        "model_type": "nemochonk",
        "architectures": ["NemoChonkForConditionalGeneration"],
        "quantization_config": {"quant_method": "exl3", "codebook": "mul1"},
    }))
    save_file({"model.language_model.norm.weight": torch.ones(128, dtype=torch.bfloat16)}, str(exl3_dir / "model-00001.safetensors"))
    assert is_mistral5_quant_dir(exl3_dir)
    assert is_mistral5_model(exl3_dir)
    assert resolve_model(str(exl3_dir)) == str(exl3_dir.resolve())
    assert len(_gguf_serve_dir_key(exl3_dir)) == 16

    # 2. OXIL-FITQ directory (`params.json` + `omlx_oqh.json`)
    oxil_dir = tmp_path / "m5_oxil_fitq"
    oxil_dir.mkdir()
    (oxil_dir / "params.json").write_text(json.dumps(_mini_m5_params(oxil_quant={"preset": "fitq"})))
    (oxil_dir / "omlx_oqh.json").write_text(json.dumps({"version": 2, "tensors": {}}))
    (oxil_dir / "tekken.json").write_text("{}")
    save_file({"norm.weight": torch.ones(128, dtype=torch.bfloat16)}, str(oxil_dir / "consolidated-00001.safetensors"))
    assert is_mistral5_quant_dir(oxil_dir)
    assert is_mistral5_model(oxil_dir)
    assert resolve_model(str(oxil_dir)) == str(oxil_dir.resolve())

    # 3. OXIL-Q3 directory (`params.json` + `.qweight`)
    oxil_q3_dir = tmp_path / "m5_oxil_q3"
    oxil_q3_dir.mkdir()
    (oxil_q3_dir / "params.json").write_text(json.dumps(_mini_m5_params()))
    save_file({"layers.1.experts.0.w1.qweight": torch.zeros((16, 48), dtype=torch.uint8)}, str(oxil_q3_dir / "consolidated-00001.safetensors"))
    assert is_mistral5_quant_dir(oxil_q3_dir)

    # 4. Sushi-STQ directory (`params.json` + `.trellis_pm` / `sushi_mistral5_pack`)
    sushi_dir = tmp_path / "m5_sushi"
    sushi_dir.mkdir()
    (sushi_dir / "params.json").write_text(json.dumps(_mini_m5_params(sushi_mistral5_pack={"version": 1})))
    save_file({"layers.1.experts.g0.w1.trellis_pm": torch.zeros((1, 1, 1, 2, 24), dtype=torch.int16)}, str(sushi_dir / "consolidated-00001.safetensors"))
    assert is_mistral5_quant_dir(sushi_dir)

    # 5. Official unquantized/MXFP4 Mistral 5 directory MUST NOT be hijacked as quant dir
    official_dir = tmp_path / "m5_official"
    official_dir.mkdir()
    (official_dir / "params.json").write_text(json.dumps(_mini_m5_params()))
    save_file({"layers.1.experts.0.w1.weight": torch.zeros((16, 64), dtype=torch.uint8)}, str(official_dir / "consolidated-00001.safetensors"))
    assert not is_mistral5_quant_dir(official_dir)


def test_make_serve_dir_and_custom_view_loader_e2e(tmp_path, monkeypatch):
    """Exercise `make_serve_dir` + `M5Loader.load_weights` + `M5LinearMethod` + `M5Router` +
    `M5ExpertsMethod` on CPU with a synthetic unified `M5CheckpointView`."""
    pytest.importorskip("vllm.models.mistral.mistral_large5.nvidia.model")
    import vllm.models.mistral.common.layer_pattern as layer_pattern
    import vllm.models.mistral.mistral_large5.nvidia.model as fork_model
    from vllm_gguf_plugin.mistral5 import experts as m5_ex
    from vllm_gguf_plugin.mistral5 import oxil_view, serve

    # Build a minimal directory checkpoint (OXIL-style) for make_serve_dir record validation
    ckpt_dir = tmp_path / "ckpt_dir"
    ckpt_dir.mkdir()
    (ckpt_dir / "params.json").write_text(json.dumps(_mini_m5_params(
        quantization={"qformat_weight": "mxfp8"},
        oxil_quant={"preset": "q3"},
        sushi_mistral5_pack={"v": 1},
    )))
    (ckpt_dir / "tekken.json").write_text("{}")
    save_file({"norm.weight": torch.ones(16, dtype=torch.bfloat16)}, str(ckpt_dir / "consolidated-00001.safetensors"))

    serve_dir = serve.make_serve_dir(None, tmp_path / "serve_dir", gguf=ckpt_dir)
    cleaned_params = json.loads((serve_dir / "params.json").read_text())
    for dropped in ("quantization", "converted", "vision_encoder", "oxil_quant", "sushi_mistral5_pack"):
        assert dropped not in cleaned_params
    rec = serve.read_record(serve_dir)
    assert rec is not None and rec["kind"] == "dir" and rec["gguf"] == str(ckpt_dir.resolve())

    # Synthetic custom view implementing the unified M5CheckpointView contract
    torch.manual_seed(7)
    H, F_dim, E_cnt = 16, 32, 4
    w_q = torch.randn(H, H)
    w_k = torch.randn(H, H)
    w_router = torch.randn(E_cnt, H)
    w_up = torch.randn(E_cnt, F_dim, H)
    w_dn = torch.randn(E_cnt, H, F_dim)

    class _MockStage:
        def __init__(self, w):
            self._w = w.float()
            self.E, self.rows, self.cols = w.shape
            self.nbytes = w.numel() * 4

        def dense(self, e, dtype=torch.float32):
            return self._w[e].to(dtype)

        def run(self, x, ids, shared, pass_index=None):
            k = ids.shape[1]
            flat = ids.reshape(-1)
            out = torch.zeros(flat.numel(), self.rows, dtype=torch.float32)
            xin = x.float()
            for e in flat.unique().tolist():
                sel = (flat == e).nonzero(as_tuple=True)[0]
                rows_in = xin[sel // k] if shared else xin[sel]
                out[sel] = rows_in @ self._w[e].T
            return out

    class _MockCustomView:
        ARCH = "mistral5_oxil"
        format_name = "oxil-q3"
        embedding_type = "BF16"
        safetensors_files = ["consolidated-00001.safetensors"]
        skipped = ["mtp_layers.0.norm.weight"]

        def __init__(self):
            self.closed = False
            self._linears = {
                "layers.0.attention.wq.weight": w_q,
                "layers.0.attention.wk.weight": w_k,
                "layers.0.gate.weight": w_router,
            }

        def iter_float_weights(self):
            yield "norm.weight", torch.ones(H, dtype=torch.float32)

        def linear_release_names(self):
            return list(self._linears.keys())

        def linear_rows(self, rname):
            t = self._linears[rname]
            return int(t.shape[0]), int(t.shape[1])

        def linear_part(self, rname, r0=None, r1=None, c0=None, c1=None, device="cpu"):
            t = self._linears[rname]
            r0 = 0 if r0 is None else r0
            r1 = t.shape[0] if r1 is None else r1
            c0 = 0 if c0 is None else c0
            c1 = t.shape[1] if c1 is None else c1
            return oxil_view.M5DenseLinearPart(t[r0:r1, c0:c1].to(torch.bfloat16)).to(device)

        def moe_sublayers(self):
            return [0]

        def build_experts(self, sublayer, clamp=16.0, device="cpu", round_dtype=None,
                          expert_indices=None, expert_offset=0, global_num_experts=None, expert_map=None):
            return m5_ex.Relu2Experts(_MockStage(w_up), _MockStage(w_dn), clamp=clamp, round_dtype=round_dtype)

        def type_counts(self):
            return {"MXFP8": 2, "OXIL_Q3": 2}

        def close(self):
            self.closed = True

    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    class _FakeRoutedExperts(RoutedExperts):
        def __init__(self):
            nn.Module.__init__(self)
            self.m5_block = None
            self.m5_relu2 = None
            self.m5_shape = (E_cnt, H, F_dim)
            self.m5_global_shape = (E_cnt, H, F_dim)

    fork_map = {
        "layers.0.attention.wq.weight": "model.layers.0.self_attn.q_proj.weight",
        "layers.0.attention.wk.weight": "model.layers.0.self_attn.k_proj.weight",
        "layers.0.gate.weight": "model.layers.0.mlp.gate.weight",
        "layers.0.experts.0.w1.weight": "model.layers.0.mlp.experts.0.w1.weight",
        "norm.weight": "model.norm.weight",
    }

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                wide_residual_max_forget=0.1,
                activation_tanh_clamp_scale=16.0,
                hybrid_layer_pattern="E",
            )
            layer = nn.Module()
            layer.self_attn = nn.Module()
            qk = nn.Module()
            qk.output_sizes = [H, H]
            qk.tp_size = 1
            qk.tp_rank = 0
            qm = serve.M5LinearMethod("model.layers.0.self_attn.qk_proj", fp32=False, bf16=False)
            qm.create_weights(qk, H, [H, H], H, 2 * H, torch.bfloat16)
            qk.quant_method = qm
            layer.self_attn.qk_proj = qk

            layer.mlp = nn.Module()
            layer.mlp.gate = nn.Linear(H, E_cnt, bias=False)
            ex_mod = _FakeRoutedExperts()
            ex_mod.quant_method = serve.M5ExpertsMethod(None, "model.layers.0.mlp.experts")
            layer.mlp.experts = ex_mod

            self.model = nn.Module()
            self.model.layers = nn.ModuleList([layer])
            self.model.norm = nn.Module()
            self.model.norm.weight = nn.Parameter(torch.zeros(H))

        def _packed_weights_mapper(self):
            return SimpleNamespace(orig_to_new_stacked={
                "model.layers.0.self_attn.q_proj.": ("model.layers.0.self_attn.qk_proj.", 0),
                "model.layers.0.self_attn.k_proj.": ("model.layers.0.self_attn.qk_proj.", 1),
            })

        def load_weights(self, weights):
            return {fork_map[n] for n, _ in weights}

    mock_view = _MockCustomView()
    monkeypatch.setenv(serve.ENV_GGUF, "1")
    monkeypatch.delenv(serve.ENV_BF16, raising=False)
    monkeypatch.setattr(serve, "open_checkpoint_view", lambda path, max_forget=None: mock_view)
    monkeypatch.setattr(serve, "_load_device", lambda: "cpu")
    monkeypatch.setattr(serve, "_host_embedding", lambda model, view: None)
    monkeypatch.setattr(fork_model, "map_ml5_weight_name", lambda name, sub: fork_map.get(name))
    monkeypatch.setattr(layer_pattern, "blocks_of_sublayers", lambda pattern: [])

    model = _FakeModel()
    loader = serve.M5Loader(SimpleNamespace())
    loader.load_weights(model, SimpleNamespace(model=str(serve_dir), enforce_eager=True))
    qk = model.model.layers[0].self_attn.qk_proj
    qk.quant_method.process_weights_after_loading(qk)
    ex = model.model.layers[0].mlp.experts
    ex.quant_method.process_weights_after_loading(ex)

    # Verify stacked linear output parity
    x = torch.randn(3, H, dtype=torch.bfloat16)
    y = qk.quant_method.apply(qk, x)
    ref_y = torch.cat([x.float() @ w_q.to(torch.bfloat16).float().T, x.float() @ w_k.to(torch.bfloat16).float().T], dim=-1)
    assert torch.allclose(y.float(), ref_y, atol=2e-2, rtol=2e-2)

    # Verify FP32 router parity
    logits, _ = model.model.layers[0].mlp.gate(x)
    assert logits.dtype == torch.float32
    assert torch.allclose(logits, x.float() @ w_router.to(torch.bfloat16).float().T, atol=1e-2)

    # Verify Relu2Experts forward parity
    ids = torch.tensor([[0, 2], [1, 3], [2, 0]], dtype=torch.int32)
    wts = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]], dtype=torch.float32)
    y_moe = ex.quant_method.apply(ex, x, wts, ids)
    assert y_moe.shape == (3, H) and y_moe.dtype == torch.bfloat16 and torch.isfinite(y_moe).all()
    assert serve.STATS["gguf_arch"] == "mistral5_oxil"
    assert serve.STATS["placed"] == {"linear": 2, "router": 1, "experts": 1, "float": 1}
