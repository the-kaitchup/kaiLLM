# SPDX-License-Identifier: Apache-2.0
"""Weight loading for Inkling2LoopForCausalLM (names from weights_adapter/inkling.py)."""

from __future__ import annotations

import torch

_GGML_FROM_DTYPE = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 30}


def load_inkling_weights(model, weights) -> set[str]:
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    from . import expert_offload
    from .moe import InklingExperts

    device = next(model.parameters()).device
    plan = expert_offload.begin_load_plan(model, device)
    params = dict(model.named_parameters())
    mods = dict(model.named_modules())
    loaded: set[str] = set()
    for name, w in weights:
        if plan.host_embedding and name.startswith("model.embed_tokens."):
            if expert_offload.store_host_gguf_embedding(model, name, w, device):
                loaded.add(name)
                continue
        if ".experts." in name:
            head, part, kind = name.rsplit(".", 2)
            experts = mods[head]
            if kind == "weight":
                if part.endswith("_scale"):
                    experts.offer(part, "data", w)
                else:
                    experts.offer(part, "type", torch.tensor(_GGML_FROM_DTYPE[w.dtype]))
                    experts.offer(part, "data", w)
            else:
                experts.offer(part, "type" if kind == "qweight_type" else "data", w)
            loaded.add(name)
            continue
        p = params.get(name)
        if p is None:
            raise KeyError(f"Unexpected Inkling weight: {name}")
        store = getattr(p, "_store", None)
        if store is not None:
            store(w)                       # kaiLLM GGUF parameters (qweight / qweight_type)
        elif isinstance(p, torch.nn.Parameter) and not hasattr(p, "weight_loader"):
            if p.numel() != w.numel():
                raise ValueError(f"{name}: {tuple(w.shape)} does not fit {tuple(p.shape)}")
            p.data.copy_(w.reshape(p.shape).to(p.dtype))
        else:
            getattr(p, "weight_loader", default_weight_loader)(p, w)
        loaded.add(name)
    # Release local parameter dict BEFORE fuse_inkling_projections / finalize_load_plan so
    # deleted raw pre-Humming GGUF weights (570-650 MiB!) are freed immediately on GPU!
    params.clear()
    del params
    if plan.host_embedding:
        expert_offload.finalize_host_embedding(model)
    from .fused_proj import fuse_inkling_projections
    fuse_inkling_projections(model, device)
    from .comp import load_compensators
    load_compensators(model, device)       # nothing for a file without kaillm.inkling.comp.version
    plan = expert_offload.finalize_load_plan(model, device, plan)
    load_itq_experts(model, device)
    for name, m in mods.items():
        if isinstance(m, InklingExperts):
            try:
                m.finalize(device)
            except ValueError as e:
                if "missing expert tensor" in str(e) and not getattr(model, "gguf_paths", None):
                    raise ValueError(
                        f"{name}: {e}. The model reference was not recognized as a local GGUF file, so its "
                        "itq-moe experts (and compensators) were not read; serve the .gguf path itself "
                        "or owner/repository:file.gguf") from e
                raise
    from .warmup import register_inkling_warmup
    register_inkling_warmup(model, device)
    return loaded


def load_itq_experts(model, device) -> int:
    """Routed experts stored as itq-moe (yaqa.manifest): one ITQExpertStage per logical tensor, split gate / up
    joined; any expert tensor not in the manifest stays a GGML stage (formats mix per tensor)."""
    import re

    from ..weight_utils import open_gguf_reader
    from ..yaqa_gguf import load_yaqa_components, read_yaqa_manifest
    from . import expert_offload
    from .itq_moe import SplitGateUp

    dev = torch.device(device)
    layers = model.model.layers
    found: dict = {}
    for path in getattr(model, "gguf_paths", []):
        reader = open_gguf_reader(path)
        tensor_map = {tensor.name: tensor for tensor in reader.tensors}
        for name, desc in read_yaqa_manifest(reader).items():
            if desc.get("codec") != "itq-moe":
                continue
            m = re.match(r"blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.weight$", name)
            if m is None:
                raise ValueError(f"itq-moe tensor with an unknown name: {name}")
            layer_idx = int(m.group(1))
            plan = getattr(layers[layer_idx].experts, "_offload_plan", None)
            is_offloaded = plan is not None and plan.is_layer_offloaded(layer_idx)
            comps = load_yaqa_components(
                reader,
                desc,
                tensor_map=tensor_map,
                copy_bytes=(dev.type != "cuda" or is_offloaded),
            )
            found[(layer_idx, m.group(2))] = expert_offload.load_itq_stage_with_plan(
                model, layer_idx, desc, comps, device
            )
    for (L, part), stage in found.items():
        ex = layers[L].experts
        if part == "gate_up":
            ex.itq_gate_up = stage
        elif part == "down":
            ex.itq_down = stage
    for L in {L for (L, part) in found if part in ("gate", "up")}:
        if (L, "gate") not in found or (L, "up") not in found:
            raise ValueError(f"layer {L}: split itq-moe gate / up needs both tensors")
        layers[L].experts.itq_gate_up = SplitGateUp(found[(L, "gate")], found[(L, "up")])
    for L, layer in enumerate(layers):
        ex = layer.experts
        if ex.itq_gate_up is not None and (ex.itq_gate_up.rows != 2 * ex.F or getattr(ex.itq_gate_up, "n", ex.D) != ex.D):
            raise ValueError(f"layer {L}: itq-moe gate_up shape does not match [2 x {ex.F}, {ex.D}]")
        if ex.itq_down is not None and (ex.itq_down.rows != ex.D or ex.itq_down.n != ex.F):
            raise ValueError(f"layer {L}: itq-moe down shape does not match [{ex.D}, {ex.F}]")
    return len(found)
