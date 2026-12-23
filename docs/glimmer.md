# Muse Glimmer 1.5 30B

Run [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) GGUF and `kaiPTQ` (`chimachima` ITQ `V=2, t=10`) checkpoints in kaiLLM with automatic CPU-pinned BF16 `token_embd`, built-in `muse_glimmer` reasoning/tool-call parsers, and optional DFlash-2 speculative decoding.

## Serve a GGUF or kaiPTQ checkpoint

### Dondon (`Q3_K_S`, 13.3 GB VRAM)

```bash
kaillm serve kaitchup/Muse-Glimmer-1.5-30B-dondon-GGUF:Muse-Glimmer-1.5-30B-dondon-Q3_K_S.gguf \
  --tokenizer meta-models/Muse-Glimmer-1.5-30B \
  --served-model-name meta-models/Muse-Glimmer-1.5-30B \
  --max-model-len 262144 --kv-cache-dtype auto \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --extra-vllm-args '["--language-model-only","--dtype","bfloat16","--trust-remote-code"]'
```

### Chimachima (`IQ2_M` kaiPTQ ITQ, 11.5 GB VRAM)

```bash
kaillm serve kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ:Muse-Glimmer-1.5-30B-chimachima-IQ2_M.gguf \
  --tokenizer meta-models/Muse-Glimmer-1.5-30B \
  --served-model-name meta-models/Muse-Glimmer-1.5-30B \
  --max-model-len 262144 --kv-cache-dtype auto \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --extra-vllm-args '["--language-model-only","--dtype","bfloat16","--trust-remote-code"]'
```

### Optional DFlash-2 speculative decoding

Add `--speculative-config` to pair any Muse Glimmer GGUF or `kaiPTQ` checkpoint with the official BF16 DFlash-2 assistant ([`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)) or the compact NVFP4 assistant ([`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), ~1.74 GiB vs ~5.2 GiB BF16):

```bash
kaillm serve ./Muse-Glimmer-1.5-30B-chimachima-IQ2_M.gguf \
  --tokenizer meta-models/Muse-Glimmer-1.5-30B \
  --served-model-name meta-models/Muse-Glimmer-1.5-30B \
  --max-model-len 262144 --kv-cache-dtype auto \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --speculative-config '{"method":"dflash","model":"meta-models/Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":15,"draft_sample_method":"probabilistic"}' \
  --extra-vllm-args '["--language-model-only","--dtype","bfloat16","--trust-remote-code"]'
```

### 16 GB GPUs (RTX 5060 Ti / 5070 Ti / 5080) with NVFP4 DFlash-2

On `<= 18 GiB` GPUs, kaiLLM automatically switches to the `compact` GGUF backend (skipping Humming's `lm_head`/attention repack peak), frees the replaced GPU `token_embd` buffer immediately, defers DFlash's unused `embed_tokens`/`lm_head` allocations, caps unscaled draft RoPE tables to `--max-model-len`, bridges the NVFP4 assistant's `exclude_modules` to `ignore`, sets `KAILLM_KV_GROUPS=auto` to avoid full-attention KV padding, and uses `ITQ_PREFILL=int8` on consumer GeForce Blackwell (`sm_120`).

```bash
VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=67108864 \
kaillm serve kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ:Muse-Glimmer-1.5-30B-chimachima-IQ2_M.gguf \
  --tokenizer meta-models/Muse-Glimmer-1.5-30B \
  --served-model-name meta-models/Muse-Glimmer-1.5-30B \
  --max-model-len 65536 --kv-cache-dtype auto \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --speculative-config '{"method":"dflash","model":"meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant","num_speculative_tokens":15,"draft_sample_method":"probabilistic"}' \
  --extra-vllm-args '["--language-model-only","--dtype","bfloat16","--trust-remote-code"]'
```

## Request tips

- Recommended sampling: `temperature=1.0`, `top_p=0.95`, `top_k=64`.
- When using DFlash-2 at `temperature=1.0`, pass `"draft_sample_method":"probabilistic"` in `--speculative-config` for significantly higher acceptance rates than greedy drafting.
- Set `chat_template_kwargs: {"reasoning_effort": "low" | "medium" | "high" | "xhigh"}` to control reasoning depth.

## Good to know

- `token_embd.weight` (`2.69 GB` BF16 in Dondon, Chimachima, and ISTA-DASLab GGUFs) is automatically pinned in host RAM (`0 B` GPU VRAM, zero-copy CUDA UVA). Set `KAILLM_GLIMMER_CPU_EMBED=0` to keep it on GPU instead.
- All 52 layers use a `3:1` sliding-window (`w=2048`) to full-attention (`iRoPE`) schedule (`13` full-attention layers, `2` KV heads, `head_dim=128`), which keeps long-context KV cache memory compact (`262k` context fits comfortably on a single GPU; `64k` fits on 16 GB GPUs with the NVFP4 assistant).
- Public GGUFs from Unsloth, `ggml-org`, `bartowski`, and `ISTA-DASLab` (`GSQ-RCO`) work out of the box with the same command.
- On `<= 18 GiB` GPUs, `VLLM_GGUF_BACKEND` defaults to `compact` (override with `VLLM_GGUF_BACKEND=humming` on `>= 24 GiB` GPUs or if desired). On consumer GeForce Blackwell (`sm_120`), `ITQ_PREFILL=auto` selects `int8` (~1.88× faster prefill and ~234 MiB lower peak workspace than `bf16`; override with `ITQ_PREFILL=bf16`).
- Validated on RTX PRO 6000 (`sm_120`, 262k context) and 16 GB consumer Blackwell (RTX 5060 Ti, thanks to [@Hachann](https://github.com/the-kaitchup/kaiLLM/issues/10)).
