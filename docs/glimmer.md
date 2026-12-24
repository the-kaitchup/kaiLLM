# Muse Glimmer 1.5 30B

Run [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) GGUF, `kaiPTQ`, and EXL3-KFC checkpoints in kaiLLM with automatic host-RAM embeddings (saving ~2.7 GB VRAM), built-in reasoning/tool parsers, and optional DFlash-2 speculative decoding. Back to the [README](../README.md#models).

## Quick start

Pick the command that matches your GPU memory:

| Your GPU | Recommended checkpoint | Max context |
| --- | --- | --- |
| **16 GB GPU** *(RTX 4060 Ti, 4070 Ti SUPER, 5060 Ti, 5070 Ti, 5080)* | **Chimachima `IQ2_M`** (11.5 GB VRAM) + optional NVFP4 DFlash-2 | 64k |
| **24–32 GB GPU** *(RTX 3090, 4090, 5090)* | **Chimachima `IQ2_M`**, **Dondon `Q3_K_S`** (13.3 GB VRAM), or **EXL3-KFC `4.35bpw`** (16.7 GB VRAM) | 128k–262k |
| **48–96 GB GPU** *(RTX PRO 6000)* | Any checkpoint + BF16 DFlash-2 | 262k |

### Standard serving (24 GB+ GPUs)

```bash
# Chimachima kaiPTQ (IQ2_M, 11.5 GB VRAM)
kaillm serve kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ:Muse-Glimmer-1.5-30B-chimachima-IQ2_M.gguf \
  --tokenizer meta-models/Muse-Glimmer-1.5-30B \
  --served-model-name meta-models/Muse-Glimmer-1.5-30B \
  --max-model-len 262144 --kv-cache-dtype auto \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --extra-vllm-args '["--language-model-only","--dtype","bfloat16","--trust-remote-code"]'
```

For **Dondon (`Q3_K_S`, 13.3 GB VRAM)**, replace the first line with:
`kaitchup/Muse-Glimmer-1.5-30B-dondon-GGUF:Muse-Glimmer-1.5-30B-dondon-Q3_K_S.gguf`

For **EXL3-KFC (`4.35bpw`, 16.7 GB VRAM)**:
```bash
kaillm serve spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw --max-model-len 32768
```

Public GGUFs from Unsloth, `ggml-org`, `bartowski`, and `ISTA-DASLab` (`GSQ-RCO`) work with the exact same command.

---

## Speculative decoding (DFlash-2)

Pair any Muse Glimmer GGUF or `kaiPTQ` checkpoint with Meta's DFlash-2 draft model for faster generation:

- **16 GB GPUs:** Use the compact **NVFP4 assistant** (`~1.74 GiB` VRAM):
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
- **24 GB+ GPUs:** Use the full **BF16 assistant** (`meta-models/Muse-Glimmer-1.5-30B-assistant`, `~5.2 GiB` VRAM) with `--max-model-len 262144`.

---

## Request tips

- **Recommended sampling:** `temperature=1.0`, `top_p=0.95`, `top_k=64`.
- **Sampling with DFlash-2:** Keep `"draft_sample_method":"probabilistic"` inside `--speculative-config` when using `temperature=1.0` for much higher draft acceptance.
- **Reasoning depth:** Pass `chat_template_kwargs: {"reasoning_effort": "low" | "medium" | "high" | "xhigh"}` in your request body.

## Good to know

- **Automatic VRAM savings:** The `2.69 GB` embedding table (`token_embd.weight`) stays pinned in system RAM (`0 B` GPU VRAM) automatically. Set `KAILLM_GLIMMER_CPU_EMBED=0` if you prefer keeping it on the GPU.
- **Compact long-context memory:** Muse Glimmer uses a 3:1 sliding-window to full-attention schedule (only 13 full-attention layers), so 262k context fits comfortably on 24 GB+ GPUs and 64k fits on 16 GB GPUs alongside the NVFP4 assistant.
- **Automatic 16 GB tuning:** On `<= 18 GiB` GPUs, kaiLLM automatically lowers peak memory during loading and prefill so 16 GB cards (such as RTX 5060 Ti, thanks to [@Hachann](https://github.com/the-kaitchup/kaiLLM/issues/10)) boot smoothly without extra flags.
- Validated on RTX PRO 6000 (262k context), RTX 5090 (EXL3-KFC), and RTX 5060 Ti 16 GB.
