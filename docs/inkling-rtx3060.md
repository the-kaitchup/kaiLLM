# Inkling 2 Mini on 12 GB RTX 30-Series GPUs

How to run **Inkling 2 Mini** at full speed on 12 GB Ampere cards like the **RTX 3060** (compute capability `8.6`), including 64k-token code generation and optional DSpark speculative decoding. Back to the [README](../README.md#models).

## Quick start

```bash
# 64k-output code & long-context setup (fits 100% in 12 GB VRAM with FP8 KV cache)
kaillm serve kaitchup/Inkling-2-Mini-chimachima-kaiPTQ:Inkling-2-Mini-chimachima-kaiPTQ-Q1_0_S.gguf \
  --kv-cache-dtype fp8 --max-model-len 75776

# Add DSpark speculative decoding for faster coding & reasoning (~81.9 tok/s on RTX 3060)
kaillm serve /path/to/Inkling-2-Mini-chimachima-kaiPTQ-Q1_0_S.gguf \
  --kv-cache-dtype fp8 --max-model-len 75776 --max-num-seqs 1 \
  --dspark /path/to/dspark-drafter.gguf
```

- **Important:** Run `kaillm doctor` after installing and confirm `GGUF_CUDA_extension` is built (automatic during `bash install.sh`). Without the compiled CUDA extension, decode falls back to Triton kernels and runs ~4× slower.
- **Using the card for your desktop too?** If your desktop uses more than ~1 GB of VRAM, add `--max-num-batched-tokens 1024` to reduce startup peak memory by ~1.5 GB.

---

## Measured speed on RTX 3060 12 GB

### 64k-token code generation (8,192-token prompt → 65,536 output tokens, batch 1)

![Inkling 2 Mini Chimachima Q1_0_S — B=1 Code Decode (8k Input, 64k Output)](images/inkling-q1s-64k-small-gpu-b1-code.png)

| Checkpoint | Mode | 8k Code Prefill (tok/s) | 64k-out Decode (tok/s) | Peak VRAM |
| --- | --- | ---: | ---: | ---: |
| Chimachima `Q1_0_S` (5.93 GB) | Standard (FP8 KV, Full GPU) | 826.1 | **53.8** | 10.6 GB |
| Chimachima `Q1_0_S` (5.93 GB) | Speculative decoding (DSpark, Full GPU) | 822.2 | **81.9** | 10.9 GB |

### Comparison vs. llama.cpp (RTX 3060 12 GB, Linux)

Measured against `llama.cpp` `b12870` (Flash Attention, F16 KV cache; `q8_0` KV for the 76k prompt). Numbers are tokens/s:

| Checkpoint | Workload | llama.cpp | kaiLLM |
| --- | --- | ---: | ---: |
| Dondon `Q2_K_XXS` (6.5 GB) | Prefill, 512 / 2,048 tokens | 649 / 674 | **738 / 995** |
| Dondon `Q2_K_XXS` (6.5 GB) | Decode, batch 1 / 8 / 16 | 52.1 / 102.1 / 105.4 | **58.3 / 145.8 / 165.5** |
| Dondon `Q2_K_S` (8 GB) | Prefill, 512 / 2,048 tokens | 686 / 692 | 641 / **729** |
| Dondon `Q2_K_S` (8 GB) | Decode, batch 1 / 4 / 8 | 47.0 / 82.2 / 91.0 | **55.1 / 105.7 / 127.4** |
| Dondon `Q2_K_S` (8 GB) | 76,000-token prompt: prefill / decode | 458 / 32.7 | 413 / **35.6** |
| Chimachima `Q2_K_XXS` (6.5 GB) | Prefill, 512 / 2,048 tokens | Unsupported | **521 / 663** |
| Chimachima `Q2_K_XXS` (6.5 GB) | Decode, batch 1 / 8 | Unsupported | **48.8 / 124.3** |

Accuracy on 64 held-out text windows vs. BF16 (top-10 KL divergence, lower is better):

| Checkpoint | llama.cpp | kaiLLM |
| --- | ---: | ---: |
| Dondon `Q2_K_XXS` (6.5 GB) | 0.0993 | 0.0998 |
| Dondon `Q2_K_S` (8 GB) | 0.0689 | 0.0690 |
| Chimachima `Q2_K_XXS` (6.5 GB) | Unsupported | 0.0615 |

---

<details>
<summary><b>Under the hood &amp; environment switches (advanced)</b></summary>

### What was optimized for `sm_86`
- **Prefill:** Grouped INT8 Tensor-Core GEMMs (`Q8_1` activations × quantized weight codes) across IQ1/IQ2, `Q2_0`, `Q1_0`, and `NVFP4` experts.
- **Decode:** Multi-row CUDA dot-product kernels (4 rows/warp, 4 warps/block), dedicated `Q1_0` tiles, and occupancy-sized Chimachima ITQ kernels.
- **FP8 KV cache on Ampere:** Software FP8 E4M3 decode inside the attention kernels so `--kv-cache-dtype fp8` works cleanly on `sm_86` cards without native FP8 Triton support.
- **Lower startup peak:** vLLM's profiling pass memory is freed before KV allocation (saving 0.9–1.5 GB on 12 GB cards), and expert tensors stream onto the GPU as they load.

### Environment switches

Set any switch to `0` to turn it off, or `1` to force it on another GPU:

| Variable | Path |
| --- | --- |
| `KAILLM_INKLING_IQ_MMQ` | INT8 prefill GEMM for IQ experts |
| `KAILLM_INKLING_NT_MMQ` | INT8 prefill GEMM for `Q2_0`, `Q1_0`, and `NVFP4` experts |
| `KAILLM_INKLING_IQ_I8W` | INT8 code workspace above 8,192 routed rows |
| `KAILLM_MOE_VEC_MULTI` | Rows per warp in IQ decode kernels (`1`, `2`, or `4`) |
| `KAILLM_INKLING_FP8_SOFT` | Software FP8 E4M3 decode in attention kernels |
| `KAILLM_ITQ_GLUE` | Compiled ITQ epilogue |
| `KAILLM_INKLING_EAGER_MAX_T` | Set `combine:0` to re-enable compiled MoE combine |

</details>
