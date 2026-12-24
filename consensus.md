# Consensus Decoding (`--consensus`)

> **Better answers with zero code execution.**
> `--consensus` generates several parallel candidate answers on your GPU at the same time (sharing one prompt read) and automatically returns the strongest reply as a normal OpenAI response. **It never executes model-generated code on your machine.**
>
> **Tradeoff:** Higher latency per request and `N×` decode KV-cache memory. Back to the [README](README.md).

## Quick start

One-click setup (`./setup.sh`, `START-HERE.bat`, `kaillm deploy`) enables `--consensus auto` by default and automatically chooses a stream count (`1..5`) that fits your available GPU memory.

To enable it manually with `kaillm serve`:

```bash
# 2-stream consensus (great speed/quality balance on quantized models)
kaillm serve /path/to/Qwen4-35B-A3B-dondon-IQ2_XXS.gguf \
  --ple /path/to/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --consensus 2
```

### Options

| Flag | Default | What it does |
| --- | --- | --- |
| `--consensus [N]` | `5` *(when bare)* | Number of parallel streams (`auto` in `kaillm deploy`, or `N >= 2`; incompatible with `--dspine`) |
| `--consensus-strategy` | `auto` | Selection method (`auto`, `deepconf`, `self_certainty`, `borda`, `mbr`, `majority`, `logprob`, `bon`) |
| `--consensus-portfolio` | `diverse` | Sampling diversity across streams (`diverse`, `diverse_greedy_anchor`, `identical_t06`, `temp_only`) |
| `--consensus-early-stop` | On | Stops remaining streams early once a winner is guaranteed (`--no-consensus-early-stop` waits for all `N`) |
| `--consensus-top-logprobs` | `20` | Internal top-K logprobs (`0..20`) used for confidence weighting |

- **Skip consensus for one request:** Pass `{"vllm_xargs": {"consensus": 0}}` in the request JSON.
- **Streaming:** Requests with `"stream": true` buffer until the winning stream is selected, then emit the final response.

---

## Measured results (Qwen4-35B-A3B)

All runs below use the **same unified zero-execution selector** across both benchmarks (BF16 KV cache, shared BF16 Engram, zero server-side code execution):

### 1. Coding — LiveCodeBench `v6` (175 problems)

| Model | Single stream (`N=1`) | `--consensus 2` | `--consensus 4` | `--consensus 8` | Best gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B BF16** (69.1 GB) | 76.57% *(134/175)* | 80.00% *(+3.43 pp)* | 82.29% *(+5.71 pp)* | **85.14%** *(149/175)* | **+8.57 pp** |
| **Qwen4-35B-A3B Dondon `IQ2_XXS`** (8 GB) | 54.29% *(95/175)* | **60.57%** *(106/175)* | 59.43% *(104/175)* | **60.57%** *(106/175)* | **+6.29 pp** |

### 2. Long HTML / 3D Artifacts — Voxel Pirate Cove (`Three.js`)

| Model | `--consensus 2` | `--consensus 4` | `--consensus 8` | Render errors / blanks | Interactive 4-way compare (`N = 1, 2, 4, 8`) |
| --- | --- | --- | --- | ---: | --- |
| **Qwen4-35B-A3B BF16** | 49.6 KB (22,494 voxels) | 59.9 KB (26,217 voxels) | 46.4 KB (19,962 voxels) | **0 / 3** | [HTML](docs/consensus/qwen4-bf16-pirate-cove-consensus-compare.html) · [Live preview](https://htmlpreview.github.io/?https://github.com/the-kaitchup/kaiLLM/blob/main/docs/consensus/qwen4-bf16-pirate-cove-consensus-compare.html) |
| **Qwen4-35B-A3B Dondon `IQ2_XXS`** | 30.0 KB | 31.1 KB (50,605 voxels) | 22.7 KB | **0 / 3** | [HTML](docs/consensus/qwen4-dondon-8gb-pirate-cove-consensus-compare.html) · [Live preview](https://htmlpreview.github.io/?https://github.com/the-kaitchup/kaiLLM/blob/main/docs/consensus/qwen4-dondon-8gb-pirate-cove-consensus-compare.html) |

### Key takeaways

- **Big coding lift with zero test execution:** BF16 climbs steadily from `76.57%` to **`85.14%` (+8.57 pp)**, while the compact 8 GB `IQ2_XXS` checkpoint jumps **`+6.29 pp` (`54.29% → 60.57%`)** right away at `N = 2`.
- **Clean long-form HTML/WebGL generation:** All `6 / 6` generated 3D scenes rendered in headless Chromium with `0` console errors and `0` blank frames.
- **Recommended default:** Use **`--consensus 2`** on quantized checkpoints for the best quality gain per GPU cost, or higher `N` on high-precision models when accuracy matters most.

---

## How it works

1. **One shared prompt read, parallel decoding:** `--consensus` enables prefix caching automatically and batches all `N` streams together in one GPU pass (working alongside `--dspark` and native MTP speculative decoding).
2. **Smart sampling diversity:** Rather than generating identical copies, streams vary slightly around your requested temperature and sampling settings to explore genuinely different candidate solutions.
3. **Automatic zero-execution selection (`--consensus-strategy auto`):**
   - **Short / structured answers** (multiple choice, `\boxed{...}`, numbers): confidence-weighted voting using token log-probabilities.
   - **Code & general answers:** Python syntax validation (`ast`) + structural Minimum Bayes Risk (MBR) agreement, preferring cleanly finished replies over truncated ones.
   - **Long HTML / Three.js artifacts:** static HTML/WebGL hygiene checks + confidence & completeness scoring — no browser or code execution required.
4. **Loop & straggler protection:** Automatically cancels redundant streams once a winner is locked in, prevents a single slow stream from stalling a finished answer, and aborts stuck repetition loops.
