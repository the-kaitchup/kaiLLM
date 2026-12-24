# How Does kaiLLM Work?

Frontier models can weigh 15–100+ GB, while most desktop graphics cards have 8–24 GB of VRAM. kaiLLM makes them run fast on consumer hardware by combining compact quantized formats, smart GPU + RAM sharing, speculative decoding, and optional single-pass consensus. Back to the [README](../README.md).

---

## 1. Sharing the work across GPU and RAM

Think of your GPU's VRAM as a kitchen counter and your system RAM as the pantry: the ingredients you reach for constantly stay right on the counter, and the rest wait nearby.

- **When the model fits in VRAM:** Everything stays on the GPU in its compact quantized form — weights are dequantized on the fly inside fused CUDA kernels, never inflated back to full BF16 in memory.
- **When the model is larger than VRAM:** kaiLLM treats your total memory as **GPU VRAM + available system RAM**. Attention layers, routers, and the KV cache stay on the GPU, while excess layers or Mixture-of-Experts (MoE) experts spill automatically to CPU RAM.
- **Adaptive hot-expert VRAM cache:** For large MoE models (like Mistral 5 Nano 95B or Inkling 2 Mini on 8 GB GPUs), only a handful of "specialist" experts are active for each word. kaiLLM learns which experts are hottest during your conversation and keeps them pinned in VRAM, promoting busy experts asynchronously while computing cache misses on the CPU and PCIe bus.
- **Zero-VRAM host tables:** Huge lookup tables that are only touched sparsely — like Qwen4 / DeepSeek-V4.1 **Engram** tables (`--ple`) and Muse Glimmer / Inkling untied embedding tables — stay in system RAM (`0 MB` GPU VRAM) and stream straight into the GPU as needed.

<details>
<summary>Technical details</summary>

- **Weight formats:** Native fused CUDA kernels handle 21 standard GGML/IQ formats, kaiPTQ trellis/ITQ + hybrid NVFP4 weights, native ExLlamaV3 / EXL3-KFC (`exl3_cuda.cu` v4.1b in-register `mma.sync.m16n8k16`), and Mistral 5 packs (Maya, Gyro TQ, OXIL-Q3/FITQ, Sushi-STQ). Standard Hugging Face safetensors (`FP8`, `AWQ`, `GPTQ`, `NVFP4`, `BF16`) delegate directly to vLLM's native loaders.
- **Adaptive expert cache (`adaptive_expert_cache.py`):** Per-layer hot-expert VRAM pool with TinyLFU frequency-gated admission, LRU-K victim selection, shadow-slot double-buffered async promotion for CUDA-graph safety, and a hybrid VRAM + PCIe UVA + CPU miss backend. Design inspired by [Strata](https://github.com/Cintu07/strata).
- **Generic offloading (`cpu_offload.py`):** Enabled automatically (`KAILLM_CPU_OFFLOAD=auto`) across standard GGUF MoEs, EXL3 MoEs, EXL3 Dense models, and native HF safetensors checkpoints (`--cpu-offload-gb`). Disable with `KAILLM_CPU_OFFLOAD=0`.
- **Automatic OOM recovery:** If live startup hits CUDA OOM (for example because a desktop compositor or browser is using extra VRAM), `kaillm serve` automatically trims `--gpu-memory-utilization` and `--max-model-len` and retries cleanly.

</details>

---

## 2. Guess, then check (Speculative decoding)

Generating one token at a time leaves most of a modern GPU waiting on memory bandwidth. Speculative decoding fixes that with a simple idea:

- A **small, fast helper** (a built-in MTP layer, or a compact draft model like DSpark, DFlash-2, or DSpine) quickly guesses the next few tokens.
- The **main model checks all the guesses in a single pass**, keeps the ones it agrees with, and generates the next token itself.
- Because the main model approves every token, you get the **same quality output**, often 1.5–2× higher throughput on code and structured tasks.

See [Speculative decoding options](install.md#speculative-decoding) for how to enable or disable it per model.

---

## 3. Better answers without running tests (`--consensus`)

With `--consensus`, kaiLLM runs several parallel answer streams for your prompt inside a single batched GPU pass (sharing the prompt prefill), then automatically selects the strongest reply — using confidence weighting, Python syntax/structure checks, and static HTML/WebGL hygiene checks — **without ever executing model-generated code on your machine**.

See the **[Consensus decoding guide](../consensus.md)** for benchmark results, flags, and latency tradeoffs.

---

## 4. Tuning speed vs. accuracy

kaiLLM gives you three clean layers of control, from safe defaults to custom tuning:

| Tool | Who it's for | What it changes |
| --- | --- | --- |
| **Default (`--plan exact`)** | Everyone | Full unmodified decoding accuracy |
| **Serving plans (`--plan balanced` / `fast`)** | Easy speed boost on RTX 30/40/50/PRO 6000 | Dynamic 8-bit activation quantization while keeping BF16 KV cache |
| **Auto-tune (`kaillm autotune` / `--trust-me-bro`)** | Power users & one-click deploy | Empirically tests 10 progressively faster speed/quality profiles on your exact `(GPU, model)` and caches the best fit under your accuracy budget ([protocol](AUTOTUNE_AGENT_METHOD.md)) |

---

## Credits & Licenses

kaiLLM's own code is licensed under **[Apache-2.0](../LICENSE)**. It builds on and supports open formats and algorithms from the community:

- **[vLLM](https://github.com/vllm-project/vllm)** (Apache-2.0) — continuous batching, PagedAttention, and OpenAI-compatible serving
- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)** (MIT) — GGUF format, quantized arithmetic, and prebuilt Windows Vulkan/CPU binary for non-NVIDIA laptops
- **[ExLlamaV3](https://github.com/turboderp/exllamav3)** (MIT) & **[QTIP](https://github.com/Cornell-RelaxML/qtip)** — EXL3 trellis format, Hadamard incoherence, and procedural codebooks
- **[`spiritbuun/buun-llama-cpp`](https://github.com/spiritbuun/buun-llama-cpp)** (MIT) — EXL3-KFC mixed-bitrate MoE and host-mmap `exl3_ngram_trellis` format
- **[Strata](https://github.com/Cintu07/strata)** (Apache-2.0) & **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (MIT) — MoE expert-caching design inspiration and Agention Gyro trellis format reference
- **[Project Maya](https://github.com/mw00/project-maya)**, **[OXIL](https://github.com/zach0028/oxil)**, and **[Sushi-STQ](https://github.com/beamivalice/sushi)** — Mistral 5 checkpoint format specifications

See **[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)** for full notices and license details.
