# Third-party notices

kaiLLM's own code is licensed under Apache-2.0, like vLLM. Third-party
components retain their existing copyright and license terms.

- **vLLM:** Apache-2.0. The compatible base and retained copyright notices are
  included in the runtime wheel; required override source is in `runtime-source`.
- **llama.cpp / ggml:** MIT. The GGUF reader and selected native decoding and
  arithmetic portions use this work. License texts are in `vendor/licenses`.
- **Humming kernels and tabulate:** their original licenses are retained under
  `runtime-source/third-party`, and with the runtime distribution.
- **ExLlamaV3 (format & codebook specification):** MIT
  ([`turboderp/exllamav3`](https://github.com/turboderp/exllamav3)). kaiLLM's
  native EXL3 loader and self-contained CUDA kernels (`exl3_cuda.cu`) are
  clean-room implementations compatible with the ExLlamaV3 trellis checkpoint
  format, bitshift packing layout, and procedural codebooks (`3inst`, `mcg`,
  `mul1`). `exllamav3` is not bundled or imported at runtime.
- **QTIP (algorithmic foundation):** Cornell RelaxML
  ([`Cornell-RelaxML/qtip`](https://github.com/Cornell-RelaxML/qtip); Tseng et
  al., 2024, *"QTIP: Quantization with Trellises and Incoherence Processing"*).
  Provides the trellis-coded quantization and 128-point Sylvester Hadamard
  incoherence formulation underlying EXL3 checkpoints.
- **EXL3-KFC & `buun-llama-cpp` (`exl3_ngram_trellis` / mixed-`K` EXL3 specification):**
  MIT ([`spiritbuun/buun-llama-cpp`](https://github.com/spiritbuun/buun-llama-cpp)).
  kaiLLM's clean-room `exl3_ngram_trellis` (`ng2`–`ng8`) zero-VRAM host-mmap PLE
  decoder (`exl3/ngram_trellis.py`) and per-expert mixed fractional bitrate
  compatibility follow the EXL3-KFC checkpoint format and row-trellis
  specification documented by `spiritbuun`. `buun-llama-cpp` is not bundled.
- **Strata (MoE expert-caching design inspiration):** Apache-2.0
  ([`Cintu07/strata`](https://github.com/Cintu07/strata)). kaiLLM's clean-room
  per-layer adaptive hot-expert VRAM cache (`adaptive_expert_cache.py` across
  Mistral 5, Inkling, Qwen4, generic GGUF MoEs, and EXL3 MoEs) draws inspiration
  from Strata's memory-hierarchy MoE caching design (per-layer hot-expert slot
  distribution, frequency-gated TinyLFU admission with LRU-K victim selection,
  and prefill-to-decode priming), extended with shadow-slot double-buffered async
  promotion for CUDA-graph compatibility. No Strata source code is bundled.
- **PyTorch, Triton, NVIDIA CUDA and other installed dependencies:** their own
  licenses apply. The installer retrieves pinned upstream distributions.
- **GNU C/C++ runtime libraries:** their original notices are retained with the
  runtime. The complete release includes matching corresponding source archives
  under `vendor/corresponding-source`.

Support for a quantization file format does not bundle its quantizer. The
Cornell YAQA quantization repository is not included in this runtime. Model
weights and their model cards have separate licenses; the engine's Apache-2.0
license does not change those terms.
