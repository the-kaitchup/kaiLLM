# Third-Party Notices

kaiLLM's own code is licensed under **[Apache-2.0](LICENSE)**, like vLLM. Third-party components, format specifications, and model weights retain their original copyright and license terms.

- **vLLM:** Apache-2.0 ([`vllm-project/vllm`](https://github.com/vllm-project/vllm)). The compatible base and retained copyright notices are included in the runtime wheel; required override source is in `runtime-source`.
- **llama.cpp / ggml:** MIT ([`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)). The GGUF reader, selected native decoding/arithmetic portions, and the prebuilt Windows Vulkan/CPU `llama-server.exe` binary used in Zero-CUDA laptop mode come from this project. License texts are in `vendor/licenses`.
- **Humming kernels and tabulate:** Their original licenses are retained under `runtime-source/third-party` and with the runtime distribution.
- **ExLlamaV3 (format & codebook specification):** MIT ([`turboderp/exllamav3`](https://github.com/turboderp/exllamav3)). kaiLLM's native EXL3 loader and self-contained CUDA kernels (`exl3_cuda.cu`) are clean-room implementations compatible with the ExLlamaV3 trellis format, bitshift packing layout, and procedural codebooks (`3inst`, `mcg`, `mul1`). `exllamav3` is not bundled or imported at runtime.
- **QTIP (algorithmic foundation):** Cornell RelaxML ([`Cornell-RelaxML/qtip`](https://github.com/Cornell-RelaxML/qtip); Tseng et al., 2024, *"QTIP: Quantization with Trellises and Incoherence Processing"*). Provides the trellis-coded quantization and 128-point Sylvester Hadamard incoherence formulation underlying EXL3 checkpoints.
- **EXL3-KFC & `buun-llama-cpp`:** MIT ([`spiritbuun/buun-llama-cpp`](https://github.com/spiritbuun/buun-llama-cpp)). kaiLLM's clean-room `exl3_ngram_trellis` (`ng2`–`ng8`) zero-VRAM host-mmap PLE decoder (`exl3/ngram_trellis.py`) and per-expert mixed fractional bitrate compatibility follow the EXL3-KFC specification documented by `spiritbuun`. `buun-llama-cpp` is not bundled.
- **Strata (MoE expert-caching design inspiration & Gyro TQ format reference):**
  - [`Cintu07/strata`](https://github.com/Cintu07/strata) (Apache-2.0): kaiLLM's clean-room per-layer adaptive hot-expert VRAM cache (`adaptive_expert_cache.py`) draws inspiration from Strata's memory-hierarchy MoE caching design (per-layer hot-expert slot distribution, TinyLFU admission with LRU-K eviction, and prefill-to-decode priming), extended with shadow-slot double-buffered async promotion for CUDA-graph compatibility. No source code is bundled.
  - [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT): Reference specification for Agention Gyro / APR trellis GGUF types (`TQ2_T`, `TQK6`, `TQK7`) and `prism.hadamard.*` rotation metadata supported by kaiLLM's clean-room `tq_gyro.py` and `gguf_tq_gyro_moe.cu`.
- **Mistral 5 community checkpoint format specifications (clean-room loaders):**
  - **Project Maya** ([`mw00/project-maya`](https://github.com/mw00/project-maya)): Native Mistral release tensor layout GGUF compatibility (`maya_view.py`).
  - **OXIL** ([`zach0028/oxil`](https://github.com/zach0028/oxil)): OXIL-Q3 and OXIL-Q2.5-FITQ safetensors pack compatibility (`oxil_view.py`, `m5_oxil_moe.cu`).
  - **Sushi-STQ** ([`beamivalice/sushi`](https://github.com/beamivalice/sushi)): `FAST6`/`FAST8`/`PAIR1` STQ safetensors pack compatibility (`sushi_view.py`, `m5_sushi_kernels.cu`).
- **PyTorch, Triton, NVIDIA CUDA, and other installed dependencies:** Their own licenses apply. The installer retrieves pinned upstream distributions.
- **GNU C/C++ runtime libraries:** Their original notices are retained with the runtime. The complete release includes matching corresponding source archives under `vendor/corresponding-source`.

Support for a quantization file format does not bundle its quantizer. Model weights and their model cards carry separate licenses; kaiLLM's Apache-2.0 license does not change those terms.
