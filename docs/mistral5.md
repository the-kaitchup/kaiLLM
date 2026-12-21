# Mistral 5 Nano Preview on RTX PRO 6000 (sm_120)

The `mistral5` branch runs Mistral 5 Nano Preview
([`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
revision `9cd610c3`) on GPUs with compute capability 12.0, such as the RTX PRO
6000 Blackwell. Mistral's vLLM fork stays the engine. A kaiLLM runtime family
changes only what the fork can't run on these GPUs.

## Why the fork needs help on sm_120

Mistral's fork
([Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview),
commit `16916ca8d`) targets Hopper and datacenter Blackwell (sm_90 and sm_100).
On sm_120:

- The MXFP4 routed experts go to CuTe kernels that stop with
  `ML5 MXFP4 CuTe experts: kernel does not support current device`.
- Loading lists the checkpoint's safetensors through `runai_model_streamer`,
  which the fork doesn't install.

## What the runtime family does

With `KAILLM_RUNTIME_FAMILY=mistral5`, kaiLLM's vLLM plugin installs only the
Mistral 5 patches, and none of its GGUF integrations:

- **Routed experts (sm_12x only).** With `--moe-backend auto`, the routed
  experts use the `humming` backend, and the packed MXFP4 experts use the
  fork's `Mxfp4MoEMethod`, its Hopper path, instead of the CuTe kernels.
  `KAILLM_MISTRAL5_MOE_BACKEND` selects another backend, and an explicit
  `--moe-backend` is kept. On other GPUs the fork's routing is unchanged.
- **Local checkpoints.** Safetensors are listed from the local directory,
  without `runai_model_streamer`.

The sparse-MQA attention and its top-k indexer need no change: the fork selects
`MistralSparseMQABackend` itself, and its sm_120 kernels pass the fork's tests
(below). Each reroute writes one `kaiLLM mistral5 route ...` line to the
server log the first time it's used.

## Running it

1. Install the fork in its own environment. The validation below used torch
   2.14.0+cu130, transformers 5.27.1, mistral_common 2.0.0rc1, flashinfer
   0.7.6.post1, humming-kernels 0.1.20 and triton 3.8.0.
2. Put `runtime-source/vllm_gguf_plugin` in a directory on `PYTHONPATH`, next
   to a `kaillm_gguf_plugin-0.1.0.dist-info` directory whose `entry_points.txt`
   registers the plugin:

   ```
   [vllm.general_plugins]
   kaillm_gguf = vllm_gguf_plugin:register
   ```

3. Serve with the publisher's flags:

   ```bash
   export KAILLM_RUNTIME_FAMILY=mistral5 PYTHONPATH=/path/to/kaillm-runtime
   python -m vllm.entrypoints.cli.main serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
     --served-model-name mistralai/NemoChonk-Nano-95B-A7B-Preview \
     --tokenizer-mode mistral --config-format mistral --load-format mistral \
     --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
     --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
     --max-model-len 262144
   ```

Requests set `reasoning_effort` (`low`, `high` or `max`) at the top level of the
request body. The Mistral tokenizer mode rejects `chat_template_kwargs`. The
model card's sampling is temperature 1.0, top_p 1.0 and min_p 0.005.

`kaillm serve` doesn't launch this family yet. It resolves models through
`config.json`, and Mistral-format checkpoints don't have one.

To serve a GGUF instead of the release checkpoint, see
[Serving a GGUF](#serving-a-gguf).

## Validation

These checks ran on RTX PRO 6000 Blackwell Server Edition GPUs (96 GB, driver
615.78.08), one server per GPU, at a 262,144-token context.

- **Numerics.** On a 7,826-token prompt, compared with reference computations of
  the same layers, the maximum relative L2 errors were:
  - routed experts (humming W4A16): 0.0043, with identical expert routing;
  - sparse MQA, against an FP8-KV reference: 0.0018;
  - MXFP8 linear layers: 0.0017.
- **The fork's kernel tests on sm_120.**
  - Passing: DeepGEMM sparse-indexer attention (13), fused ops (68),
    `mistral_large5` (52) and per-row top-k (391).
  - Failing: 24 top-k cases, all the BF16 `immediate_cast` refusal, which the
    serving path doesn't use.
  - Skipped: the fused MQA+top-k kernel, which isn't on the sm_120 path.
- **Serving.**
  - The three reasoning levels render distinctly.
  - Prompt token ids match `/tokenize` exactly for plain, system and tool
    conversations, and tool calls parse.
  - A request that fills the window stops with `length` at exactly 262,144
    tokens.
  - Needles are retrieved at up to 250,000 tokens.
  - The FP8 KV cache holds 3.60 to 3.72 million tokens per GPU.

## Quantized GGUFs

kaiLLM serves Mistral 5 GGUFs on the fork through a `mistral5_gguf` quantization
config and model loader (`vllm_gguf_plugin/mistral5/serve.py`). Two GGUF layouts
load:

- `mistral5`, written by m5-forge: the Dondon (stock GGML types) and Chimachima
  (`itq-moe`) quantizations;
- `nemochonk`, upstream llama.cpp's layout: the public GGUFs, and m5-forge's
  `nemochonk` copies of its own files.

### Serving a GGUF

1. Make a serve dir from the release checkpoint, in the fork's environment
   (`serve.py` imports vLLM):

   ```python
   from vllm_gguf_plugin.mistral5.serve import make_serve_dir
   make_serve_dir("/path/to/NemoChonk-Nano-95B-A7B-Preview", "/path/to/serve-dir",
                  gguf="/path/to/model.gguf")
   ```

   The serve dir holds the release `params.json` without `quantization`,
   `converted` and `vision_encoder`, a link to `tekken.json`, and
   `kaillm-gguf.json`, which records the GGUF: every part by absolute path (for
   a split GGUF, pass any part), each part's size and modification time, and the
   decode mode (`decode_bf16=False` by default).
2. Serve it:

   ```bash
   export KAILLM_RUNTIME_FAMILY=mistral5 KAILLM_MISTRAL5_GGUF=1 PYTHONPATH=/path/to/kaillm-runtime
   python -m vllm.entrypoints.cli.main serve /path/to/serve-dir \
     --served-model-name mistralai/NemoChonk-Nano-95B-A7B-Preview \
     --tokenizer-mode mistral --config-format mistral \
     --load-format mistral5_gguf --quantization mistral5_gguf \
     --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
     --max-model-len 262144
   ```

With `KAILLM_MISTRAL5_GGUF` set, the plugin registers the config and the loader
in every vLLM process, the CLI's argument parser included. It also installs the
Mistral 5 patches, even without `KAILLM_RUNTIME_FAMILY`. The value `1` (or
`true`, `yes`, `on`) serves the GGUF that the serve dir records. A path must
name that GGUF. On a serve dir without a record, a path is served only when vLLM
can't reuse a compiled model (see below). `0`, `false`, `no` and `off` turn GGUF
serving off. The loader skips MTP drafter tensors, so serve without
`--speculative-config`.

**One serve dir per GGUF and decode mode.** vLLM caches the compiled model
(torch.compile, AOT by default) under a key made of the serve dir's path and its
own settings. The GGUF is not part of the key. The compiled model holds each
linear part's GGML type, rows and columns, and the decode mode, as constants,
and nothing checks them when vLLM loads it again. A second GGUF served from the
same serve dir would run on the first one's compiled model. So the record binds
a serve dir to one GGUF:

- `make_serve_dir` refuses to bind a recorded dir to another GGUF, a changed
  file or another decode mode. Making the same one again changes nothing.
- The loader refuses a `KAILLM_MISTRAL5_GGUF` path that names another GGUF, a
  part whose size or modification time changed, and a
  `KAILLM_MISTRAL5_DECODE_BF16` setting that differs from the record.
- Without a record, the loader serves a `KAILLM_MISTRAL5_GGUF` path only with
  `enforce_eager` (or compilation mode none) or `VLLM_DISABLE_COMPILE_CACHE=1`.

The cache outlives the serve dir. Never give a serve dir's path to another GGUF
while the cache (`VLLM_CACHE_ROOT`) is kept, even after deleting the dir: name
serve dirs after their GGUF, for example its sha256.

The loader keeps every tensor in its GGUF type:

- Every matmul tensor stays in its stored type on the GPU and runs through
  kaiLLM's GGUF linear dispatch (`linear.gguf_linear`). This covers the linears
  of the fork's quant config, the fork's unquantized GDP `w_decay_beta` and
  indexer `wk_weights_proj`, the head (FP32 logits) and the router (an FP32 GEMM
  on its stored type).
- The routed experts run on kaiLLM's GPU expert stages (`Relu2Experts`, below)
  after the fork's own routing.
- Float parameters (norms, the GDP convolutions, the connection logits, the
  router bias, `A_log` and `dt_bias`) load through the fork's `load_weights`.
- `token_embd` is a BF16 table in pinned host memory, outside the on-GPU bytes,
  that the GPU gathers rows from. A BF16 table keeps its bytes. Any other type
  is dequantized once at load, on the CPU with gguf-py, and rounded to BF16, the
  fork's embedding dtype.
- `KAILLM_MISTRAL5_DECODE_BF16=1` decodes every non-expert matmul tensor to BF16
  at load, for comparison. It needs its own serve dir,
  `make_serve_dir(..., decode_bf16=True)`.

Each load writes one `kaiLLM mistral5_gguf load: {...}` line to the server log:
the GGUF, its architecture and number of parts, the decode mode, the tensors
placed per kind, their types, the embedding type and the CUDA bytes per kind.
For a `nemochonk` file it adds the counts of the inverse transforms (`snap`,
below).

On a mini `mistral5` GGUF at the release's per-layer shapes (m5-forge
`scripts/gpu/serve_check.py`), the served model matches the m5-forge kaiLLM
student at every block, within the student's own prefill-versus-decode rounding,
in eager mode and with CUDA graphs.

### m5-forge GGUFs (`mistral5`)

m5-forge writes its quantizations with architecture `mistral5`. llama.cpp's
`mistral5` graph reads them directly. Two modules in `vllm_gguf_plugin/mistral5`
map them to the fork:

- **`gguf_weights`** maps a `mistral5` GGUF back to the release checkpoint's names
  and values:
  - It splits the packed matrices: `attn_qkv_gate` into `wq`/`wk`/`wv`/`wo_gate`,
    `ssm_beta_alpha` into `w_decay`/`w_beta`, and `ssm_conv1d` into the q/k/v
    convolutions.
  - It inverts the converter's transforms: `A_log = log(-ssm_a)`, and the
    connection logits from the stored read/write/retain factors. Read factors
    come back BF16-exact.
  - It places MoE tensors at the mixer sublayer and dense-FFN tensors at the FFN
    sublayer, as the checkpoint does.
  - It decodes routed experts one at a time.

  `open_release(path)` returns the view for the file's architecture.
  `GGUFRelease(path).get(name)` is lazy, and `release_tensors(path)` iterates
  over every tensor of either layout.
- **`experts`** builds the non-gated, tanh-clamped squared-ReLU routed experts
  (`relu(16 tanh(x / 16))^2`, no gate projection) from two kaiLLM expert stages:
  - `ffn_up_exps` (w1 `[E, F, L]`, read by every slot of a token);
  - `ffn_down_exps` (w2 `[E, L, F]`, one row per slot).

  A stage is a stock GGML stack (`inkling.moe.ExpertStage`) or an `itq-moe`
  tensor (`inkling.itq_moe.ITQExpertStage`). `route()` is the release router:
  sigmoid scores, top-k of score + bias (Nano's `router_bias_space` is `score`),
  and weights normalized and multiplied by `routed_scale`. On CPU, GGML stacks
  run a dequantizing loop that doesn't import vLLM.

`tests/test_mistral5_quant_cpu.py` covers the router, the activation, the
composition over F32, Q8_0 and `itq-moe` stages (including from a GGUF), and
the adapter's layout, names and inverse transforms. m5-forge's
`tests/test_kaillm_mistral5.py` runs the same code on files written by its
converter and exporters:

- The adapter gives back every text tensor.
- A student built on it reproduces the teacher's logits from a lossless GGUF to
  1e-5.
- The experts match the reference expert bank on Chimachima and Dondon exports.
- llama.cpp's logits on a Dondon GGUF are within a median 2% of the student's,
  against a 10% quantization gap to the teacher.

### Public GGUFs (`nemochonk`)

The public Mistral 5 Nano GGUFs come from llama.cpp's converter and
`llama-quantize`, with architecture `nemochonk`. `open_release` gives them
`nemochonk_view.NemochonkRelease`, which reads the file in place and gives the
loader the same release names, row order and values as the `mistral5` view.
Nothing is converted or re-quantized.

- **Names.** The parts of `attn_qkv_gate` and `ssm_beta_alpha` are separate
  tensors: `attn_q`, `attn_k`, `attn_v` and `attn_gate`, and `ssm_alpha` and
  `ssm_beta`. Each one is a part of the fork's fused module in its own GGML
  type, so a group of mixed types loads as it is. `ssm_out` is `attn_output`,
  the MoE shortcut norm is `ffn_pre_exp_norm`, and the latent projections are
  `ffn_latent_down` and `ffn_latent_up`.
- **Row order.** `attn_k`, `attn_v`, `ssm_beta` and the k and v channels of
  `ssm_conv1d` are stored update-major (update, then head). The view reads them
  back head-major: a row gather on the stored bytes for a matrix (with the row
  scale of a scaled type), and a channel gather for the convolution.
- **Values.** The converter computes the connection factors in F32: read =
  σ(x), write = 2σ(x), and retain = 1 − max_forget·σ(−x) on the diagonal of
  `hc_*_mix`. It stores `ssm_a` = −exp(A_log). The view inverts these in
  float64. Where the BF16 value of the result gives the stored factor back
  exactly through the same F32 formula, the view takes it as the checkpoint's
  own BF16 parameter. Elsewhere, such as a factor stored in a BF16 or F16 mix
  tensor, the view keeps the float32 inverse. A factor on or past the edge of
  its range is served at |x| = 30, and one more than 0.05 outside its range is
  refused. The file doesn't store `max_forget`, so it comes from the model
  config. The `mistral5` view's values are unchanged.
- **Factors past the edge.** On the edge, such as a retention of exactly 1.0,
  |x| = 30 gives the stored factor back exactly. Past it, the fork can't apply
  the stored factor. Some public files round a retention just above
  1 − max_forget = 0.9 to below it. Of the six files checked, the one with a
  BF16 mix stores 16 of its 216 retentions as 0.8984375, and the three with an
  F16 mix store 3 each as 0.89990234375. The fork applies 0.9 instead: 1.6e-3
  above the BF16 value, 9.8e-5 above the F16 one. That's closer to the
  checkpoint's retention, which is always above 0.9, but it isn't what
  llama.cpp applies for the same file. The load line's `snap` counts, per factor kind, the BF16 and
  F32 parameters, the factors given back exactly on the edge (`edge`) and those
  clamped to it (`clamped`), and the largest difference between the factor
  applied and the factor stored (`max_delta`).
- **Metadata.** The layout comes from the `nemochonk.*` keys. The loader refuses
  a file whose keys don't match the serve dir's `params.json`
  (`hparam_mismatches`). The file must also route as the fork does: sigmoid
  gating (`expert_gating_func` 2) with renormalized top-k weights
  (`expert_weights_norm` true). Both keys are required, as llama.cpp requires
  them. A GDP decay clamp (`ssm.decay_min` below 0) must match the
  `params.json` `gdp.decay.lower_bound`.
- **Shapes.** llama.cpp's writer pads shapes to four dimensions with ones, and
  one public file mixes two- and four-dimension tensors. `gguf_weights.ggml_ne`
  and the expert stages drop the padding.
- **Split files.** A `gguf-split` file opens from any part. `SplitReader` reads
  every part, checks `split.no`, `split.count` and `split.tensors.count`, and
  serves the tensors of all the parts.

The 15 public files in the test data use these types:

| Tensors | Types |
|---|---|
| Routed experts | IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K, Q3_K, Q4_K, MXFP4 |
| Head | BF16, Q5_K, Q6_K, Q8_0 |
| `token_embd` | BF16, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 |
| Router | F32 |
| Connection factors | BF16, F16, F32 |
| Other tensors | BF16, F32, IQ1_S, IQ2_XXS, IQ4_XS, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 |

Every routed-expert type runs on kaiLLM's GGML expert kernel (`gguf-moe-cuda`;
the packed IQ expert kernels take at most 128 experts). Every other matrix type
runs through the linear dispatch.

`tests/test_mistral5_public_gguf_cpu.py` runs on the CPU:

- m5-forge's `nemochonk.convert` writes a tiny model in both layouts, whole and
  split. Both views give the same names and part bytes, and equal values after
  the same BF16 snap.
- The tensor tables of the 15 public GGUFs
  (`tests/data/mistral5_public_ggufs.json`: names, types, shapes and key-values,
  without weights) give a complete load plan with the release checkpoint's names
  and shapes, and every type routes to a kaiLLM kernel.
  `KAILLM_M5_NEMOCHONK_HEADERS=<path>[:<path>...]` adds other files, read from a
  copy of their header.
- The `token_embd` decode matches gguf-py for Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, BF16,
  F16 and F32.
- Other tests cover split files, the hyperparameter check (routing keys and
  decay clamp included), the inverse transforms (clamped factors counted
  apart), and the serve dir record and its binding to one GGUF and decode mode.

Six of the public files, two of them split, were also checked on the CPU from
the files themselves. Each view opens and inverts its factors to finite values,
and a Q3_K `token_embd` decodes as gguf-py does. Most F32 factors come back
BF16-exact, and factors stored in BF16 or F16 keep the float32 inverse. The
files store the GDP rows update-major, as the view expects. Against m5-forge's
`nemochonk` copy of Dondon, the median row cosine in block 0 is about 0.985 for
`attn_k` and `attn_v` in the stored order, against 0.002 in head-major order.
For `ssm_beta` it's about 0.99 against 0.09.

**Not yet run on a GPU:** the `nemochonk` view, split files, a non-BF16
`token_embd`, mixed-type parts, and the public files' expert and matrix types at
Mistral 5's shapes (512 experts, L = 768, F = 4096).

## Other Blackwell GPUs (`sm_100`, `sm_103`) and DGX Spark (`sm_121`, aarch64)

kaiLLM's native architecture registry (`native/cuda_architecture.py`), Blackwell
kernel gate (`inkling/blackwell.py`), and `_C_gguf` build recipe
(`tests/gpu/build_c_gguf.sh`) support the full Blackwell family:

| Target | GPUs | Host Arch | Minimum `nvcc` | `_C_gguf` `TORCH_CUDA_ARCH_LIST` | Safetensors MXFP4 Routing | GGUF Expert Path (`nemochonk` / `mistral5`) |
|---|---|---|---|---|---|---|
| `sm_100` | B100 / B200 / GB200 | `x86_64` / `aarch64` | `>= 12.9` | `10.0` | Fork native SM100 CuTe DSL | `iq_cuda` / `itq_moe` + `_C_gguf` (`sm_100`) |
| `sm_103` | B300 | `x86_64` | `>= 12.9` | `10.3` | Fork native SM100 CuTe DSL | `iq_cuda` / `itq_moe` + `_C_gguf` (`sm_103`) |
| `sm_120` | RTX PRO 6000 / 5090 / 5080 | `x86_64` | `>= 13.0` | `12.0` | `is_sm12x()` -> Humming / `Mxfp4MoEMethod` | `iq_cuda` / `itq_moe` + `_C_gguf` (`sm_120`) |
| `sm_121` | DGX Spark (GB10, 128 GB UMA) | `aarch64` | `>= 13.0` | `12.1` | `is_sm12x()` -> Humming / `Mxfp4MoEMethod` | `iq_cuda` (GB10 L2 chunking) / `itq_moe` + `_C_gguf` (`sm_121`) |

### DGX Spark (`sm_121`, aarch64) notes

- **Use Mistral's `16916ca8d` aarch64 vLLM fork, NOT kaiLLM's standalone Spark vLLM (`f3871c3cb`).**
  kaiLLM's `native/spark.py` (`CORE_COMMIT = "f3871c3cb"`) is for standalone Inkling/GGUF serving and
  does not ship `vllm.models.mistral.mistral_large5`. Mistral 5 Nano on DGX Spark requires Mistral's
  `Mistral5-NemoChonk-Preview` fork (`16916ca8d`) built for Linux `aarch64`, paired with `nvcc >= 13.0`
  and `_C_gguf` compiled with `TORCH_CUDA_ARCH_LIST=12.1`. Use
  `vllm_gguf_plugin.native.spark.verify_mistral5_spark_env(...)` to verify an environment before serving.
- **Unified Memory (128 GB UMA):** GB10 shares 128 GB between CPU and GPU (`nvidia-smi` reports `[N/A]`
  for VRAM). `inkling/blackwell.py` (`is_gb10`) and `inkling/iq_cuda.py` (`default_expert_chunk`)
  automatically tune workspace chunking for GB10's 24 MiB L2 cache, and `host_tables.host_alias` keeps
  pinned `token_embd` views zero-copy under unified addressing. Size `--gpu-memory-utilization` /
  `--kv-cache-memory-bytes` conservatively to leave host headroom alongside the GGUF weights.
- **SBSA / `aarch64` CUDA toolkits:** On GB200 (`sm_100`, `aarch64`) and DGX Spark (`sm_121`, `aarch64`),
  `tests/gpu/build_c_gguf.sh`, `native/platform_compat.py`, and `native/cuda_toolchain.py` automatically
  resolve `lib`, `lib64`, `targets/aarch64-linux/lib`, and `targets/sbsa-linux/lib` under `CUDA_HOME`.

## Multi-GPU (`tp > 1` / `ep > 1`) and Ampere (`sm_80` / `sm_86`) fallback

**CPU-tested only so far (not yet GPU-validated):** `sm_100`, `sm_103`, `sm_121`,
multi-GPU `tp > 1` / `ep > 1`, and Ampere `sm_80`/`sm_86` serving are covered by
CPU test suites (`tests/test_blackwell_spark_port_cpu.py`,
`tests/test_mistral5_tp_ampere_cpu.py`) and have not yet been run on live GPUs.

- **Rank-local expert sharding (`tp > 1` / `ep > 1`):** `Relu2Experts` and
  `mistral5/serve.py` shard routed experts across ranks by intact experts
  (contiguous range or `expert_map`), preserving GGML and `itq-moe` block256
  rotations without re-quantization. Non-local routed slots are masked before
  summing so vLLM's existing `tensor_model_parallel_all_reduce` reproduces the
  exact global MoE sum. GGUF linears shard column-parallel and row-parallel
  partitions per rank.
- **Ampere (`sm_80` / `sm_86`) DSA lightning indexer fallback:** On GPUs with
  compute capability `< 8.9`, DeepGEMM (`fp8_fp4_*mqa_logits*`) and Triton FP8
  E4M3FN kernels are unsupported. `mistral5/runtime_patches.py` installs
  capability-gated wrappers routing the indexer to
  `mistral5/ampere_indexer.py` (`AmpereSparseAttnIndexer`), which uses a BF16
  K-cache and memory-bounded query-chunked / tiled-K FP32 MQA logits + online
  top-k merge with zero DeepGEMM or FP8 calls, registered as a piecewise CUDA
  graph splitting op (`vllm::kaillm_ampere_sparse_attn_indexer`). On Ada,
  Hopper, and Blackwell (`>= sm_89`), the Ampere wrappers skip installation
  entirely.
