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

## Quantized GGUFs (branch `mistral5-quant`, CPU only so far)

The Dondon (stock GGML types) and Chimachima (`itq-moe`) quantizations of Mistral 5
Nano are GGUF files with architecture `mistral5`, written by m5-forge. llama.cpp's
`mistral5` graph reads them directly. Two CPU-tested pieces in
`vllm_gguf_plugin/mistral5` prepare their serving here:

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

  `GGUFRelease(path).get(name)` is lazy; `release_tensors(path)` iterates over
  every tensor.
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

**Serving with the fork (not done; needs a GPU).**

1. Load the GGUF in place of `--load-format mistral`: `GGUFRelease` yields the
   names that the fork's `load_weights` expects.
2. Replace each `MistralLatentMoE.experts` (a FusedMoE with
   `CLAMPED_RELU2_NO_MUL`) with `Relu2Experts.forward_routed`, with
   `round_dtype=torch.bfloat16` to match the fork's activation rounding. Keep
   the fork's router, latent down/up projections, latent norm and shared
   expert.
3. Serve the dense matrices either as plain BF16/F16 linears or through kaiLLM's
   GGUF linear methods. Several fork linears are MXFP8 + qscale today, so their
   quant config must be switched off for a GGUF load.
4. Check the GPU kernels of the stages for Mistral 5's shapes (L = 768,
   F = 4096, 512 experts, top-10). The Inkling kernels were tuned for other
   shapes, so some paths fall back to the generic kernels.
