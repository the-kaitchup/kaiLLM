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
