# Serving vLLM inside a job

Each GPU stage that needs a model runs its own vLLM OpenAI-compatible server for the
length of the job; no server is shared between jobs. Every start pays the model load,
so stages run many episodes or prompts per job.

## Start and stop (`src/agent_contagion/serving_io.py`)

- `vllm_server(model, revision, log_path, ...)` is a context manager around
  `vllm serve`. It passes `--revision` and `--tokenizer-revision` (an empty revision
  raises), binds `127.0.0.1` on a free port and waits for `/health`.
- The API key is random per server and reaches vLLM through `VLLM_API_KEY`, never
  argv. Callers may not set the flags in `MANAGED_FLAGS` or the variables in
  `MANAGED_ENV`; they pass other flags in `extra_args` and variables in `env`.
- On exit the server's process tree gets SIGTERM, then SIGKILL after a grace period.
- A server with the PPW logits processor is launched as the `ppw_vllm.py` docstring
  describes. It needs vLLM's V1 model runner (do not set `VLLM_USE_V2_MODEL_RUNNER=1`),
  and its race scratch memory is outside vLLM's profile: include it in `gpu_mem_gb`.

## Sizing on shared GPUs (`src/agent_contagion/serving.py`)

vLLM 0.30.0 requests `gpu_memory_utilization x total` bytes at startup and refuses to
start when less is free (`vllm/v1/worker/utils.py::request_memory`). A fixed fraction
therefore fails on a GPU another process partly uses, and means different memory on
GPUs of different sizes. Instead:

- Each serving stage sets `gpu_mem_gb`, its peak memory per GPU, in its run-set
  requirements; the runner exports it as `LAB_GPU_MEM_GB` (or pass `gpu_mem_gb=` to
  `vllm_server`). Without either, `vllm_server` raises.
- `gpu_memory_utilization()` returns `(gpu_mem_gb - CONTEXT_MARGIN_GIB) / total`,
  rounded down, where total is the smallest visible GPU (`visible_gpu_total_mib`,
  which requires `CUDA_DEVICE_ORDER=PCI_BUS_ID`). The margin covers the CUDA context,
  created before vLLM's check.

## Startup contention: exit `75`

If the server exits during startup and its log contains one of
`TRANSIENT_STARTUP_MARKERS` (free memory below the request, `Error in memory
profiling`, `Address already in use`), `vllm_server` raises `GpuContendedError`.
Scripts built with `run_cell(..., contended=True)` exit `75` on it, which the runner
retries as temporary ([DATA_LAYOUT.md](DATA_LAYOUT.md)). Any other failed or
timed-out start raises `ServerStartupError`.

## One CUDA `12.9` build for every driver

One `uv.lock` serves every GPU node. vLLM's default PyPI wheel needs CUDA `13`, that is
driver `580` or newer, and the nodes also run drivers `550` and `575`. `pyproject.toml`
therefore pins CUDA `12.9` builds:

- `vllm==0.30.0` as the `+cu129` wheel of the vLLM GitHub release;
- `torch==2.13.0`, `torchvision==0.28.0`, `torchaudio==2.11.0`, `torchcodec==0.16.0`
  from the PyTorch cu129 index (`explicit = true`: used only by packages that name it
  in `[tool.uv.sources]`). The code imports none of the last three; they are direct
  dependencies so that the lock takes their cu129 builds;
- `flashinfer-jit-cache==0.6.18.post1` (the `flashinfer-python` version in `uv.lock`),
  prebuilt FlashInfer kernels from the FlashInfer cu129 index.

`vllm_server` always sets `FLASHINFER_DISABLE_JIT=1`. Otherwise FlashInfer compiles
kernels such as its top-k/top-p sampler with the node's own nvcc, which on CUDA `12.0`
or `12.4` rejects its flags, into a cache shared between nodes.

A smoke run-set of `scripts.smoke_vllm` passed with these vLLM and torch builds on
drivers `550`, `575` and `580`, on A100 PCIe, A100 SXM4 and `RTX 6000 Ada` GPUs
(`results/analysis/vllm_fleet_smoke/20261205T020653Z/numbers.json`).

## Upgrading vLLM

1. Change the vLLM wheel URL, the torch-family pins and the `flashinfer-jit-cache` pin
   together, to the versions the new release requires, and relock.
2. Check that no `.so` in the environment links a CUDA `13` library (`readelf -d` shows
   no `*.so.13` entry).
3. Run `scripts.smoke_vllm` as a smoke run-set, one cell per driver and GPU type. A
   cell sets `model`, `revision`, `prompt`, `max_tokens`, `max_model_len`, `seed` and
   requires `gpu_mem_gb`; it fails unless two greedy completions match, the server
   stayed within budget and a bf16 matmul is accurate (`pipelines/smoke_vllm.py`).
