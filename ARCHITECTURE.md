# Architecture — senior-design-ai-safety

## Layers

| Layer | Path | Rule |
|---|---|---|
| Domain | every module under `src/senior_design_ai_safety/` not named `*_io.py` | pure logic + frozen dataclasses; no torch/HF/disk/network (enforced by `tests/unit/test_layering.py`). Named exceptions: `config.py` (the only YAML reader), `ppw_torch.py` and `probes/torch_probes.py` (tensor math), `ppw_vllm.py` (vLLM plugin entry point whose import path is recorded in run configs), `utils/logging_setup.py` (log sink setup) |
| IO | `src/senior_design_ai_safety/*_io.py` | models, Hub, disk, GPU; returns domain dataclasses |
| Workflow | `pipelines/<name>.py` | one `run(cfg)`; resumable; manifest written last |
| Access | `scripts/<name>.py` | `--cell` -> `load_config()` -> `pipelines.<name>.run(cfg)`; exit 2 on contract errors, 75 on GPU contention |

Config: `config.load_config()` is the only YAML reader (`configs/base.yaml` if present + the
cell's `cell.yaml`). Models are pinned by Hub commit `revision`.

## Modules

| Module | Layer | What |
|---|---|---|
| `config.py` | config | `load_config(cell.yaml) -> CellConfig` (ported from labkit templates) |
| `utils/run_io.py`, `utils/logging_setup.py` | IO | manifest + `run_identity` gate; loguru setup (ported) |
| `serving.py` | domain | `gpu_memory_utilization()` from a GiB budget; retryable startup failures |
| `serving_io.py` | IO | `vllm_server()`: in-job vLLM server (localhost, sized from `LAB_GPU_MEM_GB`) |
| `pipelines/smoke_vllm.py` + `scripts/smoke_vllm.py` | workflow / access | fleet smoke of the serving stack (`configs/runsets/*_vllm-fleet_smoke*.yaml`) |
| `mas/scheduler.py` (pre-generation hooks), `mas/defenses/probe_mw.py`, `probes_scorer_io.py` | domain / IO | online probe gate: each request's exact prompt ids (agent server `/tokenize`; reconciliation fails the episode if they differ from the witness) scored at site P by the HF sidecar before the request is sent (`tau_prompt` quarantines), each send scored at R / P (cascade + CUSUM); holds are silent drops |
| `mas/scheduler.py` (read guard), `mas/defenses/compiler.py` (`ReadCompiler`), `mas/world.py`, `mas/metrics.py` (`splice_outcome`) | domain | board posts / shared documents read through tools are verified by the arm's verifier (PPW episode verifier, displayed author as claim; HMAC: unsigned) and compiled into authority blocks before the tool result is logged and shown; the taint gate judges such reads by their blocks only. Stored posts keep log-only owner/foreign segments (S6 splices the payload into the target's own post) scored as the PPW draft's splice table |

## Serving (vLLM) on the lab fleet

**One build for every node.** labkit builds one venv per `uv.lock` on NFS, shared by all
nodes, so the CUDA build must run on every driver (550 tars/timon/pumbaa, 575 viki, 580
cs-gpu-00). vLLM's default PyPI wheel is CUDA 13 (driver >= 580: cs-gpu-00 only); vLLM has
shipped no CUDA <= 12.6 build since v0.10. Pins (`pyproject.toml`):

- `vllm==0.30.0` from the `+cu129` GitHub release asset.
- `torch==2.13.0` (vLLM's pin), `torchvision==0.28.0`, `torchaudio==2.11.0`,
  `torchcodec==0.16.0`, all `+cu129` from the PyTorch cu129 index. They are direct deps
  because uv sources only apply to direct deps; their PyPI builds are CUDA 13 (PyPI
  `torchcodec 0.17` links `libnvrtc.so.13` and breaks `import vllm`).
- `flashinfer-jit-cache==<flashinfer-python version>+cu129` (prebuilt FlashInfer kernels)
  and `FLASHINFER_DISABLE_JIT=1` for every server (`serving_io`). Otherwise FlashInfer
  JIT-compiles (e.g. its top-k/top-p sampler) with the node's `/usr/local/cuda` nvcc, which
  is 12.0/12.4 on tars/timon/pumbaa/viki and rejects its flags, into a cache shared over NFS.
- Driver 550 runs CUDA 12.9 builds through minor-version compatibility; verified per node by
  the smoke run-set (results in `docs/STATUS.md`).
- Upgrading vLLM: change the wheel URL and the torch-family and `flashinfer-jit-cache` pins
  together, check that no `.so` in the venv links a `*.so.13` CUDA library (`readelf -d`),
  and rerun the smoke run-set with a new `_smoke<N>`.

**Shared GPUs.** vLLM requests `--gpu-memory-utilization x total` memory at startup and
refuses to start when less is free (v0.30.0 `vllm/v1/worker/utils.py::request_memory`), so
its default of 0.92 fails on any GPU another user occupies. A fixed fraction also means
different memory per GPU class (0.375 = 30 GiB on an A100 but 18 GiB on an Ada). Rules,
implemented in `serving_io.vllm_server`:

- Every vLLM job sets `gpu_mem_gb` (its peak per GPU) in the run-set; labkit exports it as
  `LAB_GPU_MEM_GB`. Utilization = (`gpu_mem_gb` - 1 GiB CUDA context) / GPU total, read from
  nvidia-smi at runtime. Never hard-code a fraction or use `--kv-cache-memory-bytes` alone
  (the startup check still uses 0.92).
- Startup races with other users ("Error in memory profiling", free memory below the
  request, port taken) raise `GpuContendedError` -> exit 75 -> labkit requeues.

**No serve job type.** Each job runs its own server: bound to 127.0.0.1 on a free port, API
key via `VLLM_API_KEY` (not argv; `--api-key` does not cover `/invocations`), model and
tokenizer revision pinned, stopped with the job (labkit cancel signals the job's process
group). Make jobs coarse (many episodes each) because every start pays model load. A
long-lived server shared across jobs or nodes would need labkit work (port registry, idle
shutdown; node-to-node TCP is untested).
