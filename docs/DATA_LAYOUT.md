# Data layout and run contract — senior-design-ai-safety

Runs never write into the repo; `results/` holds copies of some aggregate outputs
(`results/README.md`).

| What | Where |
|---|---|
| light results (manifest, metrics, small JSONL, logs) | `~/labdata/senior-design-ai-safety/runs/<run_set_id>/<stage>/<cell_id>/` |
| heavy artifacts (checkpoints, big generations) | `$LAB_CELL_DIR_LOCAL` = `<local>/senior-design-ai-safety/runs/<run_set_id>/<stage>/<cell_id>/` (node-local; empty when the node has no local disk) |
| smoke run-sets (`smoke: true`, id `YYYYMMDD_<purpose>_smoke<N>`) | `~/labdata/senior-design-ai-safety/smoke/<run_set_id>/...` and `<local>/senior-design-ai-safety/smoke/<run_set_id>/...` (same layout; never read as results) |
| interactive debug scratch | `<local>/tmp/senior-design-ai-safety/debug/` (overwrite / delete freely) |
| HF cache | `$HF_HOME` (per node) |

`<local>` is the node's local scratch directory, set in the runner's node configuration.

## Contract with the runner (labkit, or a manual local run)

- Invocation: `python -m scripts.<name> --cell <cell.yaml>` from the repo (or code pin) root,
  `PYTHONPATH=src:.`.
- Env set by labkit: `LAB_CELL_DIR_NFS`, `LAB_CELL_DIR_LOCAL`, `LAB_CODE_PIN_SHA`,
  `LAB_UV_LOCK_SHA256`, `LAB_RUN_SET_ID`, `LAB_STAGE`, `LAB_CELL_ID`, `LAB_NODE`,
  `LAB_ATTEMPT`, `CUDA_VISIBLE_DEVICES`, `LAB_GPU_MEM_GB` when the stage sets `gpu_mem_gb`,
  and `LAB_SMOKE=1` for smoke run-sets. Without labkit, `load_config` falls back to the
  cell.yaml directory for light outputs and no heavy dir.
- Exit codes: `0` done; `2` contract/gate failure (not retried); `75` temporary (retried);
  anything else = failure (retried up to `max_attempts`).
- Each cell writes `manifest.json` last (`utils/run_io.write_manifest`); a done cell with
  the same `run_identity` is skipped, a different one raises.
