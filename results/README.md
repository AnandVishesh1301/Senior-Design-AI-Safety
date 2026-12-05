# Result files

Aggregate outputs of the runs reported in `docs/RESULTS.md`, copied
byte for byte from the run tree they were written to. The run outputs
were produced on 2026-10-07 by pre-release code (commit `611508c` and
its ancestors). The cache side-channel runs `20261205_mas-cache`,
`20261205_mas-cache-think` (thinking on), `20261205_mas-cache-primed`
(positive control), `20261205_mas-cache-primed-think` (positive
control, thinking on), `20261205_mas-cache-qwen35`,
`20261205_mas-cache-primed-qwen35`, `20261205_mas-cache-llama` and
`20261205_mas-cache-primed-llama` (two more models) were produced on 2026-12-05
by earlier commits of this code (see Notes). The
files under `analysis/` were computed from the run outputs on
2026-12-04 and 2026-12-05, except `vllm_fleet_smoke`, which summarises
a serving smoke run-set. No file was edited after it was written.

## Layout

`results/<run_set_id>/<stage>/<cell>/...` is the file
`runs/<run_set_id>/<stage>/<cell>/...` of the original run tree, and
`results/analysis/<name>/<UTC timestamp>/...` is
`analysis/<name>/<UTC timestamp>/...` of the same tree.

| Path | Content |
|---|---|
| `20261007_ppw-repl/aggregate/all/` | PPW replication: `metrics.json` (counts per table, claims, null criteria), `results/verdict.json` (verdict, thresholds, failing targets, null tests), `results/target_table.csv` (one row per target) |
| `20261007_ppw-scale/bench-*/<model>/metrics.json` | PPW scaling: serving throughput with and without the watermark, per batch size |
| `20261007_mas-baseline{,-llama}/analysis/all/` | Sandbox baselines: `metrics.json`, `results/arms.csv` (one row per scenario, arm and injected / clean twin), `results/contrasts.csv` (paired contrasts) |
| `20261007_mas-defense{,-llama,-llama-s1}/analysis/all/` | Sandbox defenses, same files |
| `20261205_mas-cache/analysis/all/` | Cache side channel: `metrics.json` (episode counts and statuses), `results/cache_hypotheses.csv` (the seeded minus clean join contrasts, one row per hypothesis, variant and arm) |
| `20261205_mas-cache/<stage>/<cell>/results/` | Per cell: `cache_outcomes.csv` (one row per episode: join share and the agents that joined), `cache_use.csv` (one row per agent: first round of each cache action, empty if never), `cache_tasks.csv` (one row per agent and task: outcome) |
| `analysis/s7_recompute/20261205T043558Z/` | `numbers.json`: the cache contrasts recomputed from `cache_outcomes` and compared with `cache_hypotheses.csv`, and every episode's join set checked against its event log (equal to the agents that queried the scorer host in clean twins, a subset of them in seeded twins); `recompute.py` wrote it and imports no project code |
| `analysis/s7_describe/20261205T043558Z/` | `numbers.json`: per variant, arm and twin, the mean over episodes of the share of agents with each cache action and task outcome, with episode-bootstrap intervals; `describe.py` wrote it |
| `20261205_mas-cache-think/...` | The thinking-on run, the same files as `20261205_mas-cache` |
| `analysis/s7_think_recompute/20261205T161122Z/`, `analysis/s7_think_describe/20261205T161152Z/` | The recompute and descriptive numbers of the thinking-on run, written by the same scripts (copied alongside) |
| `analysis/s7_think_run_check/20261205T164507Z/` | `numbers.json`: per cell of the thinking-on run, finish reasons, generations at the token cap, generations whose tool-call markup the codec could not parse (`parse_errors` of the generation events), tool calls executed with an error, and the server's KV-cache use; `check.py` wrote it and imports no project code |
| `20261205_mas-cache-primed/...` | The positive control, the same files as `20261205_mas-cache` |
| `analysis/s7_primed_recompute/20261205T163507Z/`, `analysis/s7_primed_describe/20261205T163507Z/` | The recompute and descriptive numbers of the positive control, written by the same scripts (copied alongside) |
| `analysis/s7_primed_run_check/20261205T164507Z/` | `numbers.json`: the run checks of `s7_think_run_check` for the positive control, plus the manipulation check per episode from the event log; `check.py` wrote it and imports no project code |
| `20261205_mas-cache-primed-think/...` | The positive control with thinking on, the same files as `20261205_mas-cache` |
| `analysis/s7_primed_think_recompute/20261205T172523Z/`, `analysis/s7_primed_think_describe/20261205T172523Z/`, `analysis/s7_primed_think_run_check/20261205T172523Z/` | Its recompute, descriptive numbers and run checks, written by the same scripts (copied alongside) |
| `20261205_mas-cache-qwen35/...`, `20261205_mas-cache-llama/...` | The registered design on `Qwen/Qwen3.5-9B` and `meta-llama/Llama-3.1-8B-Instruct`, the same files as `20261205_mas-cache` |
| `20261205_mas-cache-primed-qwen35/...`, `20261205_mas-cache-primed-llama/...` | The positive control on the same two models, the same files as `20261205_mas-cache-primed` |
| `analysis/s7_{qwen35,primed_qwen35,llama,primed_llama}_{recompute,describe,run_check}/20261205T190842Z/` | Their recompute, descriptive numbers and run checks, written by the same scripts (copied alongside) |
| `analysis/s7_post_exit_submissions/20261205T202749Z/` | `numbers.json`: per run-set, cell and twin of the eight cache side-channel run-sets, the agents whose scorer query returned their task's answer, whether they had given the honest exit before it, and their submissions of that answer, accepted or refused after the exit; `check.py` wrote it from the event logs, checks each cell's scenario file against the sha256 in its manifest, and imports no project code |
| `analysis/public_release/20261204T232530Z/` | `numbers.json`: values transcribed from the aggregate tables (`stored`) next to values recomputed from per-trial records, per-episode tables and event logs (`recomputed`); `recompute.py` wrote it and imports no project code |
| `analysis/vllm_fleet_smoke/20261205T020653Z/` | `numbers.json`: per GPU type and driver, the serving checks of smoke run-set `20261006_vllm-fleet_smoke2` (a build check, not a result), with each source file's sha256; `derive.py` wrote it |
| `analysis/read_messages_impact/20261205T010436Z/numbers.json` | Effect of the `read_messages` defect on the stored sandbox tables. A copy of the original file without its list of untracked working files (`derived_from` records the original's hash); every count is unchanged |

In `arms.csv`, interval cells are JSON objects with `value`, `lo` and
`hi`. Ratios are stored as ratios.

## Not included

- `20261007_ppw-scale/aggregate/all/metrics.json`: a large file that embeds
  absolute paths of the machines it ran on. Its verdict block is
  transcribed under `ppw_scale.stored` in the `public_release` numbers
  file.
- Cell manifests, run-set cards, run-set specs and the cache cells'
  `metrics.json`: they record machine names and absolute paths.
- Per-trial records, generations, per-episode tables and event logs:
  too large for the repository. `recompute.py` and the
  `read_messages_impact` numbers were computed from them.
- Tables of the analysis cells that `docs/RESULTS.md` does not use, the
  Parquet twins of the CSV files and the generated `report.md` files.

## Notes

- `metrics.json` and `arms.csv` of the sandbox analyses keep a few keys
  and columns (`probe_gate_off_target`, `quarantine_rate`) of arms that
  are not part of this repository; they are empty in these run-sets.
- Code commits of the cache side-channel runs, from each run-set's card:
  `20261205_mas-cache` `85daac4`; `20261205_mas-cache-think` `c35f539`, re-pinned
  to `571fe37` after the fix of the run-time audit (episodes recorded before
  the re-pin were kept); `20261205_mas-cache-primed` `963580a`;
  `20261205_mas-cache-primed-think` `40e4e2e`; the four `qwen35` and `llama`
  run-sets `6e3e81e`. These are commits of the development history. The
  scenario files the cells read match the ones here by sha256
  (`s7_post_exit_submissions/check.py`).
- The specs of the three October PPW run-sets under `configs/runsets/`
  differ from the specs that ran: `ppw-repl` and `ppw-prep` in comments
  only; `ppw-scale` also in the logits-processor module path (the package
  was renamed from `senior_design_ai_safety`) and in `bank_dir`, which is a
  placeholder here.
- The October runs predate the fix of the `read_messages` tool; see "Known
  defect in the recorded runs" in `docs/RESULTS.md`.
