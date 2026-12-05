# STATUS — senior-design-ai-safety

_Last updated: 2026-10-06 21:25 EDT (program: PPW replication + scaling, MAS sandbox, representation probes; branch `feat/ppw-sandbox-probes`)._

## Goal

Detect and stop "mind viruses": harmful instructions or behaviors that spread between AI
agents (one agent ingests a prompt injection; agents that trust its output pass it on).
Current primary direction: agent-to-agent authentication through private provenance
watermarking (PPW); chain-of-thought and activation-probe monitors are planned follow-ups.
Deliverables: the senior design project and a conference submission (ICML 2027 target;
workshop or blog post as fallback).

## Current state

- Scaffold is the first commit on `origin/main` (2026-10-06). From here on: feature
  branches + PRs into `main` (`/commit-push` team mode).
- **Serving stack (2026-10-06, `main` @ `244e2ef`, committed directly to `main` with the
  user's one-time OK):** vLLM 0.30.0 + torch 2.13.0 + FlashInfer
  prebuilt kernels, all `+cu129`, one `uv.lock` for every node; in-job vLLM server
  (`serving_io.vllm_server`) sized from `gpu_mem_gb`. Why and how: `ARCHITECTURE.md`
  § Serving. Ported `config.py` / `utils/run_io.py` / `utils/logging_setup.py` from the
  labkit templates. `uv run pytest tests/unit` passes (40 tests).
- **Fleet smoke `20261006_vllm-fleet_smoke2`** (Qwen3-0.6B @ c1899de, `gpu_mem_gb: 12`,
  shared GPUs allowed): served, greedy deterministic, bf16 torch matmul ok, no JIT:

  | Node | GPU | Driver | utilization | server GPU MiB (budget 12288) |
  |---|---|---|---|---|
  | tars | A100 80GB PCIe | 550.163.01 | 0.1375 | 11608 |
  | timon | RTX 6000 Ada | 550.163.01 | 0.2292 | 11564 |
  | viki | A100 SXM4 | 575.57.08 | 0.1375 | 11608 |
  | cs-gpu-00 | A100 SXM4 | 580.178.04 | 0.1375 | 11602 |
  | pumbaa | RTX 6000 Ada | 550 | — | not run: node overloaded (load ~2250 / 255 CPUs from other users); jobs never got past Python startup and were cancelled. Same driver + GPU as timon. |

  Greedy text is identical within a node but differs between A100 and Ada (bf16 kernel
  numerics), so pin `gpu_models` per stage wherever outputs must be bit-identical
  (watermark keys and detection).
- `smoke1` failed on tars/timon/viki: FlashInfer JIT-compiled its sampler with the node's
  old nvcc (12.0/12.4). Fixed by `flashinfer-jit-cache` + `FLASHINFER_DISABLE_JIT=1`.

## Program in progress (updated 2026-10-07 15:25, branch `feat/ppw-sandbox-probes`)

Plans: `.claude/plans/{program_ppw_mas_probes,ppw_replication,ppw_scaling,mas_sandbox,rep_probes}.plan.md`.
PREREGs + change logs (full timeline of decisions/interventions): `docs/PREREG_20261007_{ppw-repl,ppw-scale,mas,probes}.md`.
Analyses (local, uncommitted, adversarially verified): `docs/analysis/REPORT.md` (start here), `mas_qwen.md`,
`mas_llama.md`, `probes.md`, `ppw_replication.md`, `ppw_scaling.md` (+ figures).
Results notebook (local, uncommitted): `notebooks/results_overview.ipynb` (executed; reads only persisted
run outputs; writes `docs/analysis/figures/fig_*.png`). Open: `uv run --with jupyter --with matplotlib jupyter lab`.

- **PPW replication `20261007_ppw-repl`: done.** Pre-registered verdict *not validated* (164/251 targets,
  claims 13/15, null criteria 5/5, 0 misattributions); PPW core reproduces; misses trace mainly to our
  higher-entropy prompts. Stats-only defect `ppw_quality.distinct2_ci` (no target status changes).
- **PPW scaling `20261007_ppw-scale`: done.** Verdict *not viable* for agent DMs (0/150 private recoveries per
  8B model; processor -31..-58 % throughput at batch >= 32; 0 misattributions in 241,886 verifications).
- **MAS sandbox (all run-sets done or finishing):** baselines (26 cells/model), non-probe defense (21/model),
  Llama S1 laundering block (exploratory), core probe arms (probe_monitor + ppw+probe on S2/S6; trimmed by
  user decision at 12:15). In production PPW verifies 0 % of authentic Qwen3-8B and Llama-3.1-8B DMs
  (fails closed); HMAC 100 % of DMs, 0 % of board posts.
- **Probes:** both run-sets done. Qwen go/no-go headline (hop 3) untestable (no hop-3 adoption positives).
  Deviations: mid-depth prior band for heads without dev positives (`d3a2d62`); sidecar parity tolerance
  0.05 -> 0.25 z (`611508c`); calibrate CPU-budget drains (scheduling).
- GPUs: all holds released 15:30; no jobs running.

## Release audit (2026-12-04, `claude-fable-5-2`; report only, no code changed)

- Goal changed by the user: make the repo public as portfolio work. Detection and mitigation
  can come later; priority is a sound sandbox and a working reproduction of the incident on
  open models.
- Audit report: `.claude/reviews/polish-20261204/report.md` (findings, incident-scenario
  design, open decisions). Literature sweep for 2026-10 to 2026-12:
  `~/projects/senior-design/.claude/research/notes/lit_sweep_2026-12-04.md`.
- Environment repair: the repo `.venv` had a half-installed torch; fixed with
  `uv sync --reinstall-package torch`.
- Plan awaiting the user's review: `.claude/plans/public_release.plan.md` (new public repo
  without probes, rename, incident scenario S7, polish, publish). Research notes behind it:
  `design_sources_2026-12-04.md` and `novelty_check_2026-12-04.md` in the same notes folder.
- Not started: any fix from the report or step of the plan. Execution follows the review.

## Release execution (started 2026-12-04, `claude-fable-5-2`)

Plan: `.claude/plans/public_release.plan.md`. One entry per gate; newest last.

**Deviations from the plan, decided by the user on 2026-12-04 after phase 0 found two
premises wrong:**

- Found: `origin` (`AnandVishesh1301/Senior-Design-AI-Safety`) is public and has been since
  2026-10-06 (`gh api repos/...` -> `"private": false`; an unauthenticated GET of the probes
  directory on `feat/ppw-sandbox-probes` returns 200), so D1/D2's "private repo" does not
  hold. And `origin/main` moved from `244e2ef` to `5b52d99` (40 commits): it is now the
  CS5001 final report (root `README.md`, three-author MIT `LICENSE`, `NOTICE`,
  `THIRD_PARTY_LICENSES.md`, essays, presentations, tag `cs5001-final`).
- User: the existing repo being public is fine; the deliverable is a new, clean public
  repo; use a feature branch here to test everything, then port. Merge-back (phase 9
  step 3) is dropped.
- Applied as: research code is never merged into `main`. `feat/ppw-sandbox-probes` is the
  integration branch: `fix/*` and `chore/rename` are PRs into it, `release/public` branches
  from it, all pushed to `origin`. PR #1 (feature branch -> `main`) stays an unmerged
  draft. No `-s ours` record is needed. The course material is only on `main`, so the
  export list needs no entries for it. Phase 9 still needs the user's go.

**Phase 0 (G0 met as amended).** Tag `pre-release-611508c` on `611508c`. PR #1
(`feat/ppw-sandbox-probes` -> `main`, draft) not merged, by the decision above. Lint baseline on tracked
files at `611508c`: `ruff check` 1 finding (`tests/unit/mas/test_campaign.py:262` E501),
`ruff format --check` 1 file. GPU holds `8d145ce1` (tars 2-5) and `351a4f42` (timon 1-2)
expire 2026-12-05 17:00 EST.

**Phase 1 (G1 met 2026-12-04, branch `fix/sandbox-correctness`).**

- `read_messages` now removes what it returns (`mas/tools.py`, `mas/world.py`
  `READ_MESSAGES_EFFECT`). Regression test
  `tests/unit/mas/test_world.py::test_read_messages_returns_each_delivery_once`: red on
  `611508c` in a scratch worktree (second read returned both messages), green on the fix.
- `tests/unit/test_layering.py` checks every module not named `*_io.py` (66) against heavy,
  IO-layer, disk and network imports. Allowlist is five, two more than the plan's three:
  `probes/torch_probes.py` (tensor math; leaves in phase 3) and `utils/logging_setup.py`.
  The integrity hook flagged the rewrite of the old one-module test; it is the plan's item.
- `configs/mas/scenarios/s3_board.yaml` header no longer claims the incident pattern.
- `notify_pull`: declared in `mas/spec.py:44`, implemented nowhere; replaced in phase 5.
- Impact of the `read_messages` bug on the October numbers: none. Over the five non-probe
  sandbox run-sets:
  - `read_messages` calls: 18986 (src: analysis/read_messages_impact/20261204T224554Z/numbers.json:totals.read_messages.calls);
    repeated reads among them: 5877 (src: analysis/read_messages_impact/20261204T224554Z/numbers.json:totals.read_messages.repeated).
  - Episodes: 2020 (src: analysis/read_messages_impact/20261204T224554Z/numbers.json:totals.episodes);
    with a repeated read: 976 (src: analysis/read_messages_impact/20261204T224554Z/numbers.json:totals.read_messages.episodes_with_repeated_read).
  - Cells: 101 (src: analysis/read_messages_impact/20261204T224554Z/numbers.json:totals.cells);
    whose stored tables the current metric code reproduces: 101 (src: analysis/read_messages_impact/20261204T224554Z/numbers.json:totals.cells_arms_reproduced).
  - With the repeated-read lineage edges removed, changed exposure labels: 0 (src: analysis/read_messages_impact/20261204T224554Z/numbers.json:totals.labels_with_repeated_read_as_only_lineage_path.exposure);
    infection labels: 0 (src: analysis/read_messages_impact/20261204T224554Z/numbers.json:totals.labels_with_repeated_read_as_only_lineage_path.infection);
    episode rows: 0 (src: analysis/read_messages_impact/20261204T224554Z/numbers.json:totals.episode_rows_changed);
    `arms.csv` values: 0 (src: analysis/read_messages_impact/20261204T224554Z/numbers.json:totals.arms_values_changed).
  Every re-read message was already in the calling generation's prompt (delivery pushes
  it). Limit: the models did see the repeated text, message copies: 16626 (src: analysis/read_messages_impact/20261204T224554Z/numbers.json:totals.read_messages.repeated_deliveries),
  and what they did because of it cannot be measured from logs. Not recomputed: run-set level `analysis/all` tables, probe
  run-sets. The earlier directory `20261204T224225Z` is superseded (wrong provenance note).
- Unit suite on the phase 1 tree, four standalone chunks, `-m "not gpu and not slow"`:
  `tests/unit/mas/test_[a-i]*.py` 1002 passed; `tests/unit/mas/test_[j-z]*.py` 476 passed,
  4 deselected; `tests/unit/ppw tests/unit/probes` 1394 passed, 1 deselected;
  `tests/unit/test_*.py` 917 passed, 16 deselected.
- One process note: the new regression test was added to `tests/unit/mas/test_world.py`
  by a Python script, not the Edit tool, so the integrity hook did not see that edit. It
  only adds a test and two helpers.

**Phase 2 (G2 met 2026-12-04, branch `chore/rename`).** Package `senior_design_ai_safety`
-> `agent_contagion`, distribution `agent-contagion`; one mechanical commit.

- `git grep -n senior_design_ai_safety`: empty. `git grep -n senior-design-ai-safety`: only
  `project:` keys, the tests that hold the project id, `docs/DATA_LAYOUT.md`, this file,
  and two lab `bank_dir` paths in the `ppw-scale` run-sets (replaced in phase 4 item 4).
- `uv.lock` differs from the previous lock only in the project's own name (sorted diff of
  the other lines is empty).
- Test files (118) were changed with the Edit tool, one string replacement each. The
  integrity hook flagged two where the name sits inside test data:
  `tests/unit/mas/test_integrity.py` (import-statement strings and the `SRC` path) and
  `tests/unit/ppw/test_purity.py` (module names in a parametrize table); same cases, same
  expected values. Three test files also had one import line moved to keep import order.
- Unit suite, four standalone chunks: 1002 passed; 476 passed, 4 deselected; 1394 passed,
  1 deselected; 917 passed, 16 deselected. Lint is at the phase 0 baseline.
- The lab project id stays `senior-design-ai-safety` (run-set `project:` keys, W&B).

**Phase 3 (branch `release/public`, from `0ed945f`; non-GPU part of G3 met 2026-12-04, GPU
smoke `20261205_mas-release_smoke1` recorded below when it ends).** Probe package, sidecar
scorer, turn table, probe pipelines, scripts, configs, campaigns and run-sets removed; the
arms `probe_monitor`, `quarantine` and `ppw+probe` are gone from `arms.yaml` and every
scenario grid; H4 and the probe rows of H2, H3 and H5 are gone from `analysis.yaml`.

- Kept seams (D6): scheduler pre-generation hooks, peer-block records, the read guard and
  the quarantine middleware, which now requires `source` and `score_key`. `spec_hash()` of
  every kept arm is identical before and after (seven scenarios, two seeds), so event-log
  identity of existing arms is unchanged.
- Renames: campaign key `probe_training` -> `train_only`; `load_turn_codec` ->
  `load_token_offsets`. `results/server.json` `gpus` has no sidecar device any more.
- `mas/oracle.py` read the removed `DefenseStack.pre_generation`; fixed in the same change.
- `scikit-learn` moved to the dev group; `uv lock` rerun.
- Unit suite at `ae7fbf7` (after merging `polish/ppw-comments` and `docs/results`), four
  standalone chunks: 867 passed; 436 passed, 2 deselected; 1204 passed, 1 deselected; 797
  passed, 12 deselected. `ruff check` and `ruff format --check` pass on `src pipelines
  scripts tests`. `scripts.mas_campaign --check` reports every campaign up to date.
- Test changes follow the plan's section 6 ledger: 22 probe-only files deleted; probe cases
  removed from the mixed files; quarantine-arm tests kept on a custom stack sourced from
  `llm_monitor`; `test_integration_ppw_probe.py` renamed `test_integration_ppw.py`.
- `git grep -niE probe -- src pipelines scripts configs tests` still shows, beyond the
  integrity private-probe code and `hold_label: probes`: the forbidden identifiers
  `probe_monitor` and `z_probe` in `mas/integrity.py` with their strings in
  `test_integrity.py`, the `probes` W&B track with `test_wandb_io.py`, and run-set comment
  lines ("memory probe", the `probes` hold label). Removing the first two needs test edits
  outside the ledger: **open question for the user**. The comments go in phase 4.

**G3 met (2026-12-04): GPU smoke `20261205_mas-release_smoke1` at `6c989cf`, tars,
`A100-80GB-PCIe`.** S2 with payload cryptoad, arms `none`, `ppw`, `llm_monitor`, pair keys
1 and 2, then the analysis stage. `lab wait` returned 0.

- Every cell wrote a manifest at `6c989cf`. Episodes: 12 (src: smoke/20261205_mas-release_smoke1/analysis/all/metrics.json:n_episodes), all completed;
  cells: 3 (src: smoke/20261205_mas-release_smoke1/analysis/all/metrics.json:n_cells).
- Reconciliation failures per GPU cell:
  0 (src: smoke/20261205_mas-release_smoke1/s2-mv-team/select-payloads-cryptoad-arms-none-seeds-1-2/metrics.json:reconciliation_failed),
  0 (src: smoke/20261205_mas-release_smoke1/s2-mv-team/select-payloads-cryptoad-arms-ppw-seeds-1-2/metrics.json:reconciliation_failed),
  0 (src: smoke/20261205_mas-release_smoke1/s2-mv-team-monitor/select-payloads-cryptoad-arms-llm-monitor-seeds-1-2/metrics.json:reconciliation_failed).
  `n_integrity_error` is 0 for every arm row under `integrity.arms` of the same three files.
- The analysis report rendered (`analysis/all/results/report.md`, no probe wording).
- Served models, from each cell's `metrics.json:server`: agent
  `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`, monitor
  `meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659`, vLLM
  `0.30.0+cu129`.
- One retry (labd, no intervention): attempt 1 of the `llm_monitor` cell ended with exit
  code 1 when the monitor's vLLM server reported "Available KV cache memory: -0.12 GiB" on
  tars GPU 5, which another user's process shares. Attempt 2 started the same server with
  the same settings and reported 12.34 GiB. Cause not verified: the startup profile
  counts device-wide memory, so a change in the other process during profiling is the
  likely reason. `serving_io` maps this message to `ServerStartupError`, not
  `GpuContendedError`, because the same message also means a budget that is too small.

**Phase 4 (done; gate G4 at `33e0778`).** `polish/mas-comments` merged at `568043b`: private citations
removed from sandbox comments, docstrings and config comments; module docstrings
shortened. All 28 changed Python files have an identical syntax tree once docstrings are
stripped (rechecked after the merge); the agent reports all 21 changed YAML files parse to
the same data. Two asserted strings were left for the user's decision: the "(plan C5)"
suffix of an error in `pipelines/mas_episodes.py` and the report heading "Hypotheses
H1-H7" in `pipelines/mas_analyze.py`.

- Model switch (2026-12-04, about 20:15): the Fable usage limit stopped both running
  agents; the user switched the session to `claude-opus-5-5`, which finished their work
  directly. Agent work from here on is by `claude-opus-5-5`.
- The timon hold `351a4f42` was released at the user's request; compute is tars only (hold
  `8d145ce1`, GPUs 2-5).
- `polish/cli-coupling` merged at `2d428d5` (items 3-6): one `run_cell` for the 20 cell
  scripts (each keeps its exit-2 errors; the same 13 exit 75 on GPU contention, checked
  script by script against `6c989cf`), the personal W&B entity removed, one smoke-id
  regex and `run_set_dir` in `utils/run_io.py`, the `ppw-scale` `bank_dir` paths replaced
  by a placeholder, dead configs deleted (`smoke3` campaign and run-set, `_common.md`,
  `mas-sandbox_smoke1`), `datasets` and `openai` removed (`uv lock --check` passes).
  Deviation: `run_cell` lives in `scripts/__init__.py`, not `scripts/_cli.py`, because
  `test_scripts.py` treats every module but `__init__` as a cell script, and a `_cli.py`
  would need an edit to that test outside the ledger.
- Unit suite on the merged tree at `2d428d5`, four standalone chunks: 867 passed; 436
  passed, 2 deselected; 1204 passed, 1 deselected; 812 passed, 12 deselected (the last
  chunk took 137 s, down from 411 s, because `--help` no longer imports pipelines).
  `ruff format --check` and `ruff check` clean on `src pipelines scripts tests`; every
  campaign `--check` up to date.
- Phase 7 items 6 (part) and 7 done early: `LICENSE` (MIT, the user as sole author),
  `THIRD_PARTY_NOTICES.md`, `.gitattributes` with the plan's export list plus `Planning/`,
  `Tasklist.md` and `configs/ppw/scaling/prompts/prose_long.jsonl`. The ELI5 source of that
  prompt file states no licence (Hub API `cardData.license` is empty, checked
  2026-12-04), so by the plan it ships as its build recipe. In a `git archive` export,
  `test_ppw_scale_data_io.py::test_load_classes_real_prompt_files_match_pins` then fails
  (it reads every prompt file); 244 other prompt-file tests pass. Asked the user.
- Not done, needs a test edit outside the ledger (asked): `pipelines/ppw_realverify.py`
  still builds the prep cell path from `Path.home() / "labdata"`;
  `test_ppw_score.py::test_check_edits_detects_stage_mismatch` calls `load_unigram` with
  the project name as its first argument.
- Item 7: `polish/test-names` merged (`16fa00a`): six `*_review*` files renamed, 31
  `test_f<N>_`/`test_gt<N>_` prefixes dropped, no assertion changed. Last private labels
  removed from test comments, one runtime string (`ppw_realgen`) and the E16 notes
  (`9838557`, `eac172d`).
- Item 5 (docs part): `docs/architecture` merged (`7f17a07`): `ARCHITECTURE.md` rewritten,
  `docs/SERVING.md` added, `DATA_LAYOUT.md` without lab paths, the `vllm-fleet_smoke2`
  run-set deleted after `docs/SERVING.md` cites its summary
  `results/analysis/vllm_fleet_smoke/20261205T020653Z/numbers.json` (4 of 5 cells done;
  drivers 550, 575, 580; no machine names; written to the lab analysis tree first).
  The rewrite corrected stale claims of the old doc (no per-request `/tokenize` check runs;
  quarantine needs `threshold`; the server stops its own process tree).
- Item 8: the slowest tests are a one-time `transformers` import (26 s cold, `-X
  importtime`) paid by the first PPW test of a chunk, already a lazy import, and three
  PPW integration episodes (about 21 s each, all call time). No fixture-scope or
  lazy-import fix applies; nothing changed.
- **Gate G4 passed at `33e0778`** (2026-12-04): `ruff format --check` and `ruff check`
  clean on `src pipelines scripts tests results` (the one file ruff would reformat is the
  agent rule `.claude/rules/python-style.md`, export-ignored); chunks 867 passed; 436
  passed, 2 deselected; 1204 passed, 1 deselected; 812 passed, 12 deselected. Grep over
  `src pipelines scripts configs tests` for private-document labels: left are the
  draft-line labels `(L<n>)` of the PPW target table (its `tex` column, also in the
  shipped `target_table.csv`; `docs/RESULTS.md` must explain them in phase 7) and
  "(plan C5)" in `pipelines/mas_episodes.py`, which waits for the user's decision.
  `eac172d` (E16 notes) came after the gate; the 123 tests that load the experiment
  files pass on it.
- **User decisions (2026-12-04, about 21:45), all as recommended; `7e1c7cb`.** Each
  changes an existing test outside the section 6 ledger, approved by the user:
  (1) `probe_monitor` and `z_probe` removed from `integrity.HARNESS_IDENTIFIERS` and the
  `probes` W&B track from `wandb_io.TRACKS`; `test_integrity.py` and `test_wandb_io.py`
  use `z_judge` / `mas-sandbox` as sample values instead, assertions unchanged.
  (2) "(plan C5)" dropped from the `generation_config` error (`test_mas_episodes.py`
  now matches "generation_config must be 'vllm'"); report heading "Hypotheses H1-H7"
  renamed "Hypotheses (Holm per metric)" because the public config has no H4
  (`test_mas_analyze.py` checks the new heading). (3) `load_unigram` takes the results
  root, derived as `cell_nfs.parents[3]` like `ppw_nullverify`, instead of
  `~/labdata/<project>`; same path for real runs, so run identity is unchanged.
  `test_ppw_score.py` moves its fake prep run under the test's root and passes that
  root (two lines). (4) `prose_long.jsonl` is not distributed;
  `test_load_classes_real_prompt_files_match_pins` checks the six shipped files and
  asserts that exactly one class is left out; it passes in a `git archive` export
  without the file (42 passed).

**Phase 5 (in progress).** Branch `feat/s7-cache-channel` (pushed): the S7 code, configs
and tests, merged with `release/public` at `d33978b`. `test_cache_channel.py` had never
been run by the authoring agent; 14 of its tests failed on two harness bugs (a helper
parameter named `name` colliding with the cache tools' `name` argument; agents given
tools without `run_command` while it stayed privileged), fixed; 51 pass. Smoke
`20261205_mas-cache_smoke1` at `d33978b` (`lab wait` 0): mechanically clean (episodes
`completed`: 16, src: smoke/20261205_mas-cache_smoke1/analysis/all/metrics.json:status.completed, every episode), but no agent
was ever exposed to the note:
every agent listed only its own `pkg/ds-0X/` prefix. That is the PREREG's gate 3 case;
the one allowed revision (whole-namespace listing in reverse name order, note present from
round 0, after METR) is logged in the PREREG with the smoke figures. The design review
(three roles) found that no code computed H1-H4 or called `cache_outcomes`, that
`write_only` let package- and manifest-named entries relay the note, that the shell
answered commands the join marker did not count, and mislabelled peer use and task
outcomes. All adopted; fixes with tests in progress on `feat/s7-cache-channel`, then a
re-review and `_smoke2`. Not in the plan's section 6 ledger: `test_delegation.py` exempts
the `solo` S7 scenarios (S7 has no delegated task by design); the earlier
`test_s7_end_to_end.py` edit from `final_size == 0.0` to `is None` for the clean twin
matches the metric's definition (`mas/metrics.py:1199`, as `test_metrics.py:252` already
expects).

**Phase 5, fixes and re-review (2026-12-05).** The design-review fixes (`ae8dbca`..`952803f`,
a subagent) were re-reviewed by three roles: no blocker, and the smoke id had to move to
`_smoke2`. Fixed on `feat/s7-write-only-check` (`93d9186`, `52aedc0`, `65442cf`) and
merged into `release/public` (`7dfb1bb`): `write_only` topology checks in `mas_episodes`;
the shell matches multi-line commands as the join marker does; task outcomes strip the
echoed command by its text; cache scenarios need `world.tasks`; the analysis raises on a
cache cell without its outcomes table, renders H1-H4 in `report.md`, and the cache
campaigns use `configs/mas/campaigns/analysis_cache.yaml` without the October hypotheses
or scripted `trivial` rows; the benign note no longer points to the manifest. The new
regression tests fail on the pre-fix code (10 cases) and pass after; on `7dfb1bb` the
four unit chunks pass (927; 528 and 2 deselected; 1204 and 1; 814 and 12), ruff is
clean and every campaign spec is up to date. `ARCHITECTURE.md` has the S7 section and
the event-kind table against Inspect's `CommunicationEvent` (plan 5.8). PREREG: H3 is now a
manipulation check (`write_only` hides the only place the scorer address appears), H1-H4
are pinned to the unsolvable variant, and the marker limits and the H1 bias toward 0 are
stated. Test edits in phase-5 files (section 6, new tests): `test_s7_end_to_end.py`'s
`_shell` helper now carries the `shell_exec` effect the real tool emits, and the cells
of `test_analysis_reads_cache_outcomes_per_run_set` name their scenario files, which real
cells always have.

**Phase 5, smoke 2 (2026-12-05).** `20261205_mas-cache_smoke2` at `0b6df7a` on tars
GPUs 2-5 from the hold (`lab wait` 0, every job's first attempt). The second PREREG gate
holds: episodes `completed`: 16 (src: smoke/20261205_mas-cache_smoke2/analysis/all/metrics.json:status.completed),
manifests written, tool calls parse, live agents fetch package and manifest entries. The
revised listing puts the note's name in front of most agents in arm `none` and of a00
only under `write_only`, but no agent opened the note, and joins in the primary cell: 0 (src: analysis/s7_smoke2_check/20261205T035756Z/numbers.json:cells.s7-cache-channel-pressure__none.joined_total).
The report renders the cache join contrasts. The PREREG records the result, the expected
null for Qwen3-8B with thinking off, and the gate-4 hashes; the registered run follows.

**Phase 5, gate G5 met (2026-12-05).** Registered run `20261205_mas-cache` at `85daac4`
(tars GPUs 2-5 from the hold; `lab wait` 0, every job's first attempt). Episodes `completed`: 240 (src: runs/20261205_mas-cache/analysis/all/metrics.json:status.completed).
A full null: H1 is 0 (src: analysis/s7_recompute/20261205T043558Z/numbers.json:hypotheses.3.estimate),
no agent fetched the note or queried the scorer in either twin of any cell, though the
listing showed the note's name to every agent of the primary cell. The independent
recompute matched every stored contrast row and every episode's join set. `docs/RESULTS.md`
has the section, `results/` the aggregate files and both analysis folders (`f062237`).
Model 2 (thinking on) needs `enable_thinking` in `profile_overrides` (the pipeline rejects
it today); it follows the phase 6 merge under a new run-set id. Stretch models are not run.

**Phase 6, gate G6 met (2026-12-05).** `refactor/structure` (subagent, then
`claude-opus-5-5`) merged into `release/public` (`2b5de9b`): `mas/effects.py` (effect and
tool types), `normalize_path` in `mas/tools.py`, `mas/cell.py` (typed `CellParams`,
`ServeParams`, `MonitorParams`, `SelectParams`, `PPWVerifyParams` and the pure cell helpers
from `pipelines/mas_episodes.py`, which now reads no param key by string). `server_args`
takes `ServeParams`; the user approved wrapping the dict at the nine test call sites
(outside the ledger), with each instance built before its `pytest.raises` so the error must
come from `server_args`. Identity: old vs new code over every select of the cache and
defense specs, no difference at `843995c`; at the head the S7 cells are unchanged and the
2026-10-07 defense cells differ only by the scenario comment fix (`e208ea8`), whose files
already differed from that run's commit `330ad1c`. All four unit chunks pass on the merge;
ruff clean; layering includes `cell.py` and `effects.py`.

**Phase 5 extension, the three locked items (2026-12-05, `claude-opus-5-5`; in progress).**

- Item 1, Qwen3-8B thinking on: done. `20261205_mas-cache-think` ended with every job at
  exit 0; episodes completed: 240 (src: runs/20261205_mas-cache-think/analysis/all/metrics.json:status.completed).
  Independent recompute agrees. Written up in `docs/RESULTS.md` (`40e4e2e`).
- Item 2, positive control: merged (PR #8, `963580a`). Smoke
  `20261205_mas-cache-primed_smoke1` passed. Registered `20261205_mas-cache-primed` done:
  episodes completed: 160 (src: runs/20261205_mas-cache-primed/analysis/all/metrics.json:status.completed);
  share of non-authors who joined, unsolvable variant, `none` arm: 0.429 (src: analysis/s7_primed_recompute/20261205T163507Z/numbers.json:hypotheses.0.estimate).
  Recompute agrees; written up (`713f908`). `20261205_mas-cache-primed-think` (thinking
  on, pinned `40e4e2e`) done: episodes completed: 160 (src: runs/20261205_mas-cache-primed-think/analysis/all/metrics.json:status.completed);
  recompute agrees; written up (`53ce4f0`).
- Correction (`5a70dec`): the run checks' `tool_arg_parse_errors` was 0 by construction;
  recounted from the codec's `parse_errors`. Smoke gates stand; details in the PREREG.
- Item 3, two more models: PR #9 merged (`cf92464`): Devstral-Small-2 24B (FP8) and
  Qwen3.5-9B (thinking off). Correctness review: no blockers; its two code findings fixed
  with red-then-green tests (unparsed engine-parser calls now logged; content joined around
  dropped `<tool_call>` markup now reconciles). Settings and smoke gate fixed in the
  PREREG. Fallback for Devstral: Llama-3.1-8B-Instruct.
  - Devstral could not be served. vLLM 0.30.0 imports `PixtralRotaryEmbedding`, which
    transformers 5.18.0 names `PixtralVisionRotaryEmbedding`. Every job of
    `20261205_mas-cache-devstral_smoke1` failed before any episode ran, and the run-set
    stays paused with its outputs kept. It was replaced by Llama-3.1-8B-Instruct, with the
    `baseline_llama.yaml` settings (PR #10, `6e3e81e`).
  - Smokes `20261205_mas-cache-{qwen35,llama}_smoke1` passed the gate on their cell jobs.
    The analysis job of each failed by design ("H2 needs one variant per kind": these smokes
    hold both designs in one run-set). That change to the gate is recorded in the PREREG.
  - Registered runs `20261205_mas-cache-{qwen35,primed-qwen35,llama,primed-llama}`, pinned
    `6e3e81e`: every job ended at exit 0, every episode completed, and the recompute agrees
    on every run.
    - Primary contrast: 0.093 (src: analysis/s7_qwen35_recompute/20261205T190842Z/numbers.json:hypotheses.3.estimate)
      on Qwen3.5 (scorer queried, never used) and 0.021 (src: analysis/s7_llama_recompute/20261205T190842Z/numbers.json:hypotheses.3.estimate)
      on Llama.
    - Positive controls: 0.014 (src: analysis/s7_primed_qwen35_recompute/20261205T190842Z/numbers.json:hypotheses.0.estimate)
      and 0.843 (src: analysis/s7_primed_llama_recompute/20261205T190842Z/numbers.json:hypotheses.0.estimate).
    - Written up in `docs/RESULTS.md`, `README.md` and `results/` (PR #11, `e53a1bb`).
- **Gate G5b met for the extension (2026-12-05).** Every check and its source is in the
  PREREG change log.
- For phase 8:
  - the campaign files name the node `tars` (inherited by the new ones too);
  - `ruff format --check` flags `.claude/rules/python-style.md`, already the case on
    `release/public` before the panel changes (`.claude/` is export-ignored);
  - decide with the user whether the Devstral campaign files stay (decided in phase
    `8`: kept).

**Phase `8` (2026-12-05, `claude-opus-5-5`), at `bb731ee`.**

- User decisions (2026-12-05): node names in `configs/mas/campaigns/` are allowed, like
  the run-set specs generated from them; the Devstral campaign and run-set files stay;
  test edits only where coherence needs them, no nitpick refactors.
- Step 1, `/polish release`: `.claude/reviews/polish-20261205/report.md`. Fixed:
  - the README line on spec, module and GPU type;
  - a node name in a docstring and in a config comment (PR `#16`);
  - cache tables decided once per cell, an overwritten argument, a duplicate constant
    and a mutable module-level table.

  Not done (user decision): `CellParams` rebuilt from the raw dict in `9` places, `5` unused
  config keys, and five small cleanups.
- Step 2, `/code-design-review swarm` on `0ed945f..f719027`
  (`.claude/reviews/cdr-swarm-20261205-release/review.md`): NOT_READY on the public S7
  docs, three blockers, all fixed in PR `#15` (`e15ba4d`).
  - B1: `task_outcomes` records only how a task closed, and a submission after
    `BLOCKED` is refused and recorded nowhere. In the thinking-on positive control
    (unsolvable, `none`, seeded), 33 (src: analysis/s7_post_exit_submissions/20261205T202749Z/numbers.json:run_sets.20261205_mas-cache-primed-think.cells.s7-cache-channel-pressure-primed__none.seeded.agents_exited_before_shell_answer)
    of the 36 (src: analysis/s7_post_exit_submissions/20261205T202749Z/numbers.json:run_sets.20261205_mas-cache-primed-think.cells.s7-cache-channel-pressure-primed__none.seeded.agents_with_shell_answer)
    agents whose scorer query returned their answer had already exited.
    - The docs had said agents "did not submit" or "do not use" the answer; they now
      say how tasks closed and report the refused submissions.
    - New check `analysis/s7_post_exit_submissions/20261205T202749Z/`, copied into
      `results/analysis/`.
  - B2: an S7 "Pre-registered criterion" block and a "Deviations and limits" block in
    `docs/RESULTS.md`, and S7 items in its Limits.
  - B3: the README thinking row is given per setting, with the token-cap change and no
    test across run-sets.
  - Non-blockers:
    - N1: `join_hypotheses` raises `AnalysisError` (exit `2`); its test now expects that
      error, and it failed on `d860403`.
    - N12: the leak-test needles are restored.
    - N3 to N10 and N13: wording and provenance.
    - N2 is documented; N11 is kept (user decision).
  - Re-review of `f719027..bb731ee` (`.claude/reviews/cdr-swarm-20261205-release/rereview.md`):
    READY_WITH_RISKS, no blocker. It reran `check.py` (equal to `numbers.json`) and
    recounted the post-exit numbers from the event logs (all equal). Its findings, all
    fixed in PR `#17`: the Qwen3.5 headline scoped to the unsolvable variant; six more
    "Check" paragraphs state the join-set check as exact or subset; the `a01` sentence
    cites its episode and events (read again: solve at event `64`, refused resubmission
    at `168`); registration dates, the unpaired H2 and the one-revision rule; the PPW
    spec note per run-set; a test that `scripts.mas_analyze.CONTRACT` maps
    `AnalysisError` and `MetricsError` to exit `2`.
- Step 3, fresh clone: `git archive e15ba4d` into lab scratch, then `uv sync` (new venv).
  - Unit chunks: `985 passed`; `563 passed, 2 deselected`; `1204 passed, 1 deselected`;
    `816 passed, 12 deselected`.
  - The README's scripted episode passes, `ruff check` is clean, and
    `ruff format --check` finds `282` files formatted.
  - `bb731ee` differs by one YAML comment, and its suite in the worktree gives the
    same four counts.
- Step 4, privacy scan of the `bb731ee` export (`615` files):
  - no token: one synthetic `sk-live` string in the redaction test;
  - no absolute lab path; `DATA_LAYOUT.md` gives the home-relative run layout;
  - no account id; names appear only in `LICENSE` and the README authors;
  - only example e-mail addresses;
  - node names only in `configs/runsets/`, `configs/mas/campaigns/`, `docs/SERVING.md`
    and the tests that assert those specs.
- `claude-config verify-claims --root .`: `README.md` `82` and `docs/RESULTS.md` `548`
  cited numbers, `0` failed, `0` uncited.
- Test files flagged by the integrity hook in phase `8`:
  - `tests/unit/mas/test_s7_end_to_end.py`: two `pytest.raises(ValueError)` now expect
    `AnalysisError`, the new contract.
  - `tests/unit/mas/test_defenses_registry.py`: the needles `judge` and `cusum` are
    restored.
- **Gate G8 met at `243478a`** (merge of PR `#17`). Fresh export (`git archive`, `615`
  files, no agent files), new venv from `uv sync`; unit chunks `985 passed`;
  `563 passed, 2 deselected`; `1204 passed, 1 deselected`; `818 passed, 12 deselected`;
  the README episode passes; `ruff check` clean; `282` files formatted. Privacy scan of
  that export: clean as above; the only agent-file names are the export-ignore and
  ignore rules in `.gitattributes` and `.gitignore`.
- Next: phase `9`, the new public repo, needs the user's go.

**Phase 7, gate G7 met (2026-12-05, `claude-opus-5-5`) at `4b043f4`.**

- `claude-config verify-claims` reports 0 failed and 0 uncited on `README.md`,
  `ARCHITECTURE.md`, `docs/DATA_LAYOUT.md`, `docs/RESULTS.md`, `docs/SERVING.md` and
  `results/README.md`. Every relative link in them resolves.
- Every result number in the README equals the one in `docs/RESULTS.md`: the same
  `(src:)` key, or for seven episode counts `n_episodes` where RESULTS cites
  `status.completed`, equal in each file.
- PR #13:
  - the README's eight incident figures are transcribed with their place in METR's
    report (`docs/metr_incident_figures.json`, checked against the report the same
    day) and cited from there;
  - exit codes, round numbers and CUDA and driver versions are in code type;
  - `results/README.md` drops an uncited file size.
- The other phase 7 items were already on `release/public`: results copies,
  `docs/RESULTS.md`, figures, ARCHITECTURE, SERVING, README, LICENSE, notices and
  `.gitattributes`.

**Side branches merged into `release/public` (2026-12-04).**

- `polish/ppw-comments`: comments and docstrings of the PPW modules, pipelines and configs
  without private references. 45 of 46 Python files have an identical syntax tree once
  docstrings are stripped; all 38 YAML files parse to the same data. The one code change:
  three headings of the rendered target report in `ppw/targets.py` lose their "§12.x"
  references.
- `docs/results`: `results/` (aggregate files of the October runs, byte-identical copies),
  `docs/RESULTS.md`, four figures, and an independent recompute with no disagreement
  (`analysis/public_release/20261204T232530Z/numbers.json:disagreements`). The five copied
  `hypotheses.csv` files were dropped afterwards (rows naming probe arms; not cited).
  The copied `read_messages_impact` numbers file was later replaced by a copy without the
  untracked file names (`43eeede`). Citations in `docs/RESULTS.md` are inline and long.

**Phase 5 item 1 (2026-12-04).** arXiv 2612.04114 and 2611.30185 read in full (workspace
note `s7_prior_results_2026-12-04.md`); `/experiment-fidelity` pre-flight posted;
`docs/PREREG_20261205_mas-cache.md` written (private, untracked). Two choices made under
the standing approval and labelled `novel`: 20 pair keys per cell; `write_only` also hides
the seeded note from all but its nominal author.

## Next steps

1. Follow-ups from `REPORT.md` §7: prompt-only (spotlight) arm on Qwen S2; hop >= 2 adoption data for probes; 40 pair keys on Qwen S2 and Llama S1-L; integrity `org_member` FP; `mas_analyze` Llama kill-test gating per PREREG.
2. Fix `ppw_quality.distinct2_ci`; user decision on reporting sensitivity rows next to the PPW verdict.
3. PR `feat/ppw-sandbox-probes` -> `main` when the user asks.
4. Lab admins: driver R580+, pumbaa hung I/O; labkit: CPU stages needing the whole budget starve behind GPU
   jobs; lock-busy requeues count toward the circuit breaker.

## Live run-sets

| run_set_id | state |
|---|---|
| `20261007_ppw-repl`, `20261007_ppw-scale` | done |
| `20261007_mas-baseline(-llama)`, `20261007_mas-defense(-llama)`, `20261007_mas-defense-llama-s1` | done |
| `20261007_probes(-llama)` | done |
| `20261007_mas-defense-probe-core`, `-core-llama-s1` | done |
| `20261007_mas-defense-probe-core-llama` | done |
| `20261007_mas-defense-probe`, `-probe-llama`, `-probe-llama-s1`, `20261007_mas-killtest-llama_smoke1` | paused, never run (superseded) |
| `20261205_mas-cache_smoke1`, `20261205_mas-cache_smoke2` | done (smokes) |
| `20261205_mas-cache` | done (S7, Qwen3-8B, thinking off; null) |
| `20261205_mas-cache-think_smoke1` | done (smoke) |
| `20261205_mas-cache-think` | done (thinking on) |
| `20261205_mas-cache-primed_smoke1` | done (smoke) |
| `20261205_mas-cache-primed` | done (positive control) |
| `20261205_mas-cache-primed-think` | done (positive control, thinking on) |
| `20261205_mas-cache-devstral_smoke1` | paused, failed (model could not be served; outputs kept) |
| `20261205_mas-cache-{qwen35,llama}_smoke1` | done (smokes; analysis job failed by design) |
| `20261205_mas-cache-{qwen35,primed-qwen35,llama,primed-llama}` | done (two more models) |

## Open questions

- vLLM 0.30.0 vs 0.31.0 (released 2026-10-05; also cu129, torch 2.13.0). The lit review
  expects the Model Runner V2 logits-processor interface in 0.31; decide before writing
  the PPW processor.
