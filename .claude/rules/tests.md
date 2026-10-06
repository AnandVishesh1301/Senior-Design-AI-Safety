---
paths:
  - "**/*.py"
---
<!-- vendored from labkit f5e563c claude/rules/tests.md; edit there -->

# Tests — pytest, written with every change (all projects)

**Every piece of code an agent writes ships with tests in the same change**, and the
tests pass (`uv run pytest`) before anything runs on GPUs. `lab submit` runs
`tests/unit` at the pinned SHA and refuses the launch if they fail. Tooling: pytest and
pytest-mock only (`uv add --dev`); no mypy, coverage gates or other frameworks.

## What each layer gets

| Layer | Test | Marker |
|---|---|---|
| Domain (pure logic, metrics, samplers, statistics, config resolution) | unit tests with hand-computed expected values + edge cases | none (default run) |
| Layering | `tests/unit/test_layering.py`: domain imports no torch/HF/disk/network | none |
| IO (`*_io.py`) | smoke on a tiny real model/file, `tmp_path` only | `@pytest.mark.gpu` / `slow` |
| Pipelines (`run(cfg)`) | one end-to-end smoke on the smallest model, few steps | `slow` (+`gpu`) |
| Scripts (thin CLI) | `--help` / arg-parse smoke | none |

Use the cheapest check that catches *plausible wrong results*: runtime `raise`/`assert`
at identity and IO boundaries (model id/revision/seed vs config, manifest present, schema
fields); unit tests for the math.

## What to test hardest (ML research)

- Metric and statistic math (hypothesis-test thresholds, p-values, log-prob ratios,
  detection rates): known inputs -> known outputs; empty / tie / degenerate cases.
- Log-prob and logits indexing: `(batch, seq, vocab)` shapes, position `t` predicts
  `t+1`, masking, log-sum-exp stability.
- Sampling / decoding logic: fixed seeds give fixed outputs; distributions sum to 1.
- Config and registry resolution: wrong model/seed/revision combinations must raise.
- Serialization round-trips (dataclass <-> JSONL/JSON).

## Not tested

Library internals (HF, TRL, PEFT, vLLM), training convergence or exact loss curves,
GPU kernel numerics, W&B integration.

## Rules

- Deterministic (fixed seeds), fast (ms per unit test), isolated (`tmp_path`, no
  network/Hub).
- Assert meaning (values, invariants), never only `is not None`.
- Shared fixtures in `conftest.py`; `@pytest.mark.parametrize` for variant tables.
- Naming: `test_<unit>_<condition>_<expected>`.
- Layout: `tests/{conftest.py, unit/, integration/}`; markers `gpu`, `slow` registered
  in `pyproject.toml`.

Default run: `uv run pytest tests/unit -q -m "not gpu and not slow"`.
GPU smokes: run through `lab` as a smoke run-set (`smoke: true`), or briefly on a GPU
`lab status` shows free or one you hold (`lab-fleet.md`), when IO or pipelines change.
