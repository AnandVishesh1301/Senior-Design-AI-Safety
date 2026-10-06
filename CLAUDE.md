# CLAUDE.md — senior-design-ai-safety (router)

Read `docs/STATUS.md` first and update it at the end of every session. Implement in the
existing code with the smallest correct change; every change ships with tests
(`uv run pytest tests/unit -q`). Do not commit or push unless asked (`/commit-push`).

**Team repo** (GitHub `AnandVishesh1301/Senior-Design-AI-Safety`, shared with teammates):
work on feature branches and open PRs into `main`; never push to `main` directly.

## Where things are

| Question | Read |
|---|---|
| What is this project, current state, next steps? | `docs/STATUS.md` |
| Code layout, layers, modules | `ARCHITECTURE.md` (layering per `~/projects/labkit/docs/RESEARCH_DESIGN_CONTRACTS.md` if available) |
| Where outputs go, run contract (env, exit codes, manifest) | `docs/DATA_LAYOUT.md` |
| Project facts (models + revisions, data, metrics, venue) | `.claude/rules/project.md` |
| A campaign's claims and change log | `docs/PREREG_<run_set_id>.md` |
| Plans / reviews | `.claude/plans/`, `.claude/reviews/` |
| Papers we build on | `papers/INDEX.md` -> `papers/md/*.md` |

## Commands

- Env: `uv sync`; run anything with `uv run ...`; add deps with `uv add`.
- Tests: `uv run pytest tests/unit -q -m "not gpu and not slow"`.
- Lint: `uv run ruff format && uv run ruff check`.
- Run-sets: `configs/runsets/<id>.yaml`; launched on the lab GPU nodes with `lab submit`
  (via the `/lab-run` skill on machines that have labkit). Throwaway checks are smoke
  run-sets (`smoke: true`, id `..._smoke<N>`; outputs per `docs/DATA_LAYOUT.md`).

When the repo changes in an important way, add a concise note to `ARCHITECTURE.md` or
`docs/STATUS.md`.
