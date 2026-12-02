# STATUS — senior-design-ai-safety

_Last updated: 2026-10-06 (scaffold pushed to `main`; team flow via feature-branch PRs)._

## Goal

Detect and stop "mind viruses": harmful instructions or behaviors that spread between AI
agents (one agent ingests a prompt injection; agents that trust its output pass it on).
Current primary direction: agent-to-agent authentication through private provenance
watermarking (PPW); chain-of-thought and activation-probe monitors are planned follow-ups.
Deliverables: the senior design project and a conference submission (ICML 2027 target;
workshop or blog post as fallback).

## Current state

- Layout-only scaffold (docs, agent config, `pyproject.toml`, `uv.lock`); no code, configs
  or tests yet. `uv sync` works (torch 2.14.1+cu126, transformers 5.18.0, Python 3.12.13).
- Scaffold is the first commit on `origin/main` (2026-10-06). From here on: feature
  branches + PRs into `main` (`/commit-push` team mode).
- `lab submit` needs `tests/unit/` with passing tests at the pinned SHA, so the first
  pipeline ships with its unit tests.

- 2026-12-02, Assignment 14: `docs/assignment14` merges the course-document branches
  (A10 test plan, A11 ethics statement, A9 v1.1 advisor review) onto A13, and the root
  `README.md` is now the CS5001 final design report (ten official sections, traceability
  matrix in Section 3). Requirements Document and Technical Specification are at v1.2.
  Notebooks live in `notebooks/<lastname>_notebook.md`, bios in `Bios/`, essays in
  `Essays/`. Research code lives on `feat/ppw-sandbox-probes` and `aniruddh/ppw-harness`.
  PDFs are built with typst + cmarker (build scripts kept out of the repo), and the uv env only resolves
  on the Linux GPU nodes (flashinfer has no macOS wheel).

## Next steps

1. Fill `.claude/rules/project.md` (models + revisions, data, metrics, venue).
2. Plan the first domain modules + tests following `ARCHITECTURE.md`.

## Live run-sets

| run_set_id | purpose | state |
|---|---|---|

## Open questions
