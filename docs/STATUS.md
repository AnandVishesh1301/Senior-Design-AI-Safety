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

## Next steps

1. Fill `.claude/rules/project.md` (models + revisions, data, metrics, venue).
2. Plan the first domain modules + tests following `ARCHITECTURE.md`.

## Live run-sets

| run_set_id | purpose | state |
|---|---|---|

## Open questions
