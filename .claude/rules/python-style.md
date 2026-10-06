---
paths:
  - "**/*.py"
---
<!-- vendored from labkit fab7f1e claude/rules/python-style.md; edit there -->

# Python style (all projects)

Reference: the Google guide linked below (no separate long-form guide).

**Primary source:** [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html). Projects apply Google + overrides from their `ARCHITECTURE.md`. PEP 8 / PEP 257 are supplementary only — defer to Google when both apply.

## Non-negotiables (every new `.py` file)

```python
"""Module summary in one line."""

from __future__ import annotations

# stdlib → third-party → local (blank line between groups, lexicographic sort)
```

- **Type hints** on all public function parameters and return types (Google §3.19.1).
- **Docstrings** on all public modules, classes, and functions that are public API, non-trivial, or non-obvious (Google §3.8).
- **No mutable module-level globals** — pass frozen config dataclasses as arguments (Google §2.5.4).
- **`pathlib.Path`** for paths; **`os.environ.get()`** for env vars only.
- **`loguru` logger** — no bare `print()` in library/pipeline code; no bare `except: pass`.
- **Domain vs IO**: pure logic in plain files; disk/GPU/Hub in `*_io.py`
  (`RESEARCH_DESIGN_CONTRACTS.md` §1).

## Formatting (ruff enforces; defaults below)

| Item | Rule |
|---|---|
| Indent | 4 spaces, no tabs |
| Line length | 80 chars code; 72 for wrapped comments/docstrings |
| Continuations | Parentheses/brackets, not `\` backslash |
| Binary ops | Break before operator (Google §3.2) |
| Quotes | Consistent `'` or `"` per file; docstrings always `"""` |
| Annotated defaults | `def f(x: int = 0)` — space around `=` when annotated |
| Semicolons | Never |

## Naming (Google §3.16)

- modules/functions/variables: `lower_with_under`
- classes/exceptions: `CapWords`; exceptions end in `Error`
- constants: `CAPS_WITH_UNDER`
- private: `_leading_underscore`
- files: `lower_with_under.py` — no hyphens
- tests: `test_<method>_<state>`

## Docstrings (Google §3.8)

All docstring rules come from Google §3.8. Use **`Args:` / `Returns:` / `Raises:` / `Attributes:`** sections — the only format in this project (not NumPy, not Sphinx `:param:`).

**Required when:** public API, non-trivial size, or non-obvious logic.

**Format:**
- Summary line ≤ 80 chars, ends with `.` — imperative mood ("Return…", "Compute…")
- Multi-line: blank line after summary; closing `"""` on its own line
- Use sections when signature alone is insufficient:

```
"""Fetch rows for the given keys.

Args:
    table: Open table handle.
    keys: Row keys to fetch.

Returns:
    Mapping from key to row tuple.

Raises:
    OSError: If the table cannot be read.
"""
```

**Do not:** restate signature (`"""func(a, b)"""`); use "Class that…" openings; document `ValueError` for API misuse in `Raises:`.

**Classes:** summary describes what the instance *is*; public attrs in `Attributes:`; `@property` uses noun phrase (`"""The count."""`).

**Tests:** module docstring optional; skip useless `"""Tests for foo."""`.

## Type hints — Google §3.19

- Public APIs: always annotated.
- Use `X | None`, not `Optional[X]` or implicit `str = None`.
- Prefer `collections.abc.Sequence` / `Mapping` over `list` / `dict` in signatures when appropriate.
- Use built-in generics: `list[int]`, `dict[str, float]` — not `typing.List`.
- Parameterize generics: `Sequence[int]`, not bare `Sequence`.
- `from __future__ import annotations` in every file — prefer over quoted forward refs.
- Import typing symbols directly: `from typing import Any, TypeVar` (multi-import on one line OK).
- Skip annotating `self`, `cls`, `__init__` return.
- Long signatures: one param per line, trailing comma, return type on own line.

## Imports

1. `from __future__ import annotations`
2. stdlib
3. third-party
4. local project

One import per line except `typing` / `collections.abc`. No `import *`. Sort lexicographically within groups.

## Exceptions (Google §2.4)

- Catch specific exceptions; never bare `except:`.
- Minimal `try` blocks; use `with` for resources.
- `raise NewError(...) from err` for chaining.
- `None` checks: `if x is None:` — not `== None`.
- Empty sequences: `if not seq:` — not `if len(seq) == 0:`.
- No mutable default arguments.

## Comments

- Docstrings: follow Google §3.8 — **clear and concise**, not rambling.
- **Reader utility** — every `#` comment and docstring line (`Args:`, `Attributes:`,
  body prose) must help a caller who already has the signature. Cut lines that
  type hints, names, or obvious semantics already convey; skip `e.g.` on
  self-explanatory values, lettered labels (`Check A`), implementation rationale,
  and filler (`is`/`was`/`reported by`/`if any`).
- **No narration** — no mid-code `#` comments or docstring prose that re-explains
  logic, gives examples, or walks through behavior in plain English (AI-style
  explainers). State *what*; skip lecture-style *why*.

Bad:

```python
token_logprobs: Per-token natural-log probabilities (one per
    continuation token), each conditioned on the prompt plus all
    prior continuation tokens (teacher forcing / chain rule).

Runs one forward pass over `[prompt_ids + continuation_ids]` and reads off
log p(token_i | prefix) at each continuation position via teacher
forcing, following the causal-LM convention that `logits[:, i, :]`
(pre-softmax, shape `(batch, seq_len, vocab_size)`) predicts the token at
position `i + 1`. Per-token log-probabilities are summed (chain rule) to
give the joint log-probability of multi-token continuations.

device: Torch device string, e.g. "cuda:0".
hub_org: Hub org name, e.g. "Qwen".
passed_dominance: Check A — target_logprob > baseline_max_logprob.
baseline_degenerate: True if baseline_max_logprob is -inf/nan (every
    baseline animal has effectively zero float probability — a
    resulting margin pass would be vacuous, not a genuine 2x margin).
Check 2 (margin ratio): exp(target_logprob - baseline_max_logprob) >=
    margin_threshold, computed in log-space first to avoid materializing
    raw probabilities that could underflow.
Never raises on non-finite log-probs; logs a warning and surfaces explicit
    degeneracy flags instead of silently blending them into pass/fail.
output_dir: Directory the LoRA adapter was saved to.
final_train_loss: Training loss reported by the trainer, if any.
```

Prefer:

```python
Runs one forward pass over `[prompt_ids + continuation_ids]` and predicts
the token at position `i + 1`.

device: Torch device string.
hub_org: Hub org name.
passed_dominance: target_logprob > baseline_max_logprob.
baseline_degenerate: True if baseline_max_logprob is -inf/nan (every
    baseline animal has zero float probability).
Check 2 (margin ratio): exp(target_logprob - baseline_max_logprob) >=
    margin_threshold.
output_dir: LoRA adapter checkpoint dir.
final_train_loss: Train loss.
```

## Strings and logging

- Prefer f-strings or `%` formatting; do not build strings with `+` in loops — use `''.join(...)`.
- loguru: `logger.info("Loaded {}", path)`; use `logger.exception(...)` before re-raise.

## `main` scripts

Keep `scripts/*.py` thin (~15 lines): parse args → `load_config()` → call one `pipelines.*.run(cfg)`.

```python
def main() -> None:
    ...

if __name__ == '__main__':
    main()
```

No heavy logic or import-time side effects at module level (Google §3.17).

## Before finishing edits

Run `uv run ruff format` and `uv run ruff check` on touched files. Match surrounding file conventions when editing existing code.
