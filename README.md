# senior-design-ai-safety

Research code (CincyNLP lab). Python 3.12 + uv.

```bash
uv sync                                   # create the environment
uv run pytest tests/unit -q               # unit tests
```

Layout: pure domain modules and `*_io.py` in `src/senior_design_ai_safety/`, one `run(cfg)` per file in
`pipelines/`, thin CLIs in `scripts/`, configs in `configs/`, tests in `tests/`.
Outputs never go in the repo — see `docs/DATA_LAYOUT.md`.
