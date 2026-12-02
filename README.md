# senior-design-ai-safety

Research code (CincyNLP lab). Python 3.12 + uv.

## 1. Setup

```bash
uv sync                                   # create the environment
uv run pytest tests/unit -q               # unit tests
```

## 2. Layout

Layout: pure domain modules and `*_io.py` in `src/senior_design_ai_safety/`, one `run(cfg)` per file in
`pipelines/`, thin CLIs in `scripts/`, configs in `configs/`, tests in `tests/`.
Outputs never go in the repo — see `docs/DATA_LAYOUT.md`.

## 3. Course documents

- [User_Stories.md](User_Stories.md), Assignment 4 user stories, use case and acceptance criteria
- [Design_Diagrams/](Design_Diagrams/), D0, D1 and D2 design documents and figures
- [Tasklist.md](Tasklist.md) and [Planning/Assignment8_Plan.md](Planning/Assignment8_Plan.md), Assignment 8 task list, milestones, timeline and effort matrix
- [Requirements_Document.md](Requirements_Document.md), Assignment 9 requirements document
- [Technical_Specification.md](Technical_Specification.md), Assignment 9 technical specification
- [Presentation/](Presentation/), Assignment 12 presentation draft (PPTX and PDF) and advisor feedback
- [Presentation/Team_AI_Safety_Presentation_Final.pptx](Presentation/Team_AI_Safety_Presentation_Final.pptx) and [Presentation/Run_Sheet.md](Presentation/Run_Sheet.md), Assignment 13 final deck and run sheet
- [Test_Plan.md](Test_Plan.md), Assignment 10 test and validation plan
- [Ethics_Statement.md](Ethics_Statement.md), Assignment 11 ethics and responsible-use statement

## 5. Ethics, licensing and attribution

- [Ethics_Statement.md](Ethics_Statement.md), our privacy, security, licensing, attribution and AI-use statement
- [LICENSE](LICENSE), MIT
- [NOTICE](NOTICE), attribution for adapted code and text, datasets, models and libraries
- [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md), every package in our uv.lock files with its license
