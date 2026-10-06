# Architecture — senior-design-ai-safety

## Layers

| Layer | Path | Rule |
|---|---|---|
| Domain | `src/senior_design_ai_safety/*.py` (not `*_io.py`) | pure logic + frozen dataclasses; no torch/HF/disk (to be enforced by `tests/unit/test_layering.py`) |
| IO | `src/senior_design_ai_safety/*_io.py` | models, Hub, disk, GPU; returns domain dataclasses |
| Workflow | `pipelines/<name>.py` | one `run(cfg)`; resumable; manifest written last |
| Access | `scripts/<name>.py` | `--cell` -> `load_config()` -> `pipelines.<name>.run(cfg)`; exit 2 on contract errors |

Config: `config.load_config()` will be the only YAML reader (`configs/base.yaml` + the cell's
`cell.yaml`). Models are pinned by Hub commit `revision`.

## Modules

None yet: the repo is a layout-only scaffold. Add each module here as it is written.
