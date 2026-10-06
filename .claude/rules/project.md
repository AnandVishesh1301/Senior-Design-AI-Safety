# Project facts — senior-design-ai-safety (fill in; single source of truth)

| What | Value / source |
|---|---|
| Research question | Detect and stop harmful instructions spreading between AI agents ("mind viruses"); current direction: agent-to-agent authentication via private provenance watermarking (PPW) |
| Models (Hub id @ revision) | not chosen yet |
| Inference stack | vLLM 0.30.0 + torch 2.13.0, all `+cu129`, one build for every node; in-job servers sized from `gpu_mem_gb` (`ARCHITECTURE.md` § Serving) |
| Datasets (id @ revision / path + sha256) | |
| Metrics (definition + source) | |
| W&B project | |
| Venue / manuscript location | ICML 2027 target (workshop / blog fallback); manuscript location TBD |
| Teammates' repo conventions | |

Paths, HPs, prompts and templates live in `configs/` and are read only by
`config.load_config()`; never inline them in scripts or pipelines.
