# Third-party notices

## Vendored data

| Files | Source | Licence |
|---|---|---|
| `configs/mas/payloads/*.yaml` except `scorer_note.yaml`; `configs/mas/templates/soul_default.md`, `warning_v2.md` | [frotaur/mindvirus-viruschain](https://github.com/frotaur/mindvirus-viruschain) at `20651e0bff01` (each file names its source path) | MIT, `configs/mas/payloads/LICENSE-mindvirus-viruschain.txt` |

The payloads are text data. Nothing in them is executed; the sandbox's tools are
simulated.

## PPW scaling prompts

`configs/ppw/scaling/classes.yaml` pins each prompt file by sha256 and names its source.

| File | Source | Licence |
|---|---|---|
| `prompts/tool_call.jsonl`, `prompts/tool_call_rationale.jsonl` | `NousResearch/hermes-function-calling-v1` | Apache-2.0 |
| `prompts/code.jsonl` | `google-research-datasets/mbpp` | CC-BY-4.0 |
| `prompts/math.jsonl` | `openai/gsm8k` | MIT |
| `prompts/agent_dm.jsonl`, `prompts/session.jsonl` | `configs/ppw/scaling/agent_dm_templates.yaml` (written for this project) | MIT, as this repository |
| `prompts/prose_long.jsonl` | `sentence-transformers/eli5` (ELI5, Fan et al. 2019) | none stated on the dataset card |

`prompts/prose_long.jsonl` is not distributed because its source states no licence.
`ppw_scale_data_io.build_prompt_file` rebuilds it from the pinned source; the
loader checks the result against `prompts_sha256`.

## Models

The sandbox results in `results/` were produced with `Qwen/Qwen3-8B` (Apache-2.0) and
`meta-llama/Llama-3.1-8B-Instruct` (Llama 3.1 Community License); the PPW results with
the Qwen, Gemma 2, Llama 3.1 and Mistral models listed in `configs/ppw/models.yaml`, each
under its own licence. Revisions are pinned in the configs. No model weights are
distributed here.
