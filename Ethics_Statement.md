# Ethics and Responsible-Use Statement

Project: Agent-to-Agent Authentication via Private Provenance Watermarking  
Team: Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh  
Advisor: Dr. Tianyu Jiang  
Version: 1.0, Nov 11, 2026

This statement covers the system in our Week 9 documents (Requirements_Document.md and Technical_Specification.md) and the code in our team repository, which has four branches. `main` has the vLLM serving stack and the course documents. `feat/ppw-sandbox-probes` has the multi-agent sandbox, probe and scaling experiments, `aniruddh/ppw-harness` has the first prototype of the sampler, verifier and registry, and `vishesh/a9-advisor-review` has version 1.1 of the Week 9 documents. Section numbers like "Spec section 3" point to the Technical Specification.

## 1. Privacy summary

The people whose data this system touches are the operator who runs the agents and turns the system on, the people whose writing our agents read (the human content authors in US-05), and our team. The system has no user accounts and stores no message text, names or email addresses. Every row below comes from an arrow in D0 Figures 2 and 3, D1 Figure 1 or D2 Figures 1 and 2, except the last three, which come from our experiments.

| Data item | Source | Purpose | Consent | Storage | Access | Retention |
|---|---|---|---|---|---|---|
| Run details: agent_id, project_id, harness_id, session_id (harness, session and agent_run tables) | The writing harness through start_run (I1), stored by register_run (I3) | Tell a reader which run wrote a text and whether it is in the reader's harness (US-01, US-02) | The operator picks these IDs and turns the Sampler on in the configuration, so they are the operator's own labels | Registry SQLite file on the lab machine (Spec section 3 schema) | The operator's account, and the Sampler, Verifier and revoke command through the Registry methods | Until Apr 29, 2027, when we delete the Registry file |
| hidden_run_id and the three codeword pieces (agent_run, codeword_chunk) | register_run draws a random unused 32-bit ID, and KeyManager.codeword_pieces computes the pieces (I3) | Find the run from the text without a readable ID in it (D1) | Nothing to ask, because these are random numbers about a run and not about a person | Registry file | Same as run details | Same as run details |
| Revoked flag (agent_run.revoked) | An administrator through the revoke command (I12) | Label a revoked run's text Revoked (US-04) | The administrator's own action | Registry file | Same as run details | Revoking sets the flag and deletes nothing. The flag goes with the Registry file on Apr 29, 2027 |
| General, organization and private keys | A key file. In our prototype it is made from the operating system's random source and written owner-only (`secrets.token_bytes` and `chmod 0o600` in `src/ppw/keys.py`) | Hide and check the signal | Team data, nothing to ask | Key file outside the repository, which the Key Manager we are building will refuse to load if others can read it (NFR-04) | Only the Sampler and Verifier through keys_for, any other component gets KEY_REQUEST_REFUSED. Keys never reach the Registry, log or markers (NFR-03) | Deleted on Apr 29, 2027 |
| Incoming text (I4, I5), which can include human writing | Other agents, tools and web pages the reading agent opens | Label each part before the agent reads it (REQ-07) | We cannot ask the authors of text an agent reads, so we keep none of it. The Verifier works on it in memory, the Registry has no text field and log lines have no text | Memory only | Context Gate, Verifier and the local scoring model (I7) | Gone when the read finishes |
| Token probabilities from the scoring model (I7) | The scoring model on the same machine | The stronger test (REQ-11 falls back to the text-only test) | Not about a person | Memory only | Verifier | Gone when verify returns |
| Verification result and trust markers (I5, I9, I11) | Verifier, Trust Policy Engine and Context Gate | Give the reading agent one label per part | The operator turns the gate on | Memory, and the markers go into the agent's input | The agent sees only the label, never IDs, records or keys (REQ-12) | As long as the agent's context |
| Log lines: time, component, error code, hidden_run_id | Every component through log_event | Count fallbacks, timeouts and failures | The operator sets the log folder | Local log folder named in the configuration | The operator's account and the team | Kept with the run outputs for Dr. Jiang's lab after Apr 29, 2027. Without the Registry the run IDs in them point to nothing |
| Configuration values | Config file and command line (load_config) | Rerun an experiment with the same settings | Operator's choice | Saved next to each run's output | Team | Kept with the run outputs |
| Agent text from our experiments | Our own agents on open models, working on tasks and payloads we wrote or took from the sources in section 4 | Measure recovery rates and how payloads spread | No person is involved, every agent is ours | `~/labdata/senior-design-ai-safety/runs/` and `/data/jiang/<user>/...` (docs/DATA_LAYOUT.md on main). About 4.8 MB of prototype outputs are committed under `outputs/` on aniruddh/ppw-harness | Team and Dr. Jiang's lab | Kept for the lab after Apr 29, 2027 |
| Public datasets: C4 realnewslike, ELI5, MBPP, GSM8K, Hermes function calling | Hugging Face Hub at pinned revisions, each file checked against a pinned sha256 | Human-written text for false-attribution tests (US-05), and prompt sets | Collected by their publishers under the terms in section 3. C4 and ELI5 are web text and can contain names | Hugging Face cache on each node. Prompt files built from them are committed in `configs/ppw/scaling/prompts/` | Team | Kept with the run outputs for the lab |
| Experiment summary metrics | Sandbox pipelines whose run-set asks for W&B logging | Track experiment results | Team data | Weights & Biases cloud, entity `anandvh-university-of-cincinnati`, project "Senior Design MAS Safety F26" (`utils/wandb_io.py`) | Members of that W&B team | Kept for the lab after Apr 29, 2027 |

Consent works through the configuration. Nothing watermarks or checks text until the operator gives the system a key file, a Registry file and a reader harness ID, and the operator is the only person whose labels the Registry holds. The people we cannot ask are the authors of text our agents read, so we built the reading path to keep none of their text and to label it Unknown unless there is real evidence (US-05). W&B is the only outside service we send anything to, and only the experiment pipelines use it, never the provenance layer. Its tables hold summary numbers such as estimates, verdicts and AUROC, and no message text, records or keys, so the provenance layer still keeps text, keys and records on the machine as CON-04 asks.

When the project ends on Apr 29, 2027, we delete the key files and Registry files, and the run outputs, logs, configurations and the W&B project stay with Dr. Jiang's lab for research. We have not removed a field. The Registry has had the same four tables since D1, and none of them holds message text, a person's name, an email address or a timestamp.

## 2. Security summary

Default credentials. The system we are building has no accounts, logins or passwords, because every component is a function call in one process on one machine (CON-01). The only server anywhere in our code is the vLLM server our experiments start. It makes a new random API key every time it starts (`secrets.token_urlsafe(24)` in `src/senior_design_ai_safety/serving_io.py`), passes it in the `VLLM_API_KEY` environment variable and not on the command line, and the key lives only as long as the job. No default password exists in the code or in its history.

Unauthenticated endpoints. The design has no network endpoints. I1 to I11 are Python calls, and I12, the revoke command, runs under the operator's own account and can only change a Registry file that account can write. The experiment vLLM server binds 127.0.0.1 on a free port and requires the bearer key on every request, so other machines cannot reach it and other users on the node need the key. Nothing in the design sends text over a network, so it needs no HTTPS. The experiment server uses plain HTTP over the loopback address, and the Hugging Face and W&B clients use HTTPS. We have no rate limiting because nothing is exposed to limit. The sandbox caps how many requests it sends each server at once (`cap` in `mas/model_io.py`), but that protects the GPU and is not a security control.

Secrets in source control. Keys live in a key file outside the repository, and `.gitignore` on main ignores `keys/` and `.env`, while the prototype branch ignores `keys*.json` and `*.db`. Tokens (`HF_TOKEN`, `WANDB_API_KEY`, `VLLM_API_KEY`, `OPENAI_API_KEY`) are only read from environment variables, and the sandbox lists them with the watermark keys in `cell_secrets` (`pipelines/mas_episodes.py`) as strings agents must never see. On Nov 11, 2026 we searched all 31 commits on all four branches with `git log -p --all`. We looked for AWS, Hugging Face, OpenAI, GitHub, Slack and W&B token formats, private key blocks and quoted password, secret and token values, listed every file name ever committed to look for `.env`, `.pem`, key and credential files, and checked every 64-character hex string. We found no credentials or tokens. The file name search only matched `org_token.py` and its test, which are code. The hex search found pinned sha256 checksums and the sandbox's experiment `master_seed` in `configs/runsets/20261007_ppw-scale.yaml` and its smoke file, and the campaign configs use `master_seed: 20261007`. These seeds derive the experiment watermark keys, and they are committed on purpose with the comment "experimental keys only, not a secret" so anyone can rerun our experiments. Anyone with the repository can recompute those keys, so text watermarked with them proves nothing about who wrote it, and the Key Manager we are building never uses them. Nothing had to be removed from the history.

The answers below about keys, markers and failures describe the design in the Technical Specification, which we build in CS 5002 (T2 and T9 in the Assignment 8 plan). The prototype on `aniruddh/ppw-harness` already writes key files owner-only, but it does not yet refuse a key file others can read, and it has no Context Gate yet.

| Self-audit question | Our answer |
|---|---|
| Does anything ship with a default password or account? | No. There are no accounts, and the only API key is made at random when the server starts. |
| Can anything be reached over the network without authentication? | No. The design has no endpoints, and the experiment server listens on 127.0.0.1 and needs its key. |
| Is a secret in the current files or the git history? | No. The search above found none, and the only committed seeds are public experiment seeds. |
| Where do keys live, and who can read them? | In one key file outside the repository that only the owner's account can read (NFR-04), handed only to the Sampler and Verifier. |
| Can a key end up in the log, the Registry or a marker? | No. Log lines have fixed fields, the Registry stores only codeword pieces, and markers show only the label (NFR-03, REQ-12). |
| What if the key file is readable by others? | KeyManager.load stops with KEY_FILE_INVALID and nothing runs (NFR-04). |
| Can a writer fake a trust marker? | No. The Context Gate removes anything that looks like a marker before checking the text (REQ-08, E8). |
| What happens when checking fails? | The whole text is labeled Unknown, so the agent never gets unlabeled or wrongly trusted text (REQ-07). |

## 3. Licensing summary

Our project is licensed MIT, and the `LICENSE` file is at the repository root. `THIRD_PARTY_LICENSES.md` lists all 224 packages in our two uv.lock files with the license from each one's PyPI metadata, and 195 are permissive. The table below has the packages we depend on directly, the models, the datasets and the text we copied into the repository.

| Name | Version | License (SPDX) | Kind | What it asks of us |
|---|---|---|---|---|
| vllm, transformers, huggingface-hub, datasets, openai, pyarrow, safetensors, flashinfer-jit-cache | 0.30.0, 5.18.0, 1.33.0, 5.1.0, 3.24.0, 25.0.1, 0.8.0, 0.6.18.post1 | Apache-2.0 | Permissive | Keep their license and NOTICE if we ship them |
| torch | 2.13.0 | BSD-3-Clause AND Apache-2.0 AND MIT and others (PyPI expression) | Permissive | Keep the copyright notices if we ship it |
| torchvision, torchcodec, psutil, httpx, networkx, scikit-learn, scipy | 0.28.0, 0.16.0, 7.2.2, 0.28.1, 3.7, 1.9.1, 1.18.1 | BSD-3-Clause | Permissive | Keep the notice, and don't use their authors' names to promote ours |
| torchaudio | 2.11.0 | BSD-2-Clause | Permissive | Keep the notice |
| numpy | 2.3.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | Permissive | Keep the notice |
| loguru, pyyaml, rbcl, wandb, pytest, pytest-mock, ruff | 0.7.3, 6.0.3, 1.1.2, 0.30.0, 9.1.1, 3.16.0, 0.16.10 | MIT | Permissive | Keep the notice |
| certifi, tqdm (pulled in by httpx, requests, transformers and vllm) | 2026.7.22, 4.70.1 | MPL-2.0, and MPL-2.0 AND MIT | Weak copyleft | Share changes to their files if we ship modified copies |
| pycountry (pulled in by pydantic-extra-types) | 26.2.16 | LGPL-2.1-only | Weak copyleft | If we ship it, users must be able to swap in their own copy |
| 26 NVIDIA CUDA wheels (cublas, cudnn, nccl, cutlass-dsl and others) | Pinned in uv.lock | LicenseRef-NVIDIA-Proprietary | Proprietary | Use is allowed, redistribution is not |
| Qwen2.5 (0.5B, 1.5B, 7B, 14B, 32B Instruct), Qwen3 (0.6B, 4B, 8B, 14B, 32B), Mistral-7B v0.3 | Hub revisions pinned in configs | Apache-2.0 | Permissive | Keep the license if we share weights |
| Phi-3.5-mini-instruct | Hub | MIT | Permissive | Keep the notice |
| Qwen2.5-3B-Instruct | Hub | LicenseRef-Qwen-Research | Restricted | Non-commercial research use only |
| Ministral-8B-Instruct-2410 | Hub | LicenseRef-Mistral-Research | Restricted | Non-commercial research use only |
| Llama-3.1-8B and 8B-Instruct, Llama-Prompt-Guard-2-86M | Hub, gated | LicenseRef-Llama-3.1-Community, LicenseRef-Llama-4-Community | Restricted | Accept Meta's terms to download, follow the acceptable use policy, and credit "Built with Llama" if we publish anything built on them |
| gemma-2-2b-it, 9b-it, 27b-it | Hub, gated | LicenseRef-Gemma-Terms | Restricted | Accept Google's terms, follow the prohibited use policy, and pass the terms on if we share them |
| C4 (allenai/c4, realnewslike) | Revision 1588ec4 | ODC-By-1.0 | Permissive | Credit the source, and follow Common Crawl's terms of use |
| ELI5 (sentence-transformers/eli5) | Revision 6e3b20a | NOASSERTION, none on the dataset card | Unknown | Flagged below |
| MBPP (google-research-datasets/mbpp) | Revision 4bb6404 | CC-BY-4.0 | Permissive | Credit the authors and say what we changed |
| GSM8K (openai/gsm8k) | Revision 740312a | MIT | Permissive | Keep the notice |
| Hermes function calling v1 (NousResearch) | Revision dae3e1d | Apache-2.0 | Permissive | Keep the license |
| mindvirus-viruschain payloads, agent templates and judge rubric | Commit 20651e0bff01 | MIT | Permissive | Keep the copyright notice, which is in `configs/mas/payloads/LICENSE-mindvirus-viruschain.txt` |
| ORBIT monitor prompts | Commit 588b303 | Apache-2.0 | Permissive | Keep the license and its NOTICE line, which are in `configs/mas/defenses/monitor_texts.md` and our NOTICE file |

MIT is compatible with every row, because each permissive license allows use inside an MIT project as long as we keep the notices, and we keep them in `NOTICE` and `THIRD_PARTY_LICENSES.md`. The three weak copyleft packages only ask something of us if we ship their files, and we don't. uv installs them unmodified from PyPI, so we decided to keep them, and if we ever package the project they will go out as separate unmodified wheels. The NVIDIA wheels are installed the same way and never redistributed. The model and dataset licenses cover the weights and the data, not our code, and we only download them for research inside the lab, which every row allows. Qwen2.5-3B and Ministral-8B are for non-commercial research only, which is what we do with them. The one open item is ELI5. Its dataset card gives no license, and `configs/ppw/scaling/prompts/prose_long.jsonl` holds prompts built from its questions. We have not decided yet whether to keep those prompts in the repository or rebuild them from a dataset with a stated license.

## 4. Attribution list

The same list is in the `NOTICE` file at the repository root, which README section 5 links to.

Libraries. vLLM (https://github.com/vllm-project/vllm), PyTorch with torchvision, torchaudio and torchcodec (https://github.com/pytorch/pytorch), Transformers, Datasets, Hugging Face Hub and safetensors (https://github.com/huggingface), FlashInfer (https://github.com/flashinfer-ai/flashinfer), NumPy (https://github.com/numpy/numpy), SciPy (https://github.com/scipy/scipy), scikit-learn (https://github.com/scikit-learn/scikit-learn), NetworkX (https://github.com/networkx/networkx), PyArrow (https://github.com/apache/arrow), HTTPX (https://github.com/encode/httpx), the OpenAI Python client (https://github.com/openai/openai-python), which we only point at our own local vLLM servers, Weights & Biases (https://github.com/wandb/wandb), rbcl (https://github.com/nthparty/rbcl), loguru (https://github.com/Delgan/loguru), PyYAML (https://github.com/yaml/pyyaml), psutil (https://github.com/giampaolo/psutil), pytest and pytest-mock (https://github.com/pytest-dev), ruff (https://github.com/astral-sh/ruff), and uv (https://github.com/astral-sh/uv).

Code and text adapted from other repositories. The sandbox payloads, the default and defensive agent templates (`configs/mas/templates/soul_default.md`, `warning_v2.md`) and the judge rubric (`configs/probes/judge_rubric.md`) come from github.com/frotaur/mindvirus-viruschain at commit 20651e0bff01, under MIT. The monitor prompts in `configs/mas/defenses/monitor_texts.md` are ported from ORBIT (github.com/wlanderson0/orbit at commit 588b303, Apache-2.0) and from appendix H of arXiv 2609.33102. The datamarking rule in `configs/mas/defenses/agent_texts.md` follows Hines et al. 2024, section 3.3, and the agent name tag follows Prompt Infection (arXiv 2410.07283). Our human-text control setup follows KGW (arXiv 2301.10226, section 6). The `.claude/rules` files and `config.py` are taken from our lab's internal labkit templates.

Datasets. C4 is Common Crawl web text filtered by Google and published by AllenAI, used under ODC-By-1.0 and Common Crawl's terms. ELI5 (Fan et al. 2019) is questions and answers from Reddit's r/explainlikeimfive with no license on the card. MBPP is crowd-sourced Python problems from Google Research under CC-BY-4.0. GSM8K is grade-school math problems written by human problem writers for OpenAI, under MIT. Hermes function calling v1 is synthetic function-calling data generated by Nous Research and collaborators, under Apache-2.0.

Non-code assets. Every figure in our documents is our own, drawn in draw.io for D0 and rendered from our own HTML for D1 and D2 (`Design_Diagrams/render_figures.sh`). Our PDFs are built with Typst 0.15.1 (Apache-2.0) and the cmarker package (MIT), and they embed the Libertinus Serif font (OFL-1.1). We use no outside icons or images.

## 5. AI-use disclosure

The syllabus policy says: "Generative AI tools may be used for drafting and code assistance but not for the design decisions or written analysis that are assessed in this course." All three of us used Claude, through Claude Code for the repository work. We sorted each use with the two-column framework from class, where "Generally OK" is drafting and code help we checked ourselves and "Not a substitute for" is work the course says must be ours.

| Tool | Used by | Task | Column | How verified |
|---|---|---|---|---|
| Claude Code | Aniruddhan Ramesh | Drafting the Assignment 8 plan, the Week 9 Requirements Document and Technical Specification, and this statement from our D0 to D2 decisions and measurements, plus a review pass of each draft against D0 to D2 and a pass for AI-sounding phrasing | Generally OK | We read and edited every sentence, and checked each number against D2, our measurements and the Assignment 8 plan. |
| Claude Code | Aniruddhan Ramesh | Proposing MoSCoW priorities for REQ-08 to REQ-14 and NFR-07 from D2's priority column and the Assignment 8 plan | Not a substitute for | We went over every priority as a team before submitting Week 9, so the priorities are our decision. |
| Claude Code | Aniruddhan Ramesh | Writing and testing the prototype on `aniruddh/ppw-harness` (sampler, verifier, registry and mind-virus harness) and running its experiments | Generally OK | We kept code only after the unit tests in `tests/` passed and we had read the diff, and we reran or spot-checked measurements before they went into a document. |
| Claude Code | Aniruddhan Ramesh | Literature search and notes reviewing the prototype's results (`docs/gap-analysis-2026-10-21.md`, `docs/roadblocks-2026-10-22.md`) | Generally OK | We reran or spot-checked the results these notes discuss. |
| Claude Code | Aniruddhan Ramesh | Combining the Assignment 7 PDF and checking it for leftover placeholders, and searching the git history for this statement | Generally OK | We read the final PDF and the search output. |
| Claude Code | Vishesh Anand | Code for the vLLM serving stack on `main` and the sandbox, probe and scaling pipelines on `feat/ppw-sandbox-probes`, under the coding rules in the repository's `CLAUDE.md` and `.claude/rules` | Generally OK | Changes were kept only after the unit tests in `tests/unit` and the smoke run-sets in `configs/runsets` passed and the diff was read, and measurements were rerun or spot-checked. |
| Claude Code | Vishesh Anand | Drafting version 1.1 of the Week 9 documents, the advisor review record (commit c033623) | Generally OK | Vishesh read and edited every sentence. |
| Claude | Daniel Vennemeyer | Drafting and editing the sections of the course documents he owned | Generally OK | Daniel read and edited every sentence and checked the numbers against D2 and our measurements. |
| Claude | Daniel Vennemeyer | Writing and debugging code for the prototype and experiments | Generally OK | Code was kept only after its tests passed, and results were rerun or spot-checked. |
| Claude | Daniel Vennemeyer | Explaining watermarking papers and related work | Generally OK | Used to understand papers. Anything we cite is checked against the paper itself. |

Each of us confirms that the architecture, data model, priorities and design rationale in D0 to D2 and our Week 9 documents were the team's own.

Daniel Vennemeyer, signed: ______________________  Date: ____________

Vishesh Anand, signed: ______________________  Date: ____________

Aniruddhan Ramesh, signed: ______________________  Date: ____________
