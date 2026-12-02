# Ethics and Responsible-Use Statement

Project: Agent-to-Agent Authentication via Private Provenance Watermarking  
Team: Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh  
Advisor: Dr. Tianyu Jiang  
Version: 1.0, Nov 11, 2026

This statement covers the system in our Week 9 documents (Requirements_Document.md and Technical_Specification.md) and the code in our team repository. Section numbers like "Spec section 3" point to the Technical Specification.

## 1. Privacy summary

The system has no user accounts and stores no message text, names or email addresses. The people it touches are the AI agent user who deploys the agents, whom we call the operator here, the organization administrator who revokes runs, the human content authors whose writing our agents read (US-05), and our team, as in Requirements section 3. Each row below is a data item that crosses an arrow in D0, D1 or D2.

| Data item | Source | Purpose | Consent | Storage | Access | Retention |
|---|---|---|---|---|---|---|
| Run details: agent_id, project_id, harness_id, session_id | The writing harness through start_run (I1) and register_run (I3) | Tell a reader which run wrote a text and whether it is in the reader's harness (US-01, US-02) | The operator picks these IDs and turns the Sampler on in the configuration | Registry SQLite file on the lab machine (Spec section 3) | The operator's account, and the Sampler, Verifier (I8) and revoke command | Deleted on Apr 29, 2027 |
| hidden_run_id and codeword pieces | Random 32-bit ID from register_run, pieces from KeyManager.codeword_pieces (I3) | Find the run from the text without a readable ID in it | Random numbers about a run, not a person | Registry file | Same as run details | Deleted on Apr 29, 2027 |
| Revoked flag | An administrator through the revoke command (I12) | Label a revoked run's text Revoked (US-04) | The administrator's own action | Registry file | Same as run details | Deleted with the Registry |
| Watermark keys (I2, I6) | A key file made from the operating system's random source | Hide and check the signal | Team data | Key file outside the repository, readable only by the owner (NFR-04) | Only the Sampler and Verifier through keys_for (NFR-03) | Deleted on Apr 29, 2027 |
| Incoming text, which can include human writing (I4, I5) | Other agents, tools and web pages | Label each part before the agent reads it (REQ-07) | We cannot ask these authors, so we keep none of their text | Memory only, the Registry and log have no text field | Context Gate, Verifier and the local scoring model (I7) | Gone when the read finishes |
| Token probabilities from the scoring model (I7) | The scoring model on the same machine | The stronger check (REQ-11 falls back to the text-only test) | Not about a person | Memory only | Verifier | Gone when verify returns |
| Verification result and trust markers (I5, I9, I11) | Verifier, Trust Policy Engine and Context Gate | Give the reading agent one label per part | The operator turns the gate on | Memory, and the markers go into the agent's input | The agent sees only the label, never IDs or keys (REQ-12) | As long as the agent's context |
| Log lines: time, component, error code, hidden_run_id | Every component through log_event | Count fallbacks, timeouts and failures | The operator sets the log folder | Local log folder | The operator's account and the team | Kept with run outputs for Dr. Jiang's lab |
| Configuration values | Config file and command line (load_config) | Rerun an experiment with the same settings | Operator's choice | Saved next to each run's output | Team | Kept with run outputs for the lab |

Consent works through the configuration file. The key file, Registry file, log folder and reader harness ID have no defaults (Spec section 3), so nothing watermarks or checks text until the operator sets them, and Spec section 3 tells the operator what the Registry and log keep. The people we cannot ask are the authors of text our agents read, so the reading path keeps none of their text. Unknown is the same label for human writing and for text with no watermark, so the system never calls a person's writing AI-generated, and REQ-05 requires every human-written text in our Week 10 test set to be labeled Unknown (US-05). When the project ends on Apr 29, 2027 (CON-05) we delete the key files and Registry files from the lab machine. Keys and run records exist only in those two files, so deleting them removes every link from a text to a run, and the run IDs left in the logs point to nothing. The logs, configurations and run outputs stay with Dr. Jiang's lab for research. We have not removed a field, because none of the Registry's four tables holds message text, a name, an email address or a timestamp.

## 2. Security summary

Default credentials. The system has no accounts or passwords, because every component is a function call in one process on one machine (CON-01, NFR-08). The only server in our code is the vLLM server our current experiment scripts start, which is not part of the design, and it makes a new random API key each time it starts (`secrets.token_urlsafe(24)` in `serving_io.py`), so the key only lives as long as the job.

Unauthenticated endpoints. The design has no network endpoints. I1 to I11 are Python calls, and the revoke command (I12) runs under the administrator's own account and can only change a Registry file that account can write. The experiment vLLM server binds 127.0.0.1 and needs its key on every request, so other machines cannot reach it. Nothing in the design sends text over a network, so it needs no HTTPS, and nothing is exposed that would need rate limiting.

Secrets in source control. Keys live in a key file outside the repository, `.gitignore` ignores key files, `.env` and the Registry database, and API tokens are only read from environment variables. On Nov 11, 2026 we searched every commit on all branches with `git log -p --all` for token formats, private key blocks, password values and key or `.env` files, and found no credentials. The only key-like value it found is the experiment seed in `configs/runsets/`, which we committed on purpose so others can rerun our experiments. Text watermarked with that seed proves nothing about who wrote it, and the Key Manager never uses it. Nothing had to be removed.

The answers below describe the design in the Technical Specification, which we build in CS 5002. The current prototype already writes key files owner-only but does not have the Context Gate yet.

| Self-audit question | Our answer |
|---|---|
| Does anything ship with a default password? | No. There are no accounts, and the only API key is random per server start. |
| Can anything be reached over the network without authentication? | No. The design has no endpoints, and the experiment server listens on 127.0.0.1 and needs its key. |
| Is a secret in the files or the git history? | No. The search above found none. |
| Can a key end up in the log, the Registry or a marker? | No. Log lines have fixed fields, the Registry stores only codeword pieces, and markers show only the label (NFR-03, REQ-12). |
| What if the key file is readable by others? | KeyManager.load stops with KEY_FILE_INVALID and nothing runs (NFR-04). |
| What happens when checking fails? | The whole text is labeled Unknown, so the agent never gets wrongly trusted text (REQ-07). |

## 3. Licensing summary

Our project is licensed MIT (`LICENSE` at the repository root). `THIRD_PARTY_LICENSES.md` lists all 224 packages in our lock files with their licenses, and the table below has everything in our technology stack (Spec section 4) plus the models, datasets, copied text and document assets.

| Name | Version | License (SPDX) | Kind | Obligation |
|---|---|---|---|---|
| Python, uv | 3.12, 0.12.5 | PSF-2.0, Apache-2.0 OR MIT | Permissive | Keep the notice. sqlite3, hashlib and argparse come with Python |
| vllm, transformers, huggingface-hub, datasets, openai, pyarrow, safetensors, flashinfer-jit-cache | 0.30.0, 5.18.0, 1.33.0, 5.1.0, 3.24.0, 25.0.1, 0.8.0, 0.6.18.post1 | Apache-2.0 | Permissive | Keep license and NOTICE if shipped |
| torch, torchvision, torchaudio, torchcodec, numpy, scipy, scikit-learn, networkx, httpx, psutil | 2.13.0, 0.28.0, 2.11.0, 0.16.0, 2.3.5, 1.18.1, 1.9.1, 3.7, 0.28.1, 7.2.2 | BSD-3-Clause (torchaudio BSD-2-Clause, torch and numpy also include MIT and others) | Permissive | Keep the notice |
| loguru, pyyaml, rbcl, wandb, pytest, pytest-mock, ruff | 0.7.3, 6.0.3, 1.1.2, 0.30.0, 9.1.1, 3.16.0, 0.16.10 | MIT | Permissive | Keep the notice |
| certifi, tqdm (indirect) | 2026.7.22, 4.70.1 | MPL-2.0 | Weak copyleft | Share changes to their files if we ship modified copies |
| pycountry (indirect) | 26.2.16 | LGPL-2.1-only | Weak copyleft | Users must be able to swap it if we ship it |
| NVIDIA CUDA wheels (26) | Pinned in uv.lock | LicenseRef-NVIDIA-Proprietary | Proprietary | Use allowed, no redistribution |
| Qwen2.5 and Qwen3 Instruct models, Mistral-7B v0.3, Phi-3.5-mini | Pinned Hub revisions | Apache-2.0, MIT for Phi | Permissive | Keep the license if we share weights |
| Qwen2.5-3B-Instruct, Ministral-8B-Instruct | Pinned Hub revisions | LicenseRef-Qwen-Research, LicenseRef-Mistral-Research | Restricted | Non-commercial research only |
| Llama-3.1-8B, Llama-Prompt-Guard-2-86M, gemma-2 | Pinned Hub revisions, gated | LicenseRef-Llama-3.1-Community, LicenseRef-Llama-4-Community, LicenseRef-Gemma-Terms | Restricted | Accept the provider's terms and use policy |
| C4 realnewslike | 1588ec4 | ODC-By-1.0 | Permissive | Credit the source |
| ELI5 (sentence-transformers) | 6e3b20a | NOASSERTION | Unknown | Research use inside the lab only |
| MBPP, GSM8K, Hermes function calling v1 | 4bb6404, 740312a, dae3e1d | CC-BY-4.0, MIT, Apache-2.0 | Permissive | Credit the authors |
| mindvirus-viruschain payloads and templates | 20651e0 | MIT | Permissive | Keep the copyright notice |
| ORBIT monitor prompts | 588b303 | Apache-2.0 | Permissive | Keep the license and NOTICE line |
| labkit templates (`config.py`, `.claude/rules`) | fab7f1e, f5e563c | NOASSERTION, internal to our lab | Unknown | Kept inside our private team repository |
| Typst, cmarker, Libertinus Serif font | 0.15.1, 0.1.6, bundled with Typst | Apache-2.0, MIT, OFL-1.1 | Permissive | Keep the font license if we share the font itself |

MIT is compatible with every row, because the permissive licenses only ask us to keep notices, and we keep them in `NOTICE` and `THIRD_PARTY_LICENSES.md`. The three weak copyleft packages are installed unmodified from PyPI and we never ship their files, so we decided to keep them. The model and dataset licenses cover the weights and data and not our code, and we only use them for research inside the lab, which every row allows. ELI5 has no license on its card, so we only use it for research inside the lab and do not publish anything built from it.

## 4. Attribution list

The same list is in the `NOTICE` file at the repository root, linked from README section 5.

Libraries. vLLM (github.com/vllm-project/vllm), PyTorch with torchvision, torchaudio and torchcodec (github.com/pytorch), Transformers, Datasets, Hugging Face Hub and safetensors (github.com/huggingface), FlashInfer (github.com/flashinfer-ai/flashinfer), NumPy (github.com/numpy/numpy), SciPy (github.com/scipy/scipy), scikit-learn (github.com/scikit-learn/scikit-learn), NetworkX (github.com/networkx/networkx), PyArrow (github.com/apache/arrow), HTTPX (github.com/encode/httpx), the OpenAI Python client (github.com/openai/openai-python), which we only point at our own local vLLM servers, Weights & Biases (github.com/wandb/wandb), rbcl (github.com/nthparty/rbcl), loguru (github.com/Delgan/loguru), PyYAML (github.com/yaml/pyyaml), psutil (github.com/giampaolo/psutil), pytest and pytest-mock (github.com/pytest-dev), ruff and uv (github.com/astral-sh).

Adapted code and text. The sandbox payloads, agent templates and judge rubric come from github.com/frotaur/mindvirus-viruschain (MIT). The monitor prompts are ported from ORBIT (github.com/wlanderson0/orbit, Apache-2.0, arXiv 2609.33102 appendix H). The datamarking defense follows Hines et al. 2024, the agent name tag follows Prompt Infection (arXiv 2410.07283), and our human-text control follows KGW (arXiv 2301.10226). `config.py` and the `.claude/rules` files come from our lab's labkit templates.

Datasets. C4 is Common Crawl web text filtered by Google and published by AllenAI. ELI5 is questions and answers from Reddit's r/explainlikeimfive. MBPP is crowd-sourced Python problems from Google Research. GSM8K is grade-school math problems written for OpenAI. Hermes function calling v1 is synthetic data from Nous Research. C4 also follows Common Crawl's terms of use, ELI5 has no license so we keep it inside the lab, and the others only ask for credit, as in section 3.

Non-code assets. Every figure in our documents is our own, drawn in draw.io or rendered from our own HTML. Our PDFs are built with Typst (Apache-2.0) and use the Libertinus Serif font by the Libertinus Project authors (OFL-1.1). We use no outside icons or images.

## 5. AI-use disclosure

The syllabus policy says: "Generative AI tools may be used for drafting and code assistance but not for the design decisions or written analysis that are assessed in this course." All three of us used Claude. We came up with the project idea and made every design decision ourselves, and Claude implemented code and helped draft documents from those decisions. So every use below is in the "Generally OK" column, and none is in "Not a substitute for".

| Tool | Used by | Task | Column | How verified |
|---|---|---|---|---|
| Claude Code | Aniruddhan Ramesh | Drafting and editing the Assignment 8 plan, the Week 9 documents and this statement from our D0 to D2 decisions | Generally OK | Read and edited every sentence, and checked each number against D2 and our measurements |
| Claude Code | Aniruddhan Ramesh | Implementing the prototype on `aniruddh/ppw-harness` and running its experiments | Generally OK | Kept code only after the unit tests passed and the diff was read, and reran or spot-checked results |
| Claude Code | Aniruddhan Ramesh | Finding and summarizing related papers | Generally OK | Checked anything we cite against the paper |
| Claude Code | Vishesh Anand | Implementing the vLLM serving stack and the sandbox, probe and scaling pipelines | Generally OK | Kept changes only after the unit tests and smoke runs passed and the diff was read |
| Claude Code | Vishesh Anand | Drafting version 1.1 of the Week 9 documents after the advisor review | Generally OK | Read and edited every sentence |
| Claude | Daniel Vennemeyer | Drafting and editing his sections of the course documents | Generally OK | Read and edited every sentence, and checked numbers against D2 |
| Claude | Daniel Vennemeyer | Writing and debugging experiment code | Generally OK | Kept code only after its tests passed |
| Claude | Daniel Vennemeyer | Explaining watermarking papers | Generally OK | Checked anything we cite against the paper |

Each of us confirms that the architecture, data model, priorities and design rationale in D0 to D2 and our Week 9 documents were the team's own.

Daniel Vennemeyer, signed: ______________________  Date: ____________

Vishesh Anand, signed: ______________________  Date: ____________

Aniruddhan Ramesh, signed: ______________________  Date: ____________
