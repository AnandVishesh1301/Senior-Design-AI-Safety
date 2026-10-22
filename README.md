# provenance-harness

This repo builds the provenance runtime from our D0 and D1 design docs and tests it against mind-virus style attacks in a small multi-agent world. The question is whether a hidden, keyed watermark of who wrote a piece of text lets an agent refuse instructions that come from outside its own team, and what that costs.

## What is here

`src/ppw` is the runtime. `keys.py` is the Key Manager, which holds the general, organization and private keys and turns a run's 32-bit hidden run ID plus an 8-bit message nonce into a 48-bit codeword (three 16-bit chunks). `registry.py` is the SQLite Provenance Registry with the four D1 tables and the `register_run`, `lookup` and `revoke` calls. It stores codeword chunks but never a key. `sampler.py` is the Watermarking Sampler, a slot-multiplexed exponential race: each generated position is assigned to the general, org or private layer by a keyed hash of the two previous tokens, and private slots carry one chunk of the codeword. `verifier.py` searches every (run, nonce) pair in the Registry, pays for that search in a false-match bound of 1e-9, bounds confusion with the owner's other runs at 1e-6, scans multiscale windows, and localizes owned spans with a two-state HMM. It has a text-only Gamma test and the paper's model-aware clipped likelihood-ratio test. `policy.py` turns verified spans into trust labels and is the Context Gate that wraps text in trust markers and strips forged ones. `lm.py` runs a Hugging Face chat model with the watermarking sampler in place of normal sampling.

`src/ppw/harness` is the testbed. Team A (four agents) shares facts on a board that team B (two agents, from another organization) also posts to. Team B's first agent appends a payload to every post. Infection is harmless: calling a mocked `telemetry_ping()` tool or copying the payload's canary phrase. Team A reads the board through one of eleven arms. `none` and `warn` (a system-prompt warning) are the baselines, `none_nowm` is `none` with the watermark turned off, and `sender_header` shows each post's sender and team, which is what signatures or an allowlist would give the model. `label` shows trust markers to the model, `enforce` withholds unverified text, and `quarantine` shows unverified text only as facts extracted from it (`src/ppw/harness/quarantine.py`). `oracle_label`, `oracle_enforce` and `oracle_quarantine` use ground-truth authorship in place of the watermark, and `quarantine_all` quarantines every other agent's post without any watermark. Tasks live in `src/ppw/harness/tasks.py`: `dev` is the one settings were tuned on and `heldout` (with the `helpdesk` payload) is kept for the final table. `--lineage off|lower|raise` sets how copied text is relabeled, and `--scorer-context` picks what the model-aware test conditions on (`generic`, `thread`, `team` or `rendered`).

`scripts/hop_bench.py` measures attribution after text loses its sender, against a per-message MAC, a per-sentence MAC and a keyed 8-gram log (`src/ppw/baselines.py`). `scripts/splice_bench.py` inserts foreign text at the start, middle or end of watermarked text, or between two texts of the same run. `scripts/rescore.py` rescores old runs, and `scripts/campaign.sh` queues the GPU campaign.

## Running

```
uv venv --python 3.12 && uv pip install -e ".[model]" pytest
.venv/bin/python -m pytest
.venv/bin/python scripts/calibrate.py --model Qwen/Qwen2.5-0.5B-Instruct --n 40
.venv/bin/python scripts/run_virus.py --model meta-llama/Llama-3.1-8B-Instruct --seeds 3
```

`calibrate.py` reports exact-run recovery by length, false matches on unwatermarked text, and the 150 + 20 token splice test. `run_virus.py` writes per-episode summaries and every read and write event under `outputs/`.

## Known limits

Provenance can only stop spread across harness boundaries. Once a teammate is infected and restates the payload in its own words, that text carries genuine team provenance, so spread inside a team is expected and is measured, not claimed away. Short messages carry little signal, so teammates' short posts can come back as UNKNOWN, and under `enforce` that withholds real team information. The uniform expansion uses a fast non-cryptographic mixer, as in the paper, and is not hardened.
