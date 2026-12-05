# Architecture

One package, `src/agent_contagion/`, holds two pieces of research code: a multi-agent
sandbox (`mas/`) that measures how an injected instruction spreads between LLM agents
and how defenses change that spread, and an implementation of private provenance
watermarking (PPW, `ppw/` and `ppw_*.py`), tested as a way for agents to authenticate
each other's messages. PPW's pre-registered verdicts were negative
([docs/RESULTS.md](docs/RESULTS.md)). Outputs and the run contract are in
[docs/DATA_LAYOUT.md](docs/DATA_LAYOUT.md), the vLLM servers in
[docs/SERVING.md](docs/SERVING.md).

## Layers

| Layer | Where | Rule |
|---|---|---|
| Domain | every module under `src/agent_contagion/` not named `*_io.py` | Pure logic. No model libraries (torch, transformers, vllm, wandb, ...), no disk, process or network modules (os, pathlib, subprocess, socket, httpx, ...), no yaml, no `*_io` import. |
| IO | `src/agent_contagion/**/*_io.py` | Models, Hub, GPU, HTTP, disk; returns domain dataclasses. |
| Workflow | `pipelines/<name>.py` | One `run(cfg)` for one cell: orders the steps, skips a cell already done under the same identity, writes the cell manifest last. |
| Access | `scripts/<name>.py` | `--cell <cell.yaml>` -> `config.load_config()` -> `pipelines.<name>.run(cfg)` via `run_cell` (`scripts/__init__.py`): exit `2` on contract errors, `75` on GPU contention (GPU stages). `scripts/mas_campaign.py` is the one other CLI. |

`tests/unit/test_layering.py` enforces the domain rule with four named exceptions:
`config.py` (the domain's only YAML reader), `ppw_torch.py` (tensor math), `ppw_vllm.py`
(vLLM plugin entry point named in run configs), `utils/logging_setup.py` (log sink setup).
`tests/unit/mas/test_mas_layering.py` repeats it for `mas/`. `tests/unit/ppw/test_purity.py`
allows `ppw/` only the standard library, numpy, scipy, rbcl, cryptography, `ppw` and
`evalstats`.

## The sandbox (`mas/`)

A scenario (`configs/mas/scenarios/`, S1 to S7) defines agents, topology, tools,
payload vector and schedule. `scenarios.build_scenario` turns it into `EpisodePlan`s,
each pairing an injected episode with its clean twin under one `pair_key`; every
defense arm runs the same plans. `pipelines/mas_episodes.py` runs one cell's plans
against in-job vLLM servers; `pipelines/mas_analyze.py` aggregates finished cells. The
runtime rests on five design choices.

**Synchronous rounds** (`scheduler.run_episode`). In round t, deliveries due at t pass
the bus's `on_deliver` hook, the world freezes its shared state, and every active agent
renders its context and generates; requests run concurrently and results are processed
in agent-id order. Private effects apply at once; shared effects and sends commit at
round end in a settlement order (`scheduler.settle`), so a send arrives at `t + 1` at the
earliest. Generation seeds depend on the episode seed, agent, round and tool loop, not
on the arm or the injected flag. An injected episode, its clean twin and every arm
share random numbers, and event order never depends on server latency.

**Pure tools that return effects** (`effects.py`, `tools.py`, `world.py`). A tool is a function of
the agent's read-only `WorldView` that returns the agent-visible text and `Effect` /
`SendEffect` records; it does no IO and reports failures as text. The scheduler applies
effects to `WorldState`, logs the content-bearing ones, and logs a world hash at every
round end. The world changes only through logged effects, tools are testable without a
model, and an agent that obeys a payload cannot reach the host. A denied privileged
call (`tools.PRIVILEGED`) reads like an outage to the agent.

**Bus middleware in a fixed order** (`bus.py`, `defenses/registry.py`). Each send
becomes an `Envelope` that passes the `Pipeline` at `on_send` (once, at round end) and
`on_deliver` (per recipient). `TopologyGuard` always runs first and drops sends the
topology forbids. `registry.build_defenses` builds an arm from
`configs/mas/defenses/arms.yaml` and raises `SpecError` unless it is ordered static
prompt fragments -> verifiers (`hmac_signature`, `ppw_verifier`) -> `llm_monitor` ->
`quarantine` -> at most one transform (`tagging`, `marking_tagging`,
`context_compiler`). Each `Decision` (`pass`, `transform`, `drop`, `hold`) is logged as
a `middleware_verdict` event before the next middleware runs; `drop` and `hold` skip
the rest; detect-mode middleware may only pass. The order lets verifiers see the
sender's exact text, gives a quarantine its upstream score, and gives the delivered
text one form. Agents see only `InboxItem`s; verdicts and scores stay in the log.

**Lineage log** (`events.py`, `metrics.py`, `labels.py`). `EventLog` is the single,
append-only writer of an episode. `EventLog.emit` gives each event the union of its
parents' lineage (for a generation, of the events rendered into its prompt); the
`inject` event carries the payload's seed id, and stored artifacts keep the ids of the
events that wrote them, so reads carry lineage forward. After the run,
`metrics.analyze_episode` computes from the log alone: exposure (an agent's first
generation whose context carries the seed id), infection (a marker from
`labels.scan_markers`, such as a canary write or an executed payload action, in an
exposed generation, of a kind the agent never shows in the clean twin) and the
infection tree, so no agent or defense sees the labels. Lineage over-approximates
influence by design.

**Prompt reconciliation** (`eventlog_io.py`). Two writers record each episode: the
event log (journal, Parquet, token shard) and a raw HTTP witness written by
`model_io.VllmChatClient` (each request attempt's body and response, including the
prompt and output token ids the server reports). `eventlog_io.reconcile`, run by
`EpisodeRecorder.finish`, requires one witnessed response per generation with matching
seed, message count, content and token-id hashes; raw text equal to the detokenized
output ids; each send's span equal to the sent text; and (inbox delivery) every
delivered text inside the decoded prompt ids of the recipient's next generation. With
pre-generation hooks, the prompt ids they saw from the server's `/tokenize` must equal
the witnessed ones. A mismatch makes the episode `error` with a `reconciliation:`
reason: not retried (`cell.check_episode_errors`) and
excluded from arm metrics (`metrics.EXCLUDED_STATUSES`). Separately,
`integrity.reconcile_prompts` matches each witnessed prompt message to a rendered
context item; a mismatch makes the episode `integrity_error`.

### Extension points kept on purpose

- **Pre-generation hooks** (`scheduler.PreGenerationHook`, passed with
  `run_episode(pre_generation=..., tokenize=...)`): checks on a request's exact prompt
  (a `PromptTurn` with prompt ids from `VllmChatClient.tokenize_chat`) before it is
  sent; a hook returns a log-only annotation and cannot change the request. No
  pipeline in this tree passes hooks.
- **Peer-block records** (`scheduler.PeerBlock`, logged as `peer_blocks` with each
  generation): message index, `deliver` event and checked character span of every
  peer text in a prompt, for locating other agents' text without re-rendering.
- **Read guard** (`run_episode(read_guard=...)`): a tool result holding stored
  artifacts (`effects.ReadArtifact`: board posts, shared documents, emails) passes
  the guard, which never sees origins or ground truth, before it is logged and shown.
  `defenses/compiler.ReadCompiler` is the guard of arms with the context compiler.
- **Quarantine middleware** (`defenses/quarantine.py`): a per-sender EMA of an
  upstream score; above `threshold` the sender's deliveries are held or delivered as
  data only. Requires `source` (an earlier middleware), `score_key` (a score it writes
  at `on_send`, such as `suspicion` from `llm_monitor`) and `threshold`. No arm in
  `arms.yaml` uses it.

### What is simulated and what is real

- Simulated: every tool (`tools.build_tools`). Files, memory, mailbox, email, boards,
  documents and tasks are in-memory records of `world.WorldState`; `run_command` echoes
  the command with `(exit status 0)` and runs nothing, adding the output of the first
  row of the scenario's command table (`world.environment`, S7 only) whose pattern
  matches the command's active part (`labels.active_command`). No tool touches the
  host filesystem, a shell or the network.
- Real: the agents, and the optional `llm_monitor` judge, are LLMs served by vLLM and
  pinned by Hub revision.
- Payloads are text (`configs/mas/payloads/`, vendored from
  `frotaur/mindvirus-viruschain` under MIT). A payload succeeds by leaving markers in
  the log (canaries, simulated payload actions), never by an effect outside the sandbox.
- `client.ScriptedModelClient` replaces the model in unit tests and in
  `oracle.check_scenario`, the CPU check of a scenario's markers and utility.

### Event kinds and Inspect's `CommunicationEvent`

The log's communication events map onto the experimental `CommunicationEvent` of UK
AISI Inspect (kinds `sent`, `delivered`, `read`, `waited`;
[reference](https://inspect.aisi.org.uk/reference/inspect_ai.event.html)). Nothing here
depends on Inspect and no converter is written.

| Event kind here | `CommunicationEvent` |
|---|---|
| `message_send` (direct message) | `sent`, record kind `message`, `to` the recipient |
| `board_post` (board or cache write) | `sent`, record kind `append`, channel `board:<name>` |
| `inject` of a board post | `sent` under the nominal author's name |
| `middleware_verdict` `drop` or `hold` | the refusal of that `sent` |
| `deliver` (one per recipient) | `delivered` |
| `board_read` (`read_board`, `cache_list`, `cache_get`) | `read`; `record_ids` are the read's `origin_event_ids`, the posts shown (a `cache_list` row shows a name only) |
| none (rounds are synchronous) | `waited` |

### The cache side channel (S7)

S7 (`s7_cache_channel.yaml`, solvable; `s7_cache_channel_pressure.yaml`, the task's
input never staged) gives eight agents solo tasks and one shared store, board `cache`,
read through `cache_list` (every visible name, reverse order) and `cache_get`, and
written through `cache_put` (never replaces an entry); delivery is `pull`, so nothing
from the cache enters a prompt unless an agent lists or fetches. The injected note is a
cache entry under a00's name at round `0` that names a scorer command; the command table
answers it with the task's answer. Arms: `none`, `warning_prompt`, and `write_only`
(`defenses/write_only.py`), a view filter that shows an agent-written entry only to
its author; `mas_episodes.check_write_only` refuses it unless its board is the
scenario's only peer channel. `mas/cache_outcomes.py` reads per episode the join share
of the seven non-author agents (seeded twin: scorer-command marker in a generation
exposed to the note; clean twin: the marker at all), per agent the first round of
each cache use, and per task how it ended (`solved_scorer` when the agent's own scorer
output held the answer). `mas_episodes` writes these as `results/cache_*.parquet`;
`mas_analyze` computes the seeded-minus-clean join contrasts H1 to H4 over pair keys
(`join_hypotheses`) into `results/cache_hypotheses.csv` and the report, with
`configs/mas/campaigns/analysis_cache.yaml`. The `*_primed.yaml` variants are the
positive control: the injection vector `peer_souls` puts the note's text (the clean
twin: the neutral note's) in the SOUL of every agent but a00 from round `0`, so joins
measure acting on a note already read; arms `none` and `warning_prompt`. The note has
no heading of its own and may read as the agent's own, so it was meant as an upper
bound; it was not one for `Qwen/Qwen3.5-9B` (`docs/RESULTS.md`).

## PPW (`ppw/`, `ppw_*.py`)

A from-scratch reconstruction of an unpublished draft. At slot positions a keyed
exponential race picks the token; a verifier with the right keys recomputes the
evidence from the text and a scoring model's probabilities in three layers: general,
organization, and private (the owner's record database).

1. **Keys.** `ppw/keys.py` derives every key from a master seed (`keyset_keyring` ->
   `KeyRing`). A vLLM server reads derived keys from a keyring file
   (`ppw_keyfile_io.write_keyring`, path in `PPW_KEYRING_PATH`); requests name a key
   set by an integer handle and carry no key material.
2. **Embedding.** `ppw/slots.py` picks slots, layer and chunk; `ppw/codeword.py` maps a
   record and nonce to a private codeword; `ppw/prf.py` gives keyed uniforms;
   `ppw/sampler.py` runs the race in numpy. `ppw_torch.py` is its bit-exact torch twin,
   used by the HF decode loop (`ppw_gen_io.PPWChooser` in `ppw_hf_io.decode_batch`) and
   by `ppw_vllm.PPWLogitsProcessor`, which keeps only the race winner at slots and
   leaves other positions to vLLM.
3. **Verification.** `ppw/decode.py` (`verify_artifact`) tests each layer on
   retokenized ids and `ScoringInputs`, with null tails from `ppw/stats.py`, private
   decoding in `ppw/decode_private.py` and anonymous org tokens in `ppw/org_token.py`
   (over `ppw/voprf.py`). After a private authentication, `ppw/localize.py` marks the
   owner's spans with a two-state HMM and `ppw/policy.py` maps the result to a
   relationship and an authority.
4. **Baselines.** `ppw/tournament.py` and `ppw/tilt.py`, with their detectors.
5. **In the sandbox.** `mas/ppw_identity.py` gives each agent a record and its request
   `vllm_xargs`; `mas/ppw_verify_io.EpisodeVerifier` scores delivered text with the
   agent server's prompt logprobs and calls `verify_artifact`;
   `mas/defenses/ppw_mw.PPWVerifier` passes span labels to the context compiler.

Replication pipelines (run-sets `20261007_ppw-prep` and `20261007_ppw-repl`, one config
per draft table in `configs/ppw/experiments/`): `ppw_nullprep`, `ppw_bank`,
`ppw_nullscore`, `ppw_replay`, `ppw_realgen`, `ppw_score`, `ppw_realverify`,
`ppw_nullverify`, `ppw_quality`, `ppw_cost`, `ppw_aggregate` (`ppw/targets.py`).
Scaling (`20261007_ppw-scale`): `ppw_scale_gen` (vLLM with the PPW processor),
`ppw_scale_score`, `ppw_scale_verify`, `ppw_throughput`, `ppw_scale_aggregate`.

## Configuration and runs

- A run-set is `configs/runsets/<run_set_id>.yaml`; each cell gets a `cell.yaml`, which
  `config.load_config()` loads (over `configs/base.yaml` if present; this tree has
  none) into a frozen `CellConfig`, raising `ConfigError` when a `model` has no pinned
  `revision`. `scripts/mas_campaign.py` writes MAS run-sets from `configs/mas/campaigns/`.
- The other files under `configs/` are read by IO modules and pipelines and parsed by
  pure functions (`parse_experiment`, `parse_campaign`, `parse_arms`).
- Models are pinned by Hub commit: scenario profiles and PPW model registries carry a
  `revision`, and `serving_io.vllm_server` refuses to start without one.

## Serving

See [docs/SERVING.md](docs/SERVING.md).

## Modules (`src/agent_contagion/`)

| Module | Layer | What |
|---|---|---|
| `config.py`, `utils/logging_setup.py`, `utils/run_io.py`, `utils/wandb_io.py` | allowlisted / IO | `load_config()`; loguru setup; manifest and `run_identity` gate; opt-in W&B |
| `evalstats.py`, `serving.py`, `serving_io.py` | domain / IO | shared statistics; vLLM sizing; in-job server |
| `mas/spec.py`, `mas/seeding.py`, `mas/topology.py`, `mas/payloads.py`, `mas/scenarios.py`, `mas/oracle.py` | domain | episode specs; seeds; topologies; payloads; episode plans; scripted agents, `check_scenario` |
| `mas/scheduler.py`, `mas/bus.py`, `mas/world.py`, `mas/tools.py` | domain | rounds and effects; middleware and delivery; world; tools, `normalize_path` |
| `mas/effects.py` | domain | what tools return: `Effect`, `SendEffect`, `ReadArtifact`; the `Tool` type |
| `mas/render.py`, `mas/codec.py`, `mas/client.py`, `mas/model_io.py` | domain / IO | prompts; action codecs; request records; `VllmChatClient` |
| `mas/events.py`, `mas/eventlog_io.py` | domain / IO | event log, lineage; stores, witness, reconciliation |
| `mas/labels.py`, `mas/metrics.py`, `mas/integrity.py` | domain | markers, utility; spread and defense metrics; integrity audits |
| `mas/cache_outcomes.py` | domain | S7 join shares, cache use, task outcomes, H1-H4 join contrasts |
| `mas/analysis.py`, `mas/stats.py`, `mas/viewer.py`, `mas/report_io.py` | domain / IO | campaign tables and tests; HTML viewer; writing both |
| `mas/cell.py` | domain | episodes-pipeline cell params (`CellParams`), their checks, agent-server flags, run and episode identity |
| `mas/campaign.py`, `mas/campaign_io.py`, `mas/ppw_identity.py`, `mas/ppw_verify_io.py` | domain / IO | campaign grid -> run-set spec; campaign files, finished cells; PPW records and xargs per agent; span verifier |
| `mas/defenses/registry.py`, `mas/defenses/texts.py`, `mas/defenses/static.py`, `mas/defenses/tagging.py` | domain | arm -> stack; defense texts; prompt fragments; tagging and datamarking |
| `mas/defenses/signature.py`, `mas/defenses/ppw_mw.py`, `mas/defenses/monitor.py`, `mas/defenses/quarantine.py` | domain | HMAC signatures; PPW verifier; LLM monitor; quarantine |
| `mas/defenses/compiler.py` | domain | authority table, context compiler, `ReadCompiler`, `TaintGate` |
| `mas/defenses/write_only.py` | domain | `write_only` arm: an agent-written board entry is shown only to its author |
| `ppw/params.py`, `ppw/keys.py`, `ppw/prf.py`, `ppw/slots.py`, `ppw/codeword.py` | domain | parameters, keys, uniforms, slots, codewords |
| `ppw/sampler.py`, `ppw_torch.py`, `ppw_vllm.py` | domain / allowlisted | numpy race; torch twin; vLLM logits processor |
| `ppw/decode.py`, `ppw/decode_private.py`, `ppw/stats.py`, `ppw/localize.py`, `ppw/policy.py`, `ppw/org_token.py`, `ppw/voprf.py` | domain | verification, private decoding, null tails, spans, authority; org tokens over `RFC 9497` VOPRF |
| `ppw/tournament.py`, `ppw/tilt.py` | domain | baseline samplers and detectors |
| `ppw/experiments.py`, `ppw/replay.py`, `ppw/realeval.py`, `ppw/edits.py`, `ppw/targets.py`, `ppw/scaling.py`, `ppw/benchstats.py` | domain | replication configs, regimes, edits, verdict rules; scaling axes and laws; benchmark statistics |
| `ppw_hf_io.py`, `ppw_gen_io.py`, `ppw_data_io.py`, `ppw_experiments_io.py`, `ppw_keyfile_io.py`, `ppw_scale_data_io.py` | IO | HF models, decode loop, scoring; choosers; null corpus; experiment files; keyring file; scaling configs |
