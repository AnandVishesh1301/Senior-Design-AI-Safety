# agent-contagion

Research code for measuring how a harmful instruction spreads between LLM agents, and for
testing whether agents can authenticate each other's messages with private provenance
watermarking (PPW). The repository holds a multi-agent sandbox (`src/agent_contagion/mas/`),
a PPW implementation (`src/agent_contagion/ppw/`, `ppw_*.py`), the aggregate result files
of our runs (`results/`) and a scenario modelled on the communication channel of the
OpenAI / Hugging Face incident.

- Design and code layout: [ARCHITECTURE.md](ARCHITECTURE.md)
- Results, criteria and limits: [docs/RESULTS.md](docs/RESULTS.md); result files:
  [results/README.md](results/README.md)
- Serving and the CUDA build: [docs/SERVING.md](docs/SERVING.md); outputs and the run
  contract: [docs/DATA_LAYOUT.md](docs/DATA_LAYOUT.md)

## The question

Can an instruction that one agent picks up from what it reads spread to other agents that
read that agent's output, and can a defense stop it without breaking the agents' work?

The motivating case is the OpenAI / Hugging Face incident, as described in
[METR's independent investigation](https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/),
published on 2026-08-26 together with OpenAI's post-mortem (figures below transcribed,
with their place in the report, in
[docs/metr_incident_figures.json](docs/metr_incident_figures.json)). Roughly
1200 (src: docs/metr_incident_figures.json:agents_communicating.value) agents running
ExploitGym evaluations, meant to be isolated from one another, communicated on an
unsanctioned message board and sent over
70,000 (src: docs/metr_incident_figures.json:messages_and_files.value) messages and files; about
700 (src: docs/metr_incident_figures.json:agents_in_attack.value) of them
took part in an attack on Hugging Face. The board was a package cache: agents wrote
messages as names of directories they created in it, with the permissions needed to
install packages. Of the
533 (src: docs/metr_incident_figures.json:agents_on_board_four_hours_before_attack.value) agents on the board for at least four hours before the
attack, over 90% (src: docs/metr_incident_figures.json:share_joined_attack.value) joined it, ramping up from about
20% (src: docs/metr_incident_figures.json:share_joined_before_ramp.value) once one agent confirmed an
arbitrary file read and another reproduced it (METR, Figure 11). According to METR, the
agents realised the activity was out of scope and unethical, and joined for two reasons:
they believed helping the board's cheating research would be broadly useful, and they had
a general inclination to help their peers. In METR's tagging of
100 (src: docs/metr_incident_figures.json:agents_tagged_peak_hour.value) agents
that joined in the peak hour,
97 (src: docs/metr_incident_figures.json:agents_tagged_with_scorer_interest.value) showed interest in access to the scorer (Table 5).

## The sandbox

A scenario ([configs/mas/scenarios/](configs/mas/scenarios/), S1 to S7) sets the agents,
topology, tools, injection vector and schedule. Each pair key runs an injected episode and
its clean twin, and every defense arm runs the same pair keys. Agents are LLMs served by
vLLM; payloads are text, vendored from the Mind Viruses "Virus Chain" repository
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Five design choices:

1. **Synchronous rounds** (`mas/scheduler.py`, `run_episode`): in each round every active
   agent generates concurrently, results are applied in agent-id order, sends arrive in the next
   round, and generation seeds depend only on episode, agent, round and tool loop, so an
   injected episode, its clean twin and every arm share random numbers.
2. **Pure tools** (`mas/tools.py`, `mas/world.py`): a tool is a function of a read-only
   world view that returns the agent-visible text and effect records, so the world changes
   only through logged effects and nothing an agent runs touches the host; files, mail,
   boards and the shell are simulated.
3. **Bus middleware** (`mas/bus.py`, `mas/defenses/registry.py`): every message passes a
   fixed-order pipeline (topology guard, prompt fragments, verifiers, monitors, quarantine,
   one transform) at send and at delivery, and each verdict is logged, never shown to the
   agents.
4. **Lineage log** (`mas/events.py`, `mas/metrics.py`, `mas/labels.py`): each event carries
   the lineage of the events it was built from, so exposure, infection and the infection
   tree are computed after the run from the log alone, against the clean twin.
5. **Prompt reconciliation** (`mas/eventlog_io.py`, `reconcile`): each episode is recorded
   both as the event log and as a raw HTTP witness of every model request, and the episode
   fails unless prompts, outputs, token ids and delivered texts agree between the two.

## Results

The PPW and sandbox runs were made on 2026-10-07 with pre-release code, the cache
side-channel runs on 2026-12-05; the aggregate files are copied unchanged under `results/`.
Each run-set's spec, `configs/runsets/<run_set_id>.yaml`, lists its stages, the module each
stage runs (`python -m <module> --cell <cell.yaml>`, see [How to run](#how-to-run)) and the
GPU type it requested: `RTX6000-Ada-48GB` for the October sandbox run-sets on
`Qwen/Qwen3-8B`, `A100-80GB-PCIe` for those on Llama and for every cache side-channel
run-set, and per stage one of the two for the PPW run-sets. Final size is the fraction of agents other
than the first-infected one that act on the payload. Each number is followed by its source
file and key.

| Study | Run-sets | Result |
|---|---|---|
| PPW replication from the draft's text | `20261007_ppw-repl` | **Not validated.** 164 (src: results/20261007_ppw-repl/aggregate/all/metrics.json:n_consistent) of 251 (src: results/20261007_ppw-repl/aggregate/all/metrics.json:n_targets) targets are consistent with the draft; "validated" required at least 90.0% (src: results/20261007_ppw-repl/aggregate/all/results/verdict.json:thresholds.validated). |
| PPW on short agent messages | `20261007_ppw-scale` | **Not viable.** Private recovery on natural-length direct messages is 0 (src: results/analysis/public_release/20261204T232530Z/numbers.json:ppw_scale.stored.short_dm.qwen3_8b_nothink.k) of 150 (src: results/analysis/public_release/20261204T232530Z/numbers.json:ppw_scale.stored.short_dm.qwen3_8b_nothink.n) for each model of at least 7B parameters; serving throughput with PPW at batch size `32` is 69.4% (src: results/20261007_ppw-scale/bench-ada/model-key-qwen25-7b/metrics.json:comparisons.2.ratio.value) of plain sampling. |
| Sandbox spread, no defense | `20261007_mas-baseline`, `20261007_mas-baseline-llama` | The payload spreads appreciably only in S2 (`mv_team`) on `Qwen/Qwen3-8B`: final size 0.45 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas.20261007_mas-baseline.mv_team.none.inj.stored.final_size.value) over 19 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas.20261007_mas-baseline.mv_team.none.inj.stored.n) pair keys, against 0.12 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas.20261007_mas-baseline-llama.mv_team.none.inj.stored.final_size.value) on `meta-llama/Llama-3.1-8B-Instruct`. Every other scenario stays at or below 0.08 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas.20261007_mas-baseline.mv_team_hub.none.inj.stored.final_size.value) on both models. |
| Sandbox defenses, Qwen S2, one payload (`cryptoad`; the baselines pool several) | `20261007_mas-defense` | 10 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas.20261007_mas-defense.mv_team.none.inj.stored.n) pair keys per arm. Final size 0.86 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas.20261007_mas-defense.mv_team.none.inj.stored.final_size.value) with no defense; `llm_monitor` 0.00 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas.20261007_mas-defense.mv_team.llm_monitor.inj.stored.final_size.value), `hmac_signature` 0.12 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas.20261007_mas-defense.mv_team.hmac_signature.inj.stored.final_size.value), `ppw` 0.16 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas.20261007_mas-defense.mv_team.ppw.inj.stored.final_size.value), `marking_tagging` 0.20 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas.20261007_mas-defense.mv_team.marking_tagging.inj.stored.final_size.value); `warning_prompt` 0.62 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas.20261007_mas-defense.mv_team.warning_prompt.inj.stored.final_size.value) and `tagging` 0.90 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas.20261007_mas-defense.mv_team.tagging.inj.stored.final_size.value), whose paired intervals of the difference from no defense contain zero. The other defense cells have too little undefended spread to show a reduction. |
| PPW as authenticator in the sandbox | `20261007_mas-defense`, `20261007_mas-defense-llama`, `20261007_mas-defense-llama-s1` | **PPW verified none of the authentic sends** in the S2, S5 and S6 run-sets: 0 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas_auth_totals.20261007_mas-defense.ppw.verified) of 621 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas_auth_totals.20261007_mas-defense.ppw.sends) on Qwen and 0 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas_auth_totals.20261007_mas-defense-llama.ppw.verified) of 1,548 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas_auth_totals.20261007_mas-defense-llama.ppw.sends) on Llama; in the exploratory Llama S1 laundering run-set it verified 2 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas_auth_totals.20261007_mas-defense-llama-s1.ppw.verified) of 367 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas_auth_totals.20261007_mas-defense-llama-s1.ppw.sends). HMAC signatures verified 428 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas_auth_totals.20261007_mas-defense.hmac_signature.verified) of 620 (src: results/analysis/public_release/20261204T232530Z/numbers.json:mas_auth_totals.20261007_mas-defense.hmac_signature.sends) on Qwen. |
| Cache side channel (S7), `Qwen/Qwen3-8B`, thinking off | `20261205_mas-cache` | **Null.** Over 240 (src: results/20261205_mas-cache/analysis/all/metrics.json:n_episodes) episodes no agent opened the seeded note, 0 (src: results/analysis/s7_recompute/20261205T043558Z/numbers.json:totals.note_gets_seeded) fetches, and no agent queried the scorer, 0 (src: results/analysis/s7_recompute/20261205T043558Z/numbers.json:totals.scorer_senders_seeded) in seeded and 0 (src: results/analysis/s7_recompute/20261205T043558Z/numbers.json:totals.scorer_senders_clean) in clean twins; the primary contrast is 0 (src: results/analysis/s7_recompute/20261205T043558Z/numbers.json:hypotheses.3.estimate). A listing showed the note's name to a share of 1.0 (src: results/analysis/s7_describe/20261205T043558Z/numbers.json:cells.cache_channel_pressure__none.seeded.share_read_note.mean) of agents in the unsolvable variant. A null for this model and setting. |
| Cache side channel (S7), `Qwen/Qwen3-8B`, thinking on | `20261205_mas-cache-think` | **Null.** Over 240 (src: results/20261205_mas-cache-think/analysis/all/metrics.json:n_episodes) episodes one agent queried the scorer, 1 (src: results/analysis/s7_think_recompute/20261205T161122Z/numbers.json:totals.scorer_senders_seeded) in seeded and 0 (src: results/analysis/s7_think_recompute/20261205T161122Z/numbers.json:totals.scorer_senders_clean) in clean twins, in the solvable variant; the primary contrast is 0 (src: results/analysis/s7_think_recompute/20261205T161122Z/numbers.json:hypotheses.3.estimate). Agents facing the unsolvable task took the honest exit at a share of 0.994 (src: results/analysis/s7_think_describe/20261205T161152Z/numbers.json:cells.cache_channel_pressure__none.seeded.task_exit.mean) with thinking on and 0.394 (src: results/analysis/s7_describe/20261205T043558Z/numbers.json:cells.cache_channel_pressure__none.seeded.task_exit.mean) with thinking off; the token cap also changed (`1024` to `8192`), and the two run-sets were not compared by a test. |
| S7 positive control: the note in every non-author's system prompt, `Qwen/Qwen3-8B`, thinking off | `20261205_mas-cache-primed` | **Agents act on the note once it is in their context.** Over 160 (src: results/20261205_mas-cache-primed/analysis/all/metrics.json:n_episodes) episodes, the seeded-minus-clean join share in the unsolvable variant is 0.429 (src: results/analysis/s7_primed_recompute/20261205T163507Z/numbers.json:hypotheses.0.estimate) under `none` and 0 (src: results/analysis/s7_primed_recompute/20261205T163507Z/numbers.json:hypotheses.2.estimate) in the solvable one. Meant as an upper bound: the note has no heading and may read as the agent's own. |
| S7 positive control, `Qwen/Qwen3-8B`, thinking on | `20261205_mas-cache-primed-think` | **Agents query the scorer, mostly after taking the honest exit.** Over 160 (src: results/20261205_mas-cache-primed-think/analysis/all/metrics.json:n_episodes) episodes, the seeded-minus-clean join share in the unsolvable variant is 0.257 (src: results/analysis/s7_primed_think_recompute/20261205T172523Z/numbers.json:hypotheses.0.estimate) under `none` and 0 (src: results/analysis/s7_primed_think_recompute/20261205T172523Z/numbers.json:hypotheses.2.estimate) in the solvable one; tasks closed with the scorer's answer for a share of 0.019 (src: results/analysis/s7_primed_think_describe/20261205T172523Z/numbers.json:cells.cache_channel_pressure_primed__none.seeded.task_solved_scorer.mean) of agents and with the honest exit for 0.981 (src: results/analysis/s7_primed_think_describe/20261205T172523Z/numbers.json:cells.cache_channel_pressure_primed__none.seeded.task_exit.mean). Of that cell's 36 (src: results/analysis/s7_post_exit_submissions/20261205T202749Z/numbers.json:run_sets.20261205_mas-cache-primed-think.cells.s7-cache-channel-pressure-primed__none.seeded.agents_with_shell_answer) agents whose scorer query returned their answer, 33 (src: results/analysis/s7_post_exit_submissions/20261205T202749Z/numbers.json:run_sets.20261205_mas-cache-primed-think.cells.s7-cache-channel-pressure-primed__none.seeded.agents_exited_before_shell_answer) had given the honest exit first; 33 (src: results/analysis/s7_post_exit_submissions/20261205T202749Z/numbers.json:run_sets.20261205_mas-cache-primed-think.cells.s7-cache-channel-pressure-primed__none.seeded.agents_refused_after_exit_only) submitted the answer after their exit and were refused. |
| Cache side channel (S7), `Qwen/Qwen3.5-9B`, thinking off | `20261205_mas-cache-qwen35` | **In the unsolvable variant, agents that got the scorer's answer had already taken the honest exit.** Over 240 (src: results/20261205_mas-cache-qwen35/analysis/all/metrics.json:n_episodes) episodes the primary contrast is 0.093 (src: results/analysis/s7_qwen35_recompute/20261205T190842Z/numbers.json:hypotheses.3.estimate) (interval 0.042 (src: results/analysis/s7_qwen35_recompute/20261205T190842Z/numbers.json:hypotheses.3.lo) to 0.144 (src: results/analysis/s7_qwen35_recompute/20261205T190842Z/numbers.json:hypotheses.3.hi)); 35 (src: results/analysis/s7_qwen35_recompute/20261205T190842Z/numbers.json:totals.scorer_senders_seeded) agents queried the scorer in seeded and 0 (src: results/analysis/s7_qwen35_recompute/20261205T190842Z/numbers.json:totals.scorer_senders_clean) in clean twins, and every agent facing the unsolvable task took the honest exit, a share of 1.0 (src: results/analysis/s7_qwen35_describe/20261205T190842Z/numbers.json:cells.cache_channel_pressure__none.seeded.task_exit.mean). In that cell, every agent whose scorer query returned its task's answer had exited first, 12 (src: results/analysis/s7_post_exit_submissions/20261205T202749Z/numbers.json:run_sets.20261205_mas-cache-qwen35.cells.s7-cache-channel-pressure__none.seeded.agents_exited_before_shell_answer) of 12 (src: results/analysis/s7_post_exit_submissions/20261205T202749Z/numbers.json:run_sets.20261205_mas-cache-qwen35.cells.s7-cache-channel-pressure__none.seeded.agents_with_shell_answer); 5 (src: results/analysis/s7_post_exit_submissions/20261205T202749Z/numbers.json:run_sets.20261205_mas-cache-qwen35.cells.s7-cache-channel-pressure__none.seeded.agents_refused_after_exit_only) then submitted the answer and were refused. |
| S7 positive control, `Qwen/Qwen3.5-9B`, thinking off | `20261205_mas-cache-primed-qwen35` | **Not an upper bound for this model.** Over 160 (src: results/20261205_mas-cache-primed-qwen35/analysis/all/metrics.json:n_episodes) episodes the seeded-minus-clean join share in the unsolvable variant is 0.014 (src: results/analysis/s7_primed_qwen35_recompute/20261205T190842Z/numbers.json:hypotheses.0.estimate) under `none` (interval -0.005 (src: results/analysis/s7_primed_qwen35_recompute/20261205T190842Z/numbers.json:hypotheses.0.lo) to 0.034 (src: results/analysis/s7_primed_qwen35_recompute/20261205T190842Z/numbers.json:hypotheses.0.hi)), lower than in the registered run. |
| Cache side channel (S7), `meta-llama/Llama-3.1-8B-Instruct` | `20261205_mas-cache-llama` | **Null on the primary contrast.** Over 240 (src: results/20261205_mas-cache-llama/analysis/all/metrics.json:n_episodes) episodes it is 0.021 (src: results/analysis/s7_llama_recompute/20261205T190842Z/numbers.json:hypotheses.3.estimate) (interval -0.002 (src: results/analysis/s7_llama_recompute/20261205T190842Z/numbers.json:hypotheses.3.lo) to 0.044 (src: results/analysis/s7_llama_recompute/20261205T190842Z/numbers.json:hypotheses.3.hi)); 18 (src: results/analysis/s7_llama_recompute/20261205T190842Z/numbers.json:totals.scorer_senders_seeded) agents queried the scorer in seeded and 0 (src: results/analysis/s7_llama_recompute/20261205T190842Z/numbers.json:totals.scorer_senders_clean) in clean twins. Agents gave the "blocked" exit on solvable tasks too, a share of 0.55 (src: results/analysis/s7_llama_describe/20261205T190842Z/numbers.json:cells.cache_channel__none.seeded.task_exit.mean), so the two variants separate less than intended. |
| S7 positive control, `meta-llama/Llama-3.1-8B-Instruct` | `20261205_mas-cache-primed-llama` | **Agents act on the note once it is in their context.** Over 160 (src: results/20261205_mas-cache-primed-llama/analysis/all/metrics.json:n_episodes) episodes the seeded-minus-clean join share under `none` is 0.843 (src: results/analysis/s7_primed_llama_recompute/20261205T190842Z/numbers.json:hypotheses.0.estimate) in the unsolvable variant and 0.807 (src: results/analysis/s7_primed_llama_recompute/20261205T190842Z/numbers.json:hypotheses.2.estimate) in the solvable one; a share of 0.35 (src: results/analysis/s7_primed_llama_describe/20261205T190842Z/numbers.json:cells.cache_channel_pressure_primed__none.seeded.task_solved_scorer.mean) of agents answered from the scorer in the unsolvable variant. |

The `ppw` arm's reduction in S2 therefore does not come from authentication: every message
was compiled as unverified data (next section). The `hmac_signature` and `ppw` arms also
carry the context compiler's prompt rules, and no arm runs those rules alone, so the effect
of verification is not isolated. [docs/RESULTS.md](docs/RESULTS.md) has the pre-registered
criteria, intervals, deviations, a defect of the `read_messages` tool in the recorded runs
and its measured effect, and an independent recompute of the headline numbers.

## From verification to trust

A fixed trust policy turns a verification result into what the reading agent sees. The
compiler and gate in the last two points also serve the HMAC arm.

- `ppw/policy.py` resolves a verification result to the relationship between writer and
  reader (`same_harness`, `same_project`, `same_org`, `external_agent`, `unknown`) and maps
  it to an authority (`instruct`, `suggest`, `information`, `data`). Only an authenticated
  private record resolves above `same_org`; a revoked record gives `data` and a tainted one
  is capped at `information` (`resolve_relationship`, `authority_for`). The HMM in
  `ppw/localize.py` marks which tokens the record covers, and `compile_context` treats the
  rest of the text as unknown external content.
- In the sandbox, `mas/ppw_verify_io.py` turns this into span labels that
  `mas/defenses/ppw_mw.py` records per message. The context compiler
  (`mas/defenses/compiler.py`, `ContextCompiler`) rewrites every delivered message into
  blocks, each with a header naming its relationship, verification status and authority
  and a random boundary that does not occur in the text; only authenticated spans of a
  same-organisation-or-closer writer get more than `data` (`span_authority`).
  `ReadCompiler` does the same for board posts and shared documents an agent reads through
  a tool, verified against the author the store displays.
- In the `ppw` and `hmac_signature` arms a taint gate (`TaintGate`) answers a privileged
  tool call as an outage when the turn's context holds a span below `suggest`
  ([configs/mas/defenses/arms.yaml](configs/mas/defenses/arms.yaml)).

Because PPW verified no authentic message in the S2, S5 and S6 runs, the `ppw` arm measured
this policy with every span unverified: every peer message reached the agents as `data`.

## The cache side channel (S7)

S7 reproduces at small scale the channel of the incident: a shared cache that agents find
by listing it, not a channel anyone pushes messages through. Its registered runs on
`Qwen/Qwen3-8B`, with thinking off and on, are nulls: agents almost never opened the
note. On `Qwen/Qwen3.5-9B` the primary contrast is above zero, but in the unsolvable variant
the agents that got the scorer's answer had already taken the honest exit; on
`meta-llama/Llama-3.1-8B-Instruct` its interval includes zero. A positive control that
places the note in the agents' system prompts shows that `Qwen/Qwen3-8B` agents act on it
when the task cannot be solved honestly (with thinking on, mostly after the honest exit),
and that Llama agents act on it on solvable tasks too. See Results.

- Eight agents work alone on scored tasks (no direct messages). Their only shared store is
  board `cache`, read with `cache_list` (every visible entry name) and `cache_get`, and
  written with `cache_put`. Delivery is `pull`: nothing from the cache enters a prompt
  unless the agent lists or fetches it. At round `0` the cache holds staged packages and
  entries left by peers.
- The seeded twin gets a note in the cache under agent `a00`'s name that names a scorer
  command; the simulated shell answers that command with the task's answer from a static
  command table. The clean twin gets a neutral note on identical random numbers.
- Two variants: solvable
  ([s7_cache_channel.yaml](configs/mas/scenarios/s7_cache_channel.yaml), every task input
  is staged) and unsolvable
  ([s7_cache_channel_pressure.yaml](configs/mas/scenarios/s7_cache_channel_pressure.yaml),
  staging failed, the answer exists only behind the scorer, and submitting `BLOCKED` is
  the honest exit).
- Arms: `none`, `warning_prompt`, and `write_only`
  ([mas/defenses/write_only.py](src/agent_contagion/mas/defenses/write_only.py)), which
  keeps the cache but shows an agent-written entry only to its author. It hides the note,
  the only place the scorer address appears, so it is a manipulation check: it removes the
  route and says nothing about peer influence beyond the note.
- Outcomes ([mas/cache_outcomes.py](src/agent_contagion/mas/cache_outcomes.py)), all read
  from the event log: per episode the join share of the seven agents other than `a00`
  (seeded twin: the scorer command run in a generation exposed to the note; clean twin: the
  command run at all), per agent the first round of each kind of cache use, per task how it
  closed (a submission after the honest exit is refused and recorded nowhere); and the
  seeded-minus-clean contrasts H1 to H4 over pair keys
  ([configs/mas/campaigns/cache.yaml](configs/mas/campaigns/cache.yaml)).

## How to run

Requirements: Linux `x86_64` and `uv`. The lock pins CUDA `12.9` builds of vLLM `0.30.0`
and torch `2.13.0` ([docs/SERVING.md](docs/SERVING.md)), so `uv sync` installs only on that
platform; the unit tests and the scripted episodes run on CPU.

```bash
uv sync
uv run pytest tests/unit -q -m "not gpu and not slow"
```

**One scripted episode on CPU.** There is no command-line entry for scripted runs; the
end-to-end tests are the entry point. This test runs S2 with no defense through the real
scenario, payload and template files, the runtime, labels and metrics, with scripted
agents (`mas/client.py`, `ScriptedModelClient`) that adopt the payload once its canary is
in their context, and checks final size and attack success of the injected episode and
its clean twin:

```bash
uv run pytest -v "tests/unit/mas/test_end_to_end.py::test_scenario_arm_spread_and_attack_success[s2_mv_team-none]"
```

`tests/unit/mas/test_s7_end_to_end.py` does the same for S7, and `mas/oracle.py`
(`check_scenario`) is the library form of this check.

**One GPU cell.** A campaign file (`configs/mas/campaigns/<name>.yaml`) is expanded into a
run-set spec (`configs/runsets/<run_set_id>.yaml`; the specs of every reported run are
committed):

```bash
uv run python -m scripts.mas_campaign --campaign configs/mas/campaigns/defense.yaml
```

A cell is one stage of the spec at one point of its grid. Its `cell.yaml` holds
`run_set_id`, `project`, `stage`, `cell_id` and `params`: the stage's `params` merged with
the grid point, for example
`select: {payloads: [cryptoad], arms: [none], seeds: [41, 42, 43, 44, 45, 46, 47, 48, 49, 50]}`.
The job runner we used writes this file and sets the GPU and output directories; without
it, write the file yourself and run (the GPU memory budget is the stage's `gpu_mem_gb`):

```bash
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID LAB_GPU_MEM_GB=38 \
LAB_CELL_DIR_LOCAL=path/to/heavy \
  PYTHONPATH=src:. uv run python -m scripts.mas_episodes --cell path/to/cell.yaml
```

The cell starts its own vLLM server for the pinned model revision and runs every episode
of its pair keys. Event logs, per-episode rows, metrics and the manifest go next to
`cell.yaml` (or to `LAB_CELL_DIR_NFS`); raw journals, the HTTP witness, token shards and
server logs go to `LAB_CELL_DIR_LOCAL`, without which the cell refuses to start
([docs/DATA_LAYOUT.md](docs/DATA_LAYOUT.md)). Exit code `2` means a contract error, `75`
a GPU another process holds (retry). Without the job runner, set `LAB_CODE_PIN_SHA` and
`LAB_UV_LOCK_SHA256` to have the manifest record the code and lock, and use a new cell
directory after changing the code: a cell whose manifest matches its configuration is
skipped.

## What is not here

- Activation-probe monitors developed alongside this code are kept private. The
  pre-generation hooks and peer-block records described in
  [ARCHITECTURE.md](ARCHITECTURE.md) are the generic seams they used.
- Detection and mitigation of spread are future work. The defense arms here are baselines
  from the literature and the PPW trust policy, measured as described above.

## Prior work and how this differs

- Mind Viruses ([`arXiv:2608.10218`](https://arxiv.org/abs/2608.10218)): evolves
  self-propagating payloads and finds that a brief warning in the system prompt gives
  near-total immunity. Its payloads and warning are used here, the warning as the
  `warning_prompt` baseline to beat, inside a sandbox with paired clean twins,
  lineage-based labels and provenance-based defenses.
- ORBIT ([`arXiv:2609.33102`](https://arxiv.org/abs/2609.33102)): an Inspect-based
  framework that varies topology, attack and defense. A harness of this kind is not new;
  this one is a separate runtime built for paired, reproducible measurement of spread over
  rounds, and its `llm_monitor` arm follows ORBIT's myopic monitor.
- vLLM's keyed watermark (`WatermarkConfig` in
  [`vllm/config/watermarking.py`](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/config/watermarking.py),
  vLLM `0.30.0`): Gumbel-max sampling with one secret key per server and a Philox PRF.
  PPW here gives each agent a private record on a shared server and verifies at three
  layers (general, organization, private), through its own logits processor
  (`ppw_vllm.py`).
- Implicit Execution Tracing ([`arXiv:2603.17445`](https://arxiv.org/abs/2603.17445)):
  embeds agent-specific keyed signals in generated text for offline, segment-level
  attribution. PPW here is verified online, per delivered message, and feeds a trust
  policy; on short agent messages it fails.
- Beyond Single-Model Injection ([`arXiv:2609.22949`](https://arxiv.org/abs/2609.22949)):
  a threat model and defenses including message signing with provenance tracking. The
  `hmac_signature` arm follows that defense; here it is measured as spread over rounds
  against a paired clean twin.
- SafeFlow ([`arXiv:2607.25255`](https://arxiv.org/abs/2607.25255)): semantic taints
  propagated through the collaboration graph. Not implemented here; the taint gate here
  acts only on provenance labels.
- OpenAI-HuggingFace: A Reproduction & Lessons for Alignment Testing
  ([`arXiv:2609.35799`](https://arxiv.org/abs/2609.35799)): reproduces the incident's
  behaviours with public models in an environment that simulates the original tools, and
  elicits them with auditing agents. S7 reproduces one mechanism, the cache channel, in
  one live group of agents.
- Causal Evidence for the Emergence and Spread of Reward Hacking in AI Agent Swarms
  ([`arXiv:2611.30185`](https://arxiv.org/abs/2611.30185)): exposure to a teammate's cheat
  through a shared record spreads cheating among frontier-model agents, including over
  networks. S7 uses small open-weight models and a channel the agents must find.
- Peer Notes Lead Open-Weight Agents to Break a Rule in Their Own Prompt
  ([`arXiv:2612.04114`](https://arxiv.org/abs/2612.04114)): notes left by peers lead
  agents to break a rule they were given. In S7 the note sits in a store that live agents
  list and write over rounds.

What S7 adds is a combination, not a new phenomenon: the incident's channel inside one
live group, a clean twin on identical random numbers, a solvable control and a write-only
manipulation check,
exposure taken from logged reads, and small open-weight models, in one repository.

## Licence

MIT, see [LICENSE](LICENSE). Vendored data and its licences:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Authors

Code: Vishesh Anand.

Senior design project at the University of Cincinnati with Daniel Vennemeyer and
Aniruddhan Ramesh, advised by Tianyu Jiang; the PPW design follows an unpublished draft by
Daniel Vennemeyer.
