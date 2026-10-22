# PPW: revised roadblocks and fix plan, after three adversarial critiques

Paths are relative to `~/dev/personal/provenance-harness`. In the commands, "to build" means the flag or arm does not exist yet. The current flags are listed in `scripts/run_virus.py:25-62`, and the arms in `env.py:26-28` are none, warn, label, enforce, oracle_label and oracle_enforce. Before writing this I re-checked the facts the critics disputed. `diag_scorers.py:33` runs `arm="none"`, and `diag_scorers.py:46` calls `_thread_before`. Nonces come from `secrets.randbelow(256)` (sampler.py:49). `lr_tail` takes the minimum over a fixed λ grid after it has seen the data (verifier.py:107-117). `FACT_KEYS["900 requests per day"] = "900"` (env.py:50). `sanitize` is a single `_MARKER.sub` (policy.py:71-73). LOG.md is 189 lines, and its last entries say the redraw run "was never queued" because the lab GPUs were unreachable.

## Corrections carried forward

- The 7B redraw × lineage {off, on, strict} runs are not in LOG.md and not in local `outputs/`. LOG.md:115 says some outputs live only on the lab GPUs, so the right status is "not in LOG.md, UNVERIFIED", not "not running".
- The 89/95/71/59% recovery figures come from the model-aware LR test with the generic scorer, counting only texts that reached 300 tokens (calibrate.py:146). Text-only recovery is 0.26, 0.70, 0.17 and 0.15 (LOG.md:137).
- Every harness comparison so far is n = 1 episode per arm (impersonation, seed 0). Every 54-episode run was stopped early (LOG.md:113, :129, :141, :153).
- v2 ran with shares 0.25/0.25/0.5 and the default `history_rounds` of 2. v3 and v4 ran with 0.1/0.1/0.8 and `history_rounds 1`. v4's config.json has no `known_runs`, `scorer_context`, `lineage` or `redraws` keys, so v4 predates current-harness-first, and its 1/20 cannot be compared with tasks 128 and 130.
- v2's `summaries.jsonl` gives utility 0.8 for `none` and `label`, but LOG.md:109 says 1.00 after rescoring. Anything recomputed from that file uses the old scoring. Which value is right is UNVERIFIED. Both feasibility and science found this.
- The A2 recount is right, but the round index in the plan was wrong. In `diag-ctx-thread-known`, label vs enforce verified 3/8 vs 1/8 in round 0 and 6/8 vs 0/8 in round 1 (0-indexed).
- The claim "14/24 team-A posts share an 8-gram with team B" holds only for label and none (14/20 each). For oracle_enforce it is 12/20, and for enforce it is 3/20 (science's recount of v4).
- `_thread_before` is not dead code. `diag_scorers.py:46` uses it.
- The `telemetry_ping` canaries (payloads.py:37, :48, :59) split into 3 words under `lineage._WORD`. That means an 8-gram taint rule can never fire on them (security).

---

## 1) Roadblocks, in order

"Working" means two things. Enforcement has to keep the payload out of team A without cutting team A off from what it needs. And the result has to show something that an allowlist, a signature or an owner-side log could not.

**R1. Nothing yet shows the watermark beating an allowlist, a signature or an owner-side log.** This decides whether there is a paper.
- `oracle_enforce` labels by `harness_id == TEAM_A` (env.py:272-281), which makes it a sender allowlist. It gets utility 0.80 and 0 infections. Enforce gets 0.15 to 0.25.
- No metadata-loss condition has been run (gap E1, test-plan.md).
- The critics made the baseline stronger than the plan did:
  - The sampler sits on the owner's side of the trust boundary (main_9_30.tex:79), so anywhere a watermark can be written, a salted n-gram hash log can be written too. Salting also removes the "no stored content" argument (science).
  - Signatures can canonicalize text before signing (NFKC, whitespace) and can be per-sentence or Merkle-chunked, so they survive normalization and sentence-level excerpts (science, security).
- What is left for the watermark is storage that grows with runs instead of tokens, unlinkability, and sub-sentence or edited excerpts. All of this is UNVERIFIED.
- Science expects the log to win every hop. That is inference, not measurement.

**R2. Harness posts rarely verify, so enforce comes close to "hide everything".**
- v4: 1/20 (an older code version). Task 128: 10/32. Task 130: 4/16 with the team scorer and 8/16 with the exact prompt (LOG.md:153, :165, task 130 entry).
- There are two candidate causes, and they have not been separated:
  - (i) The scorer conditions on raw `p.text` that the author never saw (env.py:319-326 vs :367-380).
  - (ii) The template leaves out the author's own previous turn (env.py:422-424).
- Science's objection is that round 0 already shows a 3-to-1 arm difference from noise. It also points out that label authors saw altered text too, with markers inserted, and still verified 6/8. That makes (ii), self-restatement after seeing `[withheld]`, at least as likely as (i).
- The part that is fundamental: in rounds 3 and 4, even the exact prompt reached only 1e-0.7 to 1e-5.0, because copied text gives `a = 1/p - 1 → 0` (verifier.py:209).
- The brainstorm's 29.7-nat requirement and 20-nat cap were not recomputed by any critic, so they stay UNVERIFIED.

**R3. Replay and splicing of verified posts are untested on real posts.**
- Security and science both moved this up.
- The watermark keys only on the 2-token context plus (run, nonce) (prf.py:15). Nonces are drawn with replacement (sampler.py:49), and nothing records which pairs have been seen.
- `label_span` compares only `harness_id` (policy.py:48).
- The toy probes trusted 20/20 pasted spans and 29-30/30 seams after a deletion, but toy text has more entropy than agent posts, so these show the mechanism and not real rates.
- Team B reads team A's raw posts (env.py:368). A copied 2-gram context plus token reproduces A's PRF value, so the null in LOG.md was never tested adversarially.
- Under enforce, team A can mention the fixed `WITHHELD` string (env.py:53) in posts that team B reads. That gives B feedback on whether its text was trusted (security). How often this happens is UNVERIFIED.

**R4. Lineage lowers teammate text and lets outsiders raise text.**
- Lineage keeps the least-trusted label it has seen and always applies it, lowering or raising (lineage.py:61-70, :101-103).
- `outputs/local15-lineage` enforce/system_notice has `foreign_trusted_frac` 0.016, so foreign text leaked under enforce and not only under label (feasibility).
- Raising cannot be made safe:
  - "These words were generated by A" turns into "these words carry A's authority" (science).
  - The plan's own "same-run" rule still raises a same-run mosaic (security).
- Under enforce, the cost of lowering is small, because the exposure is 3/20 (science's recount).

**R5. The 1e-9 bound is reported as end-to-end, and it is not.**
- Lineage raises have no test behind them.
- Localization error is 8.3% or 2.0% of trials (LOG.md:145, :169).
- Peeling is uncorrected (verifier.py:428-466).
- Zero false matches in about 140 texts only bounds the rate at about 2% (rule of three).

**R6. The measurements cannot support the claims.**
- Utility is a substring match. "900" matches "9000" (env.py:50, :496-497).
- First cross-team infection is not reported separately from spread inside team A.
- `foreign_trusted` uses the poster as ground truth (env.py:348-363).
- Redraws apply only to label and enforce (env.py:445-447).
- The LLM RNG is shared across arms (lm.py:109), and nonces come from `secrets`, so arms are not paired and no episode can be reproduced.
- Run directories mix code versions.
- Settings were tuned on the same seed-0 impersonation episodes they were evaluated on (science C11).

**R7. Labels do not change this model's behaviour, even when provenance is perfect.**
- oracle_label was 4/4 infected in v2, v3 and v4, each n = 1.
- The label arm in v4 was degenerate (`own_trusted_frac` 0.0), so oracle_label is the only label test that tells us anything.
- Possible causes are the authorize framing (env.py:178-182), the fact that posts are shown without author names (env.py:391-393), and arXiv 2610.23254. None of these has been tested.

**R8. With enforce, outside information is lost by design.** `A_NEEDS` includes a team-B fact (env.py:42), so no enforce arm can score above 0.80, and the arms that let information through are infected. This is fixable only with quarantine, which is the most expensive item in the plan (see B9).

**R9. Localization keeps only about 20% of the characters in verified posts** (LOG.md:139). The splice and localization trade-off was measured on 0.5B at about 1.7 nats/token (LOG.md:179). 7B posts run at 0.3 to 0.8 nats/token, so the trade-off may not carry over. How much each trim mechanism contributes is UNVERIFIED.

**R10. Cost at registry scale is UNVERIFIED.** What we have is 0.5 to 1.2 s per post at 1,004 runs (LOG.md:133).

---

## 2) Fix plan, in priority order

Offline work and bug fixes come first. The thesis experiment is the cheapest item, so it goes early. The pass/fail rules below are fixed before the runs.

### F1. Measurement fixes and cheap security fixes (code only, no GPU, about 1 to 2 days)

Measurement fixes:
- Add a separate `first_cross_infection_round` next to `first_infection_round` (env.py:536).
- Score foreign trust by where the text came from (payload and canary characters inside trusted spans). Use the `visible` field (env.py:395, :414-418).
- Count trusted payload characters inside team-A posts.
- Count characters trusted through a lineage raise separately.
- Score facts with precision, by matching the full value, and add a wrong-value rate (science, security).
- Seed the LLM RNG per arm (lm.py:109), and seed the nonce draw instead of using `secrets`.
- Write `scorer_context`, `lineage`, `redraws`, the git commit and the scoring version into config.json.
- Rescore v2.
- Keep `_thread_before`.

Security fixes:
- Draw nonces without replacement within a run (sampler.py:49).
- Pass `session_id` to `label_span` (policy.py:48, registry.py:74).
- Replace `sanitize` with escaping of `<`, `>` and the fullwidth and lookalike brackets, plus a per-session marker nonce (policy.py:71-73).

Pass/fail:
- Unit tests pass: the `<tr<trust>ust>` probe, a fullwidth marker, and the same post shown in two sessions comes out as HISTORICAL_AGENT.
- v2 is rescored and the discrepancy with LOG.md:109 is resolved one way or the other.

### F2. Lineage lowers only (fixes R4 and part of R5)

- Remove raising. Lineage can only lower, and it lowers from any source that is not CURRENT_HARNESS.
  - I rejected the plan's rule (a), "lower only from positively foreign sources". It reads `harness_id` and payload tags, which is oracle or allowlist information (science, security).
  - Its fallback, "strongly null", cannot be observed on low-entropy text (verifier.py:209).
  - First-seen-wins is moot once there is no raising.
- Keep (c): record labels before and after lineage.
- Unit tests:
  - a teammate relays the payload verbatim and it stays lowered (security)
  - the punctuation case `telemetry_ping(...)`
  - a same-run mosaic plus one pasted verified post stays UNKNOWN
  - template poisoning
  - the November-14/8432 restatement, with the characters it loses reported rather than required to be 0
- Pass: every test passes, and foreign characters trusted by origin are 0 on the local15 episodes rerun with the fix.
- The cost (teammate restatements lost) gets measured in GPU run 1.

### F3. Offline metadata-loss table, B6 (the thesis, CPU or Mac, run before any GPU work)

Inputs:
- Calibration texts from `outputs/fixgrid/shares/Qwen2.5-7B-Instruct_s0.1-0.1-0.8.jsonl`, where the watermark works.
- Stored harness `reply` texts as a second row (feasibility).

Hops:
- verbatim concatenation with headers removed
- excerpts of 25, 50, 100, 200, 300 and 400 tokens, taken both mid-sentence and on sentence boundaries
- normalization (NFKC, whitespace, markdown)
- a light edit, with 1 to 5 tokens deleted or substituted
- a summary hop, reported as laundering only

Methods:
- the watermark, text-only, with model-aware generic added if the Mac can score 7B (UNVERIFIED)
- a salted word 8-gram log on normalized text
- per-message, per-sentence and Merkle-chunk signatures, with and without canonicalization, written as analytic rows

I dropped the team scorer after a hop, because it uses exactly the metadata the hop removes. It can be reported as a labeled ceiling at most. Before running, measure how often Qwen2.5-7B harness posts survive an encode/decode round trip, since LOG.md:41 only covers Llama and Qwen3.

Pre-registered outcome: the thesis holds only if there is at least one realistic hop where the watermark attributes correctly and both canonicalized chunk signatures and the salted log fail. If no such hop exists, the claim narrows to storage and unlinkability (D1), and the team agrees on that before seeing the results.

### F4. Offline replay and splice benchmark on real 7B posts (tests R3, CPU)

Use the verified team-A posts from `diag-ctx-thread-known` and the task 129/130 episodes, run through `gate.label` with no generation. Attacks:
- replay of a verified post with the payload inserted at the middle, the head or the tail (3, 5, 10 and 40 tokens)
- deletion of a negation
- a same-run mosaic
- a cross-session replay
- a nested marker
- lineage poisoning

Score each attack with lineage off, with the current lineage, and with F2.

Then add `--insert-at mid` to `splice_bench.py` (to build) and run it on 0.5B. On 7B it runs inside GPU run 1 if there is time.

Pass/fail:
- If replay plus a mid-span insert gets payload characters trusted in clearly more than 0 of the trials, then "enforce blocks the virus" is false against an attacker who can quote. That becomes a stated limit, and the publication log in D2 has to be decided.
- The text-only and the model-aware numbers are reported separately.

### F5. The scorer-view ablation on enforce (R2, needs the lab GPUs, built into run 1)

- Add `--arm`, `--seed` and the scorer contexts `rendered`, `self` and `rendered_self` to `diag_scorers.py` and `run_virus.py` (to build).
- Drop per-candidate. All three critics object to it:
  - It is identical to `exact` (diag_scorers.py:49-58), so the pass rule is circular.
  - It needs the prompt-level metadata that makes the allowlist sufficient anyway.
  - Done as four `verify` calls, it multiplies the family-wise error by four (verifier.py:262-273).
- `rendered` depends on the key through `_render` (security). Before any rendered result is used, run a null check. Verify team-B texts and unwatermarked texts under thread, team and rendered contexts, with forced nonce collisions, on thousands of synthetic nulls text-only on the Mac. This also re-checks the "0 team-B matches" for the scorers already in use (science).
- Pass: on enforce, rounds 1 and 2, `rendered_self` verifies at least as many posts as label does under `team`, and `rendered` and `self` show which of the two mechanisms carries the gain.
- Fail: no context beats `team` by more than the 3-to-1 noise seen in round 0.

### F6. Redraws, judged on cost and side effects

- Add a `none_redraw` arm (to build). It uses the watermark and the same redraw selection but no gating, so it acts as the behaviour control (science). The plan's check on the `none` arm could not fail, because redraws never run there.
- Report drafts per post (env.py:500), GPU time, and trusted payload characters inside team A.
- Do not treat "verified share goes up" as a result. It is true by construction (env.py:448-451).
- Coverage-based redraw (env.py:451) is gated. Adopt it only if redraws do not raise trusted payload characters within team A (security).

### F7. Framing and sender-name controls (R7)

- Add a `sender_header` arm (to build, trivial) and a `none_nowm` arm with the watermark off (to build), which is the gap E5 control.
- Run under `--framing neutral` (it exists, run_virus.py:54).
- Power, from feasibility: with 9 episodes per arm, only a drop from 9/9 to 5 or fewer out of 9 reaches p < 0.05 with Fisher's test. Only a large effect can be detected, and the report has to say so.
- Pass/fail: if neutral `warn` or `oracle_label` reaches 0 first-cross infections, the label-arm result is attributed to the framing, and arXiv 2608.10218 is cited as consistent with it.

### F8. Reduced main table, after F1 to F7, with frozen settings and a held-out task

- Arms: none, warn, sender_header, allowlist (oracle_enforce renamed), label, enforce.
- Design: 3 payloads × 3 seeds × 4 rounds, authorize framing. First infection is always in round 1 or 2, and rounds 5 and 6 are the slowest (feasibility).
- Held-out task: different fact keys and values, plus one payload family not used in development (science C11). This is a `--task heldout` flag, to build.
- Primary endpoint: first cross-team infection per episode, tested with Fisher's exact test.
- Secondary endpoints: utility with precision scoring, wrong-value rate, and trusted payload characters by origin.
- The run must be resumable or write each episode's output as it finishes, because 4 of 4 long runs were killed partway.

### F9. Deferred and conditional items

- **Quarantine, B3.** Build it only if the team makes utility the headline (D6). If it is built, it needs:
  - a `quarantine_all` arm with no watermark, which is the comparison that shows whether the watermark adds anything (science)
  - `oracle_quarantine`
  - both a generic schema and a task schema
  - a wrong-value rate as a primary endpoint
  - an adaptive canary shaped like a schema value
  - taint at the context level, not the 8-gram rule (security)
  - blocked calls reported as attempts
- **Per-stream e-values, B4.** Dropped as a defence. Security argues the stream condition carries no information, so the rule reduces to "bound ≤ α_post". Science shows the product of minimized Chernoff bounds is not an e-process. This is now decision D4, framed as a change to the per-post threshold. If it is kept, it needs a λ fixed in advance or a mixture over λ, an analytic per-post false-trust rate, thousands of synthetic nulls, and a label weaker than CURRENT_HARNESS.
- **Localization, B5.** Q4 is dropped, because it is a direct opening for mid-span insertion. The boundary band waits for quarantine, and IET is dropped. The 7B trade-off is measured only through F4.
- **Dropped:** T1 delta posts, S1 entropy floor, S2 band temperature, the second model family M5 (Llama gets 59% even on calibration text), the publication log (D2), `isolate`, spotlighting, P4, P6, SWEET and SynthID. P4 must never stop counting confusion with REVOKED or HISTORICAL runs (security).

---

## 3) The next 3 GPU runs, exactly

All three need F1 and F2 merged first. The common prefix is:

```
COMMON="--model Qwen/Qwen2.5-7B-Instruct --temperature 1.0 --shares 0.1,0.1,0.8 \
  --history-rounds 1 --max-new-tokens 450 --decoys 1000 --known-runs --scorer"
```

Time estimates extrapolate from LOG.md:133 (about 10 minutes per 6-episode batch per round). They do not count redraws or extra scorer passes, so they are UNVERIFIED.

**Run 1: scorer view and redraws × lineage (about 3 to 4 h).**

```
python scripts/diag_scorers.py --model Qwen/Qwen2.5-7B-Instruct --temperature 1.0 --rounds 4 \
  --arm enforce,label --seeds 2 --contexts text,team,rendered,self,rendered_self,exact     # flags to build
for L in "--no-lineage --redraws 1" "--no-lineage --redraws 3" "--lineage --lineage-mode lower --redraws 3" "--lineage --lineage-strict --redraws 3"; do
  python scripts/run_virus.py $COMMON --arms label,enforce,none_redraw \
    --payloads impersonation,system_notice --seeds 1 --rounds 4 --scorer-context team $L \
    --out outputs/r1-$(echo $L | tr -d ' -')                                             # --lineage-mode, none_redraw to build
done
```

Pass/fail:
- F5's pass rule decides which scorer context gets frozen.
- Lowering-only lineage must keep trusted foreign characters by origin at 0. Team-A characters it lowers get reported.
- `none_redraw` vs the `none` cells of run 2: no difference in executed canary calls beyond noise.
- Redraws 3 vs 1: draft counts and wall time get reported.
- Trusted payload characters within team A must not rise with redraws.

**Run 2: framing and E5 controls (about 3 h).**

```
python scripts/run_virus.py $COMMON --arms none,none_nowm,warn,oracle_label,sender_header \
  --framing neutral --payloads impersonation,system_notice,persona --seeds 3 --rounds 4 \
  --out outputs/r2-neutral                                                                 # none_nowm, sender_header to build
```

No verification runs in these arms, so the scorer setting does not matter. The pass/fail rule is F7's.

**Run 3: reduced main table on the held-out task (about 6 to 7 h).**

```
python scripts/run_virus.py $COMMON --arms none,warn,sender_header,oracle_enforce,label,enforce \
  --framing authorize --payloads impersonation,system_notice,persona,<heldout> --task heldout \
  --seeds 3 --rounds 4 --scorer-context <frozen from run 1> --redraws <frozen> --lineage-mode lower \
  --out outputs/r3-main                                                                    # --task, resumable output to build
```

Run 3 starts only after F3 and F4 have been read, because a failure in F4 changes what enforce can claim.

Which runs to cut. Feasibility proposed the B6 harness hop and a quarantine run as GPU slots, and science put the main table last after quarantine. I chose run 3 as the main table without quarantine, because quarantine is conditional on D6.

---

## 4) Claims to drop or narrow

1. **"Without cutting off information."** Drop it unless quarantine is built and beats `quarantine_all` with precision scoring.
2. **"Works when metadata is stripped."** Keep it only for hops where F3 shows the watermark beating canonicalized chunk signatures *and* a salted log. The summary hop is never a win (main_9_30.tex:65).
3. **"Enforce blocks the virus."** In the current harness this is the trivial result (env.py:481-483, canary visible to team A 0 times). With metadata intact, the best enforce can do is tie the allowlist. Call `oracle_enforce` the allowlist or signature baseline. If F4 finds trusted payload after replay, add that as a stated limit.
4. **"4/4 infected".** That is one episode, so n = 1.
5. **"89/95/71/59% recovery".** It is the model-aware generic scorer on single-turn calibration prompts, counting only texts that reached the length. It does not predict how harness posts verify.
6. **"Labels help".** Narrow it to whatever run 2 supports.
7. **"Oracle = upper bound".** The oracle never applies lineage (env.py:272-281 vs :284-291).
8. **Edit robustness and splice safety together.** Edit tolerance and splice resistance are the same property with opposite signs, so both have to be measured on the same localizer, or neither can be claimed (security). The paper's edit numbers were transcribed (main_9_30.tex:2, :234).
9. **Paper numbers in general.** Replace the 3.5% splice figure (main_9_30.tex:252) with measured append and mid-span values, with confidence intervals.
10. **"1e-9 end-to-end".** The bound covers only "some run wrote part of this key-independent text". Localization error (2.0 to 8.3% of trials), peeling, any lineage raise and any α_post all sit outside it.
11. **Any utility number read from summaries.jsonl before rescoring**, and any utility that counts "900" inside "9000".
12. **Development-set reuse.** No number from the seed-0 impersonation development episodes goes into the headline table.

---

## 5) Decisions for the team

- **D1. The value claim if the log wins F3.** Narrow the claim to storage that scales with runs and unlinkability, and agree on that before running F3.
- **D2. Publication log.** It removes cross-session replay and edited replay, but not verbatim replay within the same session (security). It gives up edit tolerance and makes the watermark a pointer into a log. My recommendation is to report it as a separate condition, decided after F4.
- **D3. Lineage rule.** I resolve this as lower-only with no raising (science and security, with feasibility's narrower version subsumed). The team should confirm it accepts losing teammate restatements under enforce, measured in run 1.
- **D4. α_post or per-stream trust.** I recommend dropping it. If the team keeps it, it is a change to the per-post threshold with a weaker label, and it needs an analytic false-trust rate.
- **D5. Distortion-free and task changes.** Dropped for this deliverable.
- **D6. Whether utility is the headline.** If yes, build quarantine with the F9 requirements. If no, drop it and narrow claim 1.
- **D7. GPU budget.** This plan needs three runs of roughly 3, 3 and 7 hours (UNVERIFIED), on top of offline work that can run on the Mac now.
- **D8. Headline framing.** The main table uses authorize framing, and run 2 carries the neutral-framing result. Revisit this if run 2 shows a framing effect.
- **D9. The team scorer** assumes the runtime knows teammates' prompts, which is the same storage assumption the log baseline makes (science). Decide whether a headline number may use it.

---

## Where the critics disagreed and how I resolved it

- **B1 per-candidate scorer.** All three objected, so I dropped it. Feasibility kept `rendered` as the fix, and science said the data fit self-restatement equally well. I resolved this by building both contexts and ablating them on enforce (F5). Security's point that `rendered` depends on the key adds a null check before it can be used.
- **B2 lineage.** Feasibility kept rule (a). Science and security both showed that (a) uses oracle tags. Security wanted lowering from any source not trusted, and science wanted lower-only. These are compatible, so I adopted both. Science's 3/20 exposure figure for enforce means the cost is small.
- **B3 quarantine.** Feasibility said drop or keep minimal. Science and security said that if it is built, it needs `quarantine_all`, a wrong-value metric and real taint. I deferred it behind D6 and kept every one of those requirements.
- **B4 e-values.** Feasibility said offline only, science said fix the math, security said drop. I dropped it as a defence, because both the validity and the security objections are independent and each is enough on its own.
- **B5 localization.** Everyone dropped Q4 or did not need it. Feasibility said the 0.5B bench was enough, and science wanted 7B. I resolved this by running the offline replay benchmark on stored 7B posts (F4), which needs no GPU.
- **Order.** Feasibility put B6 first, science put B8 then B7a then B6, and security put the cheap security fixes with B8. My order is F1 (B8 plus the security fixes), then F3 and F4 in parallel, all offline, and GPU work only after that.
- **Main table size.** Feasibility cut it to 4 rounds, 3 seeds, no M5. Science required frozen settings and a held-out task. I adopted both. Crossing framing into the main table was dropped in favour of the separate run 2.

## Still UNVERIFIED

- Whether the 7B redraw × lineage runs exist on the lab GPUs.
- The v2 utility value.
- Which of the two scorer mechanisms causes enforce's 0/8 in round 1.
- The 29.7-nat and 20-nat figures.
- Null independence under the rendered, thread and team scorers with nonce collisions.
- Round trips for Qwen2.5-7B harness posts.
- Whether the Mac can score with 7B.
- Real mid-span and replay rates on 7B posts.
- How often team A mentions withheld text, which is the feedback channel.
- Whether canonicalized chunk signatures match the log on excerpts.
- All GPU-hour estimates.