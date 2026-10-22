# PPW across model families: prior work, fixes and open gaps

This report pulls together five survey passes run on 2026-10-21. They covered low-entropy watermarking, multi-bit and identity watermarks, agent provenance, evidence-per-token theory, and an audit of our code, log and draft. The compare stage failed and the novelty-checking stage returned no verdicts, so I did the ranking in section C and the verdicts in section D myself. For D, I re-read the closest papers directly (arXiv 2603.17445, 2506.15975, 2607.05353, 2410.02890, 2403.04808, 2410.02099, 2609.15657 and 2410.03600) and ran three web searches. Anything marked (inference) is my own reasoning and not a claim from a source.

Some numbers in section C come from a synthetic simulation that the compare stage left behind before it failed. It runs our real `WatermarkSampler` and `Verifier` on a synthetic Zipf-mixture token source. The vocabulary is 32,003 tokens, and a share of near-deterministic positions is tuned to hit a target mean entropy. Scorer mismatch is faked as log-normal noise on p̂ with σ = 0.7. Each cell is 40 trials, so any rate has a 95% interval of roughly ±0.15. Two seeds of the same cell already differ by that much (0.53 in `log_063.txt` against 0.30 in `log2_063.txt`). The script and logs are in `/private/tmp/claude-501/-Users-aniruddhanramesh--superset-worktrees-senior-design-design-docs/003d06ef-b85d-493f-80a3-7cc18dac9edf/scratchpad/fixsim/` (`fixsim.py`, `fixsim2.py`, `log_*.txt`, `log2_*.txt`). That is a temp directory, so copy it into the repo if you want to keep it. Read those numbers as direction, not measurement.

Four things in our own records need fixing before anyone quotes them.

First, the task text says the pilot shortfall is still under investigation, with copying as the suspect. But `LOG.md:83` already found that post length was the main cause. I recounted the local `outputs/diag-verify/events.jsonl`, which ran 3 rounds per its `config.json`, and got 16 team-A label rows, not 20. Five posts are under 200 tokens (135 to 191) and none of them verified. Eleven are between 221 and 327 tokens, and 7 of those verified, keeping between 0.24 and 0.95 of the owner's text. The log says 6, 14, 9 and 60 to 95%. The direction holds, but the counts should be corrected or explained.

Second, `scripts/calibrate.py` has only 20 prompts and indexes them with `i % len(PROMPTS)` (`calibrate.py:25-46`, `:97`). So every "40 prompts" run in the log is really 20 prompts used twice. Fewer texts also reach 300 tokens, for example 22 in `outputs/calibrate/Qwen2.5-0.5B-Instruct.jsonl`.

Third, `LOG.md:33` says Llama-3.1-8B text-only recovered 0 texts "at every length from 50 to 300 tokens, and only 3% at 300", which contradicts itself.

Fourth, the evidence survey calls arXiv 2410.02890 "Universally optimal watermarking schemes". Its real title is "Theoretically Grounded Framework for LLM Watermarking: A Distribution-Adaptive Approach" (He, Liu, Wang, Mao, Bu). It is the DAWA paper that the low-entropy survey also cites.

## A. Has this been done before

No, as far as I can find nobody has built or published the whole system. In particular, I found no prior work that checks a keyed in-text statistical watermark when the text is read and uses the result to decide what an agent may treat as instructions. That said, PPW is a new combination of published parts rather than a new primitive, and one prior paper comes very close to our contribution sentence.

The closest work overall is Implicit Execution Tracing (IET; Nian et al., arXiv 2603.17445). Its current title is "When Only the Final Text Survives: Implicit Execution Tracing for Multi-Agent Auditing", and v5 is from August 2026. IET embeds key-based statistical signals into each agent's text as it is generated and keeps a registry of agent keys. From the final multi-agent output it recovers which agent wrote each segment and where the segments change, with no logs needed. It builds on the Waterfall framework of Lau et al. with κ = 0.8. It finds boundaries with a 64-token sliding window, a 16-token step and CUSUM-style smoothing. The current HTML version reports IoU of 0.814 to 0.843 and token accuracy of 0.818 to 0.867 across nine settings, with Llama-3.1-8B-Instruct as the generator. The agent-provenance survey quoted different numbers (κ = 2.0, IoU 0.929 to 0.939), which I think come from an earlier version, so cite the version you read.

IET differs from us in three ways that matter. It is an offline audit tool and says nothing about runtime gating, authorization or prompt injection, and it puts "adversarial suppression or forgery of provenance signals" outside its scope. I could find no statistical error control in it, only a sensitivity threshold τ with no value given. And it attributes text to agents from a known key set, not to a hidden run identity searched among 1e5 × 256 hypotheses. Our own prior-art page already calls IET "our contribution sentence, published six months earlier" (`provenance-prior-art.html`), and the draft still does not cite it.

The closest work to our slot multiplexing is Fu and Russell, "Multi-use LLM Watermarking and the False Detection Problem" (arXiv 2506.15975). A hash of the previous h tokens sends each position either to a detection watermark or to an identification watermark (d_i = 1 when h_i mod 100 < 100·r_d). Their sampling backbone is Fernandez et al.'s extension of Aaronson, which they call "essentially a Gumbel-Max trick". Their motivation matches ours for exclusive slots: reusing the identity embedding for detection inflates false positives as the number of users grows. They set thresholds by grid search on a 500-sample development set, and their best method has a false-positive rate of 0.092 with up to 1,000 keys on Guanaco-7b with Alpaca prompts. That is nowhere near our operating point. We add an organization layer, a nonce-masked private codeword and analytic bounds.

The closest work to our general / org / private access structure is HeRo, "Selective Disclosure Watermarking for Large Language Models" (Chen, Li, Xie, Long, arXiv 2607.05353, ICML 2026). It uses Gumbel-Max sampling and nests vocabulary partitions so that a verifier holding keys for levels 1 to k "cannot decode m^(ℓ) beyond random guessing" for deeper levels (Theorem 4.2). It claims that "no existing LLM watermarking method provides role-based partial verification of embedded metadata". HeRo gets this by nested routing on every token, where we use exclusive position slots. It gives no false-attribution bound and no span localization. It reports bit accuracy of 0.975, 0.925, 0.873 and 0.833 for 12, 24, 36 and 48 bits at 200 tokens on Llama2-7B and C4 (HeRo2(2,2)), plus empirical TPR at false-positive rates between 1e-2 and 5e-4.

The other parts are published too.

- Identifying the source among many users at a tiny false-positive rate, with exact Gamma tails and scoring only unique contexts, is Three Bricks (Fernandez et al., arXiv 2308.00113).
- Scanning windows at several scales under a union bound is GCD (Zhao et al., arXiv 2410.03600).
- XOR masks over codeword bits appear in BiMark (arXiv 2506.21602) and BREW (arXiv 2605.00348).
- Fresh randomness per response for unlinkability is the pseudorandom-code idea of Christ and Gunn (arXiv 2402.09370).
- A likelihood-ratio detector that uses model logits on low-entropy text is BRWD (Huang et al., ACL Findings 2025, https://aclanthology.org/2025.findings-acl.739.pdf).

What I did not find anywhere is any of these three things:

- online gating driven by an in-text watermark
- exact identity recovery on real LLM text under a stated 1e-9 bound over about 2.6e7 hypotheses
- three exclusive layers held by different parties

Section D narrows each of these.

On the agent-security side, every online defense I found decides trust from metadata or interpreter state rather than from a signal in the text. The numbers below are as reported by the agent-provenance survey.

- Prompt Infection (arXiv 2410.07283) adds a plaintext "[AGENT NAME]:" tag. Tagging alone cut attack success by "only 5%", and marking plus tagging reached 0%.
- FATH (arXiv 2410.21492) puts HMAC tags in the prompt.
- arXiv 2609.22949 uses Ed25519 message signing.
- CaMeL (arXiv 2503.18813), FIDES (arXiv 2505.23643) and multi-CaMeL (arXiv 2610.05640) track trust in metadata. Multi-CaMeL reports attack success falling from 12.9% to 0.0%.

Mind Viruses (Papadopoulos et al., arXiv 2608.10218) describes no provenance defense in its visible text, and finds that a brief system-prompt warning gives "near-total immunity" (`LOG.md:45`, `main_9_30.tex:65`). The draft cites none of this and none of the watermarking literature. It has two citations and points at `main_9_29.bib`, which does not exist in the paper folder (project-state audit).

## B. Where prior methods beat ours and where ours is ahead

Most numbers in the literature are for plain yes/no detection at a 1% false-positive rate. That needs ln 100 = 4.6 nats of evidence. Our acceptance needs ln(2 × 1e5 × 256 / 1e-9) = 38.5 nats per decision (evidence survey, `verifier.py:244` and `:288-301`). It breaks down as follows.

- 20.7 nats pay for the 1e-9 level.
- 11.5 nats pay for the 1e5 registry floor.
- 5.5 nats pay for the 256 nonces.
- 0.7 nats pay for the scan factor.

Three Bricks' hardest identification setting, 1e-6 with 1e4 users, needs 23.0 nats. So at equal evidence per token we need about 1.7 times the tokens of that setting, and about 8 times the tokens of a 1% detector (inference, since evidence grows roughly linearly with length). Read every comparison below with that gap in mind.

Prior work clearly beats us on raw power at its own operating points.

- WaterMax (Giboulot and Furon, arXiv 2403.04808) reports detection "close to 1" at a false-positive rate of 1e-6 on Llama-3-8B-Instruct at 256 tokens. It says it is "the only scheme that consistently attains almost perfect detectability", including on Llama-2-7b-chat, its lowest-entropy model. It gets there by spending compute: with (N, n, b) = (16, 10, 6) it runs 160 chunk generations per text. Its Appendix H says it is not strictly distortion-free for n > 2.
- Our nearest models fall far short of that. Llama-3.1-8B at T = 1 recovers 0% at 200 tokens and 38% at 300 (`LOG.md:41`). Mistral-7B-v0.3 recovers 12% and 43% (`LOG.md:61`).
- Bahri and Wieting's black-box multi-candidate watermark (arXiv 2410.02099) gets AUC 97.7 and pAUC 90.0 up to a 1% false-positive rate on Mistral-7B-Instruct. It has an exact null distribution and a distortion-free theorem, and uses m = 1024 draws per step.
- On code and math, BRWD with the true prompt reaches 63.87% TPR at 1% FPR on HumanEval (StarCoder2-7B, KGW injection) and 91.00% on GSM8K (DeepSeekMath-7B). The KGW z-test gets 10.92% and 7.13% (BRWD Tables 1 and 2).

None of these runs at 1e-9 with an identity search. They beat us on power where they operate, not where we operate.

Multi-bit papers also report better payload recovery, but under much weaker error control. At 200 tokens:

- RSBH (arXiv 2401.16820) reports 94.0% to 98.8% exact match for 12 to 32 bits.
- BREW (arXiv 2605.00348) reports 0.990 exact match.
- WeaveMark (arXiv 2609.02177) reports 89.8% for 32 bits.
- HeRo reports 0.833 bit accuracy at 48 bits.

Our exact-run recovery (a 32-bit run plus an 8-bit nonce) at 200 tokens is 90% on Qwen2.5-0.5B, 60% on Qwen2.5-1.5B and 71% on Qwen2.5-7B at T = 1.3 (`LOG.md:23`, `:41`, `:55`).

The comparison is not fair to us (multi-bit survey, HeRo Table 1). RSBH's default uses δ = 6 with greedy decoding, and BREW's reproduction of it found false-positive rates above 0.9. BREW and WeaveMark operate at false-positive rates of 0.01 to 0.02, and HeRo reports no bound at all. None of these numbers should sit in the same table as ours without a footnote on the threshold.

Instruction tuning hurts these methods too. MPAC drops from 0.986 to 0.922 bit accuracy at 8 bits going from LLaMA-2-7b to its chat model (arXiv 2308.00221). Kuditipudi et al. found only about 25% of Alpaca-7B responses detectable at p ≤ 0.01, with a median length of about 100 tokens (arXiv 2307.15593).

On localization and robustness we are behind, or have not tested at all. IET's IoU of 0.814 to 0.843 and GCD with AOL's IoU above 0.55 (arXiv 2410.03600) are not directly comparable to our "owner kept" share, meaning the fraction of the owner's tokens we still label as trusted. But our owner retention is weak by any measure. In the test where 20 foreign tokens are spliced onto 150 owner tokens, we keep 59% of owner tokens on Qwen2.5-0.5B and 23% on Qwen2.5-7B at T = 1.3 (`LOG.md:23`, `:55`). The paper reports 93% (`main_9_30.tex:252`). Part of the gap comes from the HMM issue described in step C6.

On edits, the paper's real word-edit experiment drops 200-token recovery from 0.92 to 0.79 at 5% edits and 0.61 at 10% (`main_9_30.tex:234`). Those results were copied over from earlier work, not rerun by us. The agent-provenance survey reports that OpenAI's production text watermark detects about 80% of 200-token passages and 95% of 400-token passages at a 1% false-positive rate. Its detection falls from 92% to 66% under 10% synonym replacement (https://openai.com/index/eu-text-provenance/, which returned HTTP 403 when I tried to reopen it). We have run no paraphrase or summary test at all.

Where we are ahead is error control, and that difference is real.

- Across every run so far there are zero private false matches and zero wrong-run matches (`LOG.md:41`, `:55`, `:61`, `:67`).
- In the diagnostic harness run, every team-B post had a best false-match bound of about 1 (`outputs/diag-verify/events.jsonl`).
- The bound is analytic and stays valid when the scorer is wrong, because p̂ never depends on the key being tested (`main_9_30.tex:135`).

For contrast, Fu and Russell's best method has an empirical false-positive rate of 0.092. BREW measured MPAC at a false-positive rate of about 0.5 under 10% synonym substitution. WaterSeeker's per-window target of 1e-6 became a document-level rate of 0.0054 on 10k-token texts (arXiv 2409.05112).

The only like-for-like outside anchor is Three Bricks Table III. It identifies the source among 1e4 users at a false-positive rate of 1e-6 with accuracy 0.46 (Aaronson), on Guanaco-7b texts of 4 to 252 tokens, 149 on average. At a level 15.5 nats stricter, we get 79% at 150 tokens on Qwen2.5-0.5B (`LOG.md:23`). The model and entropy differ, so this only hints at an advantage (inference).

Two smaller advantages are worth stating.

The first is the within-owner confusion bound of 1e-6 (`main_9_30.tex:151`). The multi-bit papers I saw report bit accuracy or exact match without bounding which of the owner's own records was meant.

The second is that our model-aware statistic is already the Neyman-Pearson log-likelihood ratio, the most powerful test, whenever p̂ = p. The evidence survey derived this from `verifier.py` (`lr_tail` and `_private_scores`). So on the detection side there is little to gain by inventing a new statistic.

The evidence survey also derived two formulas. The expected evidence per watermarked private slot is KL_t = H(p_t) − (1 − Σ p²) nats, which is at most H. The tokens needed for 50% recovery are about 38.5 / (0.46 × mean KL). Our measured 50% points sit about 1.3 to 1.5 times above a Zipf-shaped oracle, and a scorer log-noise of σ ≈ 0.5 to 1.0 reproduces that gap. The measured points are:

- Llama-3.1-8B: about 320 tokens, against 234 for the oracle
- Ministral: about 260, against 199
- Phi-3.5: about 230, against 175
- Qwen2.5-3B: about 205, against 133
- Qwen2.5-1.5B: about 180, against 122

Huang et al. (arXiv 2312.07930, Theorem 3.14) give a lower bound for any scheme of roughly ln(1/α)/h tokens. Under our slot allocation, no detector can then recover with fewer than about 38.5 / (0.46 × H̄) tokens. That is about 170 tokens for gemma-2-9b at 0.49 nats and 195 for Qwen3-8B at 0.43 (inference). For the lowest-entropy models, only changes at generation time or to the error budget can help.

## C. Ranked plan to get reasonable performance across model families

There is one shared setup before the steps. First, add 20 more prompts to `PROMPTS` in `calibrate.py`, so that `--n 40` really means 40 distinct prompts. Then rerun a baseline with the flags every step uses. The sweep files in `outputs/sweep/` on the GPU box used `--n 20 --decoys 200 --lengths 100,150,200,300` and a 300-token cap (`scripts/sweep.sh`), so they are not a fair baseline.

The baseline command is `PYTHONPATH=src python scripts/calibrate.py --model MODEL --n 40 --batch 10 --decoys 1000 --max-new-tokens 450 --lengths 100,200,300,400 --out outputs/fix-base`. Run it at T = 1 for these models:

- Qwen/Qwen2.5-7B-Instruct
- meta-llama/Llama-3.1-8B-Instruct
- mistralai/Mistral-7B-Instruct-v0.3
- mistralai/Ministral-8B-Instruct-2410
- google/gemma-2-9b-it
- microsoft/Phi-3.5-mini-instruct
- Qwen/Qwen3-8B

The 400-token length matters because the low-entropy models cross 50% somewhere between 300 and 400 tokens. Each step below changes one thing against this baseline.

### C1. Give the private layer more of the slots (cheap, hours, no code for the main variant)

The private layer gets half the positions today. Moving it to 0.8 should cut the tokens needed by roughly 37%, since evidence scales with the number of private slots (inference). The paper's own fallback, 60% private with a 4-bit nonce, raised Qwen2.5-0.5B recovery from 0.43 to 0.70 at 100 tokens and from 0.80 to 0.96 at 150 (`main_9_30.tex:212`). In the synthetic simulation with the current verifier, shares of 0.1 / 0.1 / 0.8 gave these gains (`log_063.txt` against `log_063_s80.txt`, `log_043.txt` against `log_043_s80.txt`):

- At 0.63 nats, 200 tokens and an exact scorer, recovery went from 0.68 to 0.95.
- At 0.63 nats, 300 tokens and a noisy scorer, it went from 0.53 to 0.90.
- At 0.43 nats, 300 tokens and a noisy scorer, it went from 0.03 to 0.35.

The private bounds (1e-9 and 1e-6) do not change, because they are computed over whatever private slots exist. The cost falls on the other two layers, which drop to 10% of slots each. General AI detection and the SAME_ORGANIZATION signal would then need about 2.5 times the tokens (inference). The paper's org recovery, which rises from 0.14 at 100 tokens to 1.00 at 400 (`main_9_30.tex:283-284`), would shift to longer texts to match. The gate only trusts CURRENT_HARNESS (`policy.py:28`), so trust decisions lose nothing, but SAME_ORGANIZATION labels will get rarer.

To run it, use the baseline command with `--shares 0.1,0.1,0.8 --out outputs/fix-shares`, and again with `--shares 0.2,0.2,0.6`. `calibrate.py` adds the shares to the file name automatically (`calibrate.py:75-76`). It does not record the org layer today, so add an `org` field next to `general` around `calibrate.py:126` to see what org loses.

The 4-bit nonce variant needs a small code change. `prf.NONCE_BITS` is a constant and `sampler.py:49` hard-codes `secrets.randbelow(256)`, although `keys.py` already loops over `2**prf.NONCE_BITS`. A 4-bit nonce saves ln 16 = 2.8 of the 38.5 nats. It also raises the chance that two messages share a nonce from 2^-8 to 2^-4. The paper already admits this is not cryptographic unlinkability (`main_9_30.tex:112`).

### C2. Score with the context the reader actually has (cheap, hours of code plus a GPU day)

Today the scorer conditions on the generic prefix "Write a message." (`lm.py:18`, `:139-174`). The evidence for scoring with the real context is strong.

- In the paper, scoring under the true prompt raised 100-token recovery from 0.43 to 0.56 (`main_9_30.tex:212`). It also raised the observed token's race-win rate from 84% to 99.4%, against 42% under the null (`main_9_30.tex:231`).
- BRWD saw much larger gaps on low-entropy text. HumanEval TPR at 1% FPR was 63.87% with the prompt and 29.82% without, and GSM8K was 91.00% against 27.29% (BRWD Tables 1 to 4, local copy at `brwd/b.txt` in the scratchpad).
- In the synthetic simulation, removing scorer noise raised 300-token recovery at 0.63 nats from 0.53 to 1.00, and at 0.43 nats from 0.03 to 0.60. It raised 100-token recovery at 1.15 nats from 0.28 to 0.57 (`log_063.txt`, `log_043.txt`, `log_115.txt`, base_noisy against base_oracle).

In `calibrate.py` the scorer is the generator itself at the same temperature. Scoring under the true conversation therefore gives p̂ = p up to numerics, so the run measures each model's ceiling directly.

The null stays valid as long as the scoring context is fixed independently of the tested key's randomness, and board text and prompts are. One caveat (inference): the board may hold owner-watermarked text that shares 2-token contexts with the post being verified. The uniforms at those contexts are then not independent of the scoring context. So first-occurrence deduplication should run over the whole thread the reader saw, not per message as it does now (`verifier.py:111-126`).

Be honest about realism too. Inside our harness, the runtime could rebuild the author's full prompt, but it could equally just log who wrote what, which is what the oracle arms do. The realistic case for a watermark is text read outside the harness that wrote it, where the reader only has the surrounding text. So the true gain sits between the generic and exact numbers.

To run it, add a `conversations` argument to `HFChatLM.token_probs` that renders the real conversation in place of `GENERIC_PROMPT`. Add `--scorer-context generic|true` to `calibrate.py`, then rerun the baseline grid with `--scorer-context true --out outputs/fix-scorer`.

In the harness, give the gate a scorer that conditions on the board as the reader saw it before the post. The scorer is built at `run_virus.py:71-72` and passed to `ContextGate` at `env.py:224-225`. Then run `PYTHONPATH=src python scripts/run_virus.py --model Qwen/Qwen2.5-7B-Instruct --temperature 1.3 --arms label,enforce --payloads impersonation --seeds 3 --rounds 4 --max-new-tokens 450 --out outputs/fix-scorer-board`. Compare the verified share and `best_false_match` per post with `outputs/diag-verify/`.

### C3. Pay for the search we actually run, and add a known-teammate path (cheap, hours)

The bound pays for max(registry size, 1e5) runs (`verifier.py:244`). That costs 11.5 nats even though our registries hold about 1,000 runs. Paying for the real size of about 1,040 brings the need per decision from 38.5 down to 33.9 nats, about 12% fewer tokens (inference).

A second idea goes further. Once a reader has verified k teammate runs in a session, it can first test only those k runs at 5e-10, then run the full search at 5e-10. By the union bound, the total stays at 1e-9. For k = 4, the first test needs 29.0 nats, about 25% fewer tokens than now (inference).

In the synthetic simulation, a 20-run registry with no 1e5 floor (8.5 nats less) gave these gains (`log_063.txt`, `log_115.txt`, lrhmm against lrhmm_small):

- At 0.63 nats, 200 tokens and an exact scorer, recovery went from 0.70 to 0.90.
- At 0.63 nats, 300 tokens and a noisy scorer, it went from 0.53 to 0.75.
- At 1.15 nats and 100 tokens, it went from 0.57 to 0.80.

The 1e-9 bound still holds, but it applies to the registry as it stands when verification runs, not to a fixed 1e5 floor. It has to be recomputed as the registry grows. `LOG.md:83` deliberately kept the floor, so this is a policy decision for you, not a free win. For the known-teammate path, the confusion bound must still be computed against the whole registry. `verifier.py:246-259` already does this, because it counts competitors over all run IDs. One more caveat (inference): the candidate set has to come from earlier verdicts, never from the post being tested.

The first part needs no code. Run the baseline with `--search-size 1000 --out outputs/fix-search` (the flag exists at `calibrate.py:58`). The second part needs these changes:

- Add a `candidates` argument to `Verifier.verify` and `_search`. It should limit which rows of `total` are searched, while the confusion bound still uses all rows.
- Expose `EpisodeConfig.search_size` (`env.py:110`) and add a `--known-runs` switch to `run_virus.py`.
- Have the episode pass in the runs already accepted for team A.

Then run the C2 harness command with `--known-runs` and compare the verified share by post length against `outputs/diag-verify/`.

### C4. Redraw until the message verifies (cheap code, real GPU cost)

The generator can run the reader's verifier on its own output. If the message fails, it regenerates with a fresh sampler and a fresh nonce, up to D tries. Recovery per message then becomes 1 − (1 − r)^D, at an expected cost of up to 1/r generations. In the synthetic simulation, 1, 2 and 4 tries gave these results (`log2_063.txt`, `log2_043.txt`):

- At 0.63 nats, 300 tokens and a noisy scorer: 0.30, 0.65 and 0.93.
- At 0.43 nats, 200 tokens and an exact scorer: 0.23, 0.42 and 0.72.
- At 0.43 nats, 300 tokens and a noisy scorer, combined with 0.8 shares and a small registry: 0.75, 0.95 and 1.00.

The idea of spending generations to manufacture evidence comes from WaterMax (arXiv 2403.04808) and Bahri and Wieting (arXiv 2410.02099).

False attribution does not change, because unwatermarked text never depends on the key, whatever the generator does. But the output is no longer distortion-free at the message level. Selection prefers drafts with more entropy at private slots, which can shift content and agent behavior. Lasso's study found that SynthID-Text sampling changed tool calls and raised compliance under injection. For gemma-3-27b, churn went from 6.0% to 23.5% (https://www.lasso.security/blog/the-provenance-tax-understanding-the-impact-of-llm-watermarking-on-ai-agent-behavior). So this needs a behavior check. The generator must also check the re-encoded text exactly as the reader will, with the same scorer view (`calibrate.py:104`).

To run it, add a `--redraws D` flag to `calibrate.py`. When a prompt fails, it should regenerate with a fresh `WatermarkSampler` until `ver.verify` accepts at the target length, and record the number of attempts. Run it with D = 1, 2 and 4 on the baseline grid. Then add the same loop to the author's turn in `env.py`. Run `run_virus.py` on the `none` arm with redraws on and off, and compare tool calls actually executed, relays, utility, and the mean entropy and non-ASCII share of posts.

### C5. Raise the clip B and fix it in advance (cheap, hours)

The model-aware statistic clips each term at B = 8 (`verifier.py:41`). In the synthetic simulation at 300 tokens with a noisy scorer, B = 3, 8, 12 and 20 gave these results (`log2_063.txt`, `log2_043.txt`):

- At 0.63 nats: 0.05, 0.30, 0.53 and 0.70.
- At 0.43 nats: 0.00, 0.05, 0.17 and 0.33.

With an exact scorer, B made little difference from 8 upward. Smaller B was worse everywhere, which contradicts the evidence survey's suggestion to try a smaller B for copied text.

The Chernoff bound accounts for B (`lr_tail`), so any B is valid if it is chosen before looking at the data. Trying several values per text costs a Bonferroni factor. The paper chose B = 8 to limit the effect of low-probability edited tokens (`main_9_30.tex:129`), so a larger B may cost edit robustness. We have no real-text edit test in the repo, because the paper's edit numbers were copied over from earlier work.

To run it, add `--clip-b` to `calibrate.py` to set the module constant `verifier_lib.CLIP_B`. Also add an `--edit-rate` option that randomly substitutes 5% or 10% of tokens before verification. Then run B in {8, 12, 20} at edit rates 0, 0.05 and 0.10 on Llama-3.1-8B, Mistral-7B and Qwen2.5-7B.

### C6. Use likelihood-ratio emissions in the localization HMM (cheap, hours)

The paper says the HMM uses private-slot likelihood ratios (`main_9_30.tex:174`). But the code passes the text-only scores to `_localize`, even in model-aware mode (`verifier.py:376-378`, `:444-450`). On low-entropy text, the winning token's text-only score barely separates from Exp(1), so the HMM marks too little. When it marks nothing, the accepted match is thrown away and the post is labeled UNKNOWN (`verifier.py:379-380`).

The simulation shows both effects (`log_063.txt`, `log_115.txt`, `log_043_s80.txt`).

- With text-only emissions, some accepted searches were dropped. At 0.43 nats, 0.8 shares, 200 tokens and an exact scorer, 0.65 of searches were accepted but only 0.55 recovered. LR emissions recovered all of them.
- With an exact scorer, owner retention rose from 0.27 to 0.89 at 0.63 nats and 300 tokens, and from 0.57 to 0.96 at 1.15 nats and 200 tokens.
- With a noisy scorer, owner retention rose only from 0.18 to 0.24.

Localization is not an authentication test, so the 1e-9 bound is unaffected. But the share of foreign tokens that inherit trust at a boundary can change, so it must be measured again.

To run it, port `ProbeVerifier._localize` from `fixsim.py` into `verifier.py`. It uses −log p̂ plus the LR term at the matched chunk as the emission. Then rerun the baseline grid and compare the splice rows that `calibrate.py:137-151` already writes against today's numbers. Today we keep 59% and 23% of owner tokens and trust 3.3% and 5.3% of foreign tokens (`LOG.md:23`, `:55`).

### C7. Implement the race-match and dual statistics (a few days)

The paper specifies a race-match statistic and a dual test with p_dual = min(1, 2 min(p_LR, p_match)) (`main_9_30.tex:137-148`). In replay, match reached 0.68 private recovery at 50 tokens where LR got 0.29 (`main_9_30.tex:202-205`). We never implemented it. That also means our comparisons with the paper's cross-model table (gemma-2-2b and Qwen3-4B, which used dual verification, `main_9_30.tex:297`) are not like for like.

I expect little gain on the lowest-entropy models (inference). The weight max(0, logit(0.9) − logit(p̂)) is zero whenever p̂ ≥ 0.9, so near-deterministic slots add nothing, and the gain should concentrate at short lengths. The dual test pays a factor of 2 and stays bounded. The match null needs the scorer's top-64 candidates, so `token_probs` has to return more than the observed token's probability. To run it, implement the statistic, add `--stat lr|match|dual`, and rerun the baseline grid.

### C8. Higher temperature with matched truncation, as a declared distortionary mode (cheap code, a GPU day)

Temperature works.

- Qwen2.5-7B went from 48% to 88% at 300 tokens when T went from 1 to 1.3 (`LOG.md:55`).
- Fernandez et al. report median −log10 p of 1.83, 3.81 and 8.15 at T = 0.8, 1.0 and 1.2 with top-p 0.95 (arXiv 2512.16904, Table 4).
- Three Bricks Table II shows TPR rising from 0.20 to 0.51 as θ goes from 0.8 to 1.1.

The risk is that the text degenerates. Llama-3.1-8B at 1.3 reached a mean entropy of 6.25 nats and a median of 7.4 (`LOG.md:61`). Our pilot posts at 1.3 had 2.1 to 2.7% non-ASCII characters under the label, enforce and oracle_enforce arms, against 0.3 to 0.6% under none and warn, and contained garbled tokens (project-state audit). The null is unaffected, but quality and behavior change, so the paper should label this mode as distortionary.

Top-p truncation is applied at generation (`lm.py:176-183`) but not in `token_probs`. So any top-p below 1 makes the scorer disagree with the sampler. To run it:

- Apply the same truncation inside `token_probs`, which already computes the full log-softmax.
- Run the baseline with `--temperature 1.15 --top-p 0.95` and with `--temperature 1.3 --top-p 0.95` on Llama-3.1-8B, Mistral-7B and gemma-2-9b.
- Run `scripts/diag_entropy.py` with the same flags (it already accepts both), and reject any setting whose median entropy jumps.

A temperature applied only at private slots would distort the text less. The sampler only sees probabilities today, though, so that needs a change to the sampler interface.

### C9. Chunk-level multi-draft selection in the style of WaterMax (research, weeks)

Here the generator samples n drafts per chunk and keeps the one with the best private-layer score. My own bound (inference) is that this adds at most ln n nats per chunk. The drafts are generated independently of the key, and only the chosen index depends on it, so the information about the key is at most the entropy of that index. When the drafts are sampled with the race and differ through the non-private positions, this adds to the race's own evidence.

For a 300-token post in 9 chunks with n = 4, the ceiling is 12.5 nats, about a third of what we need. Real gains are lower when drafts are correlated. WaterMax's own setting has a ceiling of 16 ln 10 = 36.8 nats, which is consistent with it reaching 1e-6 (13.8 nats) on low-entropy models. Bahri and Wieting found that a single flat watermark beats their nested multi-key variant, which argues for selecting on one combined private statistic.

False attribution does not change. The output is not distortion-free (WaterMax Appendix H), and the cost is n times the decoding, done in sequence across chunks. It needs batch rows that share a prefix in `HFChatLM`, so it is a research project. Compare it against C4 at equal compute before investing.

### C10. Accumulate evidence across a session's messages (research, weeks)

A teammate who posts six times produces about 1,800 tokens, which would put even gemma-2-9b and Qwen3-8B within reach (inference). The paper's session-scoped nonces reached 0.95 general, 0.65 org and 0.35 private detection on Qwen3-4B over about 891 tokens (`main_9_30.tex:294`). Ma's predictive likelihood ratios (arXiv 2609.15657) show how a test martingale with Ville's inequality keeps Type I control at any stopping time. The hard parts are that trust still has to be granted span by span, and that session nonces give up some unlinkability. This overlaps with gap E3.

### C11. Not recommended now: replacing the race with a tournament or HeavyWater

Our own tournament ablation reached only 0.03 and 0.04 private recovery on code and math at 500 tokens (`main_9_30.tex:387`). HeavyWater and SimplexWater (arXiv 2506.06409) show low-entropy gains only in figures. They use z-test p-values, which are not reliable at tails around 1e-17, and they use fresh randomness per token rather than context hashing. Nobody has compared either against a race read by a model-aware likelihood-ratio test, which already uses the model's distribution. I would treat this as a research question, not a fix.

If I had one week, this is the order I would use:

1. Run C1 and the first half of C3 first, because they need no code.
2. Patch C2, C5 and C6 together in a day.
3. Run C4.

My expectation (inference, from the simulation and the evidence table) is that C1 to C3 bring the models between 0.6 and 0.85 nats (Llama-3.1-8B, Ministral-8B, Mistral-7B, Phi-3.5) to at least 80% at 300 tokens. I expect gemma-2-9b and Qwen3-8B to stay below that unless C2 works well in practice or C4 is used.

## D. Novelty

The novelty-checking stage returned no verdicts, so this is my own adversarial pass. It is limited to the survey material, the eight papers I re-read and three searches. "Not found" here is weaker than "does not exist".

Three claims survived, in a narrower form than the draft states them.

The first is online trust decisions from an in-text watermark. In refined form: as far as we know, PPW is the first system that checks a keyed token-level watermark on incoming text when it is read, and uses the span-level result to label or withhold what an agent may act on, evaluated on prompt-infection spread. I checked it against these:

- IET (arXiv 2603.17445), which is an offline audit with no runtime gating.
- TRACE (arXiv 2607.08400) and Semantic Behavioral Watermarking (arXiv 2610.08668), which watermark action trajectories for ownership.
- The metadata and tag defenses from section A (arXiv 2410.07283, 2403.14720, 2410.21492, 2609.22949, 2503.18813, 2505.23643, 2610.05640, 2605.03378, 2609.30830).

Lasso's study and the deployment survey in arXiv 2607.10103 discuss watermarks inside agents, but not as a gate.

Two things still weaken this claim. The paper cannot claim the gate stops spread until the running pilot shows it beating the warn arm and matching the oracle arms. Mind Viruses says a warning alone gives near-total immunity. The paper also has to answer "why not signed metadata". Metadata's only disadvantage is that it does not survive copy and paste across boundaries, and our harness does not yet test that condition.

The second is the operating point. In refined form: PPW recovers the exact hidden run on real instruction-tuned LLM text. It accepts only under an analytic false-attribution bound of 1e-9 that pays for a 1e5 × 256 (run, nonce) search, plus a 1e-6 within-owner confusion bound, and has observed zero false or wrong-run matches so far. The closest work is Three Bricks, which measured identification at 1e-6 with up to 1e4 users and extrapolated to 1e5 (arXiv 2308.00113). The multi-bit survey found no multi-bit LLM paper reporting identification at 1e-9 or below. This is a claim about the operating point and the accounting, not a new test. The Gamma test is Three Bricks', and finite trials cannot validate 1e-9 anyway (`main_9_30.tex:313`).

The third is the model-aware test. In refined form: PPW uses a model-aware likelihood-ratio test for exponential-race watermarks that plugs in the scorer's probabilities. It clips the statistic, bounds the tail with Chernoff, and its null holds for any scorer chosen independently of the key. Close prior work:

- BRWD builds a Bayes-rule likelihood ratio from model logits for KGW and SWEET, with empirical thresholds.
- DAWA (arXiv 2410.02890) needs a surrogate model at detection time and sets thresholds empirically.
- Li et al. (arXiv 2404.01245, Eq. 8) show that the exact likelihood ratio given the true distribution is degenerate.
- Ma (arXiv 2609.15657) builds predictive likelihood-ratio e-values for the Gumbel pivot. These keep Type I control under a wrong alternative via Ville's inequality, but use model-agnostic priors rather than LM probabilities, and are evaluated only at 5%.

The argument that the test stays valid under scorer mismatch belongs to that line of work and should be credited to it, so the novelty here is narrow.

A fourth claim is only partly alive: three exclusive slot classes, assigned by context hash and keyed by different holders (all agents, the organization, the registry owner), so that organization evidence can never count toward identity. It is close to Fu and Russell's two-class hash split (arXiv 2506.15975), HeRo's hierarchy (arXiv 2607.05353) and WeaveMark's dedicated zero-bit layers (arXiv 2609.02177). I would present it as a design choice with those three cited, not as a contribution. The organization trust modes in the paper (`main_9_30.tex:155-165`) are not implemented, so we cannot claim them from our code. Those modes are an epoch key with a 4-bit nonce, per-member key derivation, and blind tokens.

Several claims a reader might expect us to make are already published:

- Keyed per-agent signals added during generation, plus a registry and segment-level attribution of who wrote which part, is IET (arXiv 2603.17445).
- Splitting positions by hash between a shared detection watermark and an identity watermark on a Gumbel backbone is Fu and Russell (arXiv 2506.15975).
- Role-based partial verification is HeRo (arXiv 2607.05353), whatever its own claim to be first.
- An analytic document-level bound from a union bound over windows at several scales is GCD (arXiv 2410.03600). GCD states that the family-wise error over its O(n) geometric-cover intervals "is bounded by nτ". The multi-bit survey called our weighted Bonferroni scan "a real contribution worth stating", and it is not.
- Identifying the source among many users at a tiny false-positive rate, with exact non-asymptotic tests and unique-context scoring, is Three Bricks (arXiv 2308.00113). arXiv 2510.22007 analyzes how repeated-context collisions break Type I control.
- Masking codewords with fresh randomness for unlinkability is the pseudorandom-code idea (arXiv 2402.09370). XOR masks over codeword bits appear in BiMark (arXiv 2506.21602) and BREW (arXiv 2605.00348), where the mask is fixed per block rather than a fresh nonce.
- Model-aware detection beating text-only detection on low-entropy text is SWEET (arXiv 2305.15060), EWD (arXiv 2403.13485) and BRWD.
- Localizing watermarked spans with change-point methods or an HMM is arXiv 2410.20670, the AOL localizer in arXiv 2410.03600, and IET's CUSUM detector. Our two-state HMM over private slots is a variant of these.

## E. Open gaps to work on next

E1. Does read-time watermark gating reduce infection spread more than cheap baselines, and does it still work when text crosses a boundary that strips metadata? This is the paper's central claim, and we have no real evidence for it yet. The first pilot had one episode per arm, and its infection measure counted spontaneous pings (`LOG.md:73`). Mind Viruses also reports near-total immunity from a warning alone.

The first experiment is to analyze the running v2 pilot (task 119, 54 episodes, `outputs/virus-v2-qwen7b-t1.3/`, `LOG.md:85`) with `scripts/summarize_virus.py`. Report infection with bootstrap intervals for label and enforce against warn and both oracle arms. Then add a condition where posts pass through a file or summary hop that drops harness metadata. The oracle arm and a signed-metadata arm then lose their information, while the watermark may survive.

E2. When an agent quotes or relays someone else's text, what label should the copied span get, and how much does copying cost verification? A genuine old teammate span keeps its label wherever it is pasted (`main_9_30.tex:81`), and relayed payloads are how viruses spread (arXiv 2608.10218). The evidence survey's simulation predicts that when copied slots are scored under a generic prefix, recovery falls from about 0.98 to 0.39 when 20% of private slots are copies, and to 0.11 at 30%. `LOG.md:83` found length to be the main factor, but 4 of 11 team-A posts at 221 tokens or more still failed in my local recount.

The first experiment is to compute, for each post in the v2 events, the share of tokens inside matches of 8 or more tokens with earlier board posts. Regress verification on length and copy share. Then re-verify with first-occurrence deduplication over the whole thread.

E3. What error budget should one trust decision carry, given how many decisions a session makes? Today each read pays 38.5 nats, but the multiple-testing accounting has gaps:

- The peeling loop runs several tests per call without correction (`verifier.py:365`).
- The per-span general and org tests are uncorrected (`verifier.py:414-422`).
- The general test runs at 1e-3, which fits the one Mistral general false positive (`LOG.md:61`).

Nobody has worked out the error rate for a whole session. The first experiment is to count verify decisions per episode in the v2 events and compute the session-level family-wise error under the current policy. Compare it with an alpha-spending scheme, which would also justify the known-teammate path in C3.

E4. Can we predict a model's recovery curve from a short diagnostic run before paying for a calibration? The evidence survey predicts the 50% point from mean(H − (1 − Σp²)) and a scorer-mismatch σ. Its simulation with σ = 0.5 reproduced most measured rows. For example, it predicted 38% and 89% for Phi-3.5 at 200 and 300 tokens, against 37% and 79% measured.

The first experiment is to extend `scripts/diag_entropy.py` to log Σp² per position, and to log log p̂ − log p for the chosen token under both the generic and the true prefix. Then compare predicted and measured 50% points for the nine models we already have. This would also tell us, model by model, whether C2 is worth it.

E5. Does the watermark itself change agent behavior? The race is distortion-free per token but depends on the key in each sample, and Lasso found that SynthID-Text changed tool calls and compliance under injection. The first experiment is paired runs on the `none` arm with watermark sampling on and off, using the same seeds. This needs a flag, since `run_virus.py` always watermarks team A. Compare executed calls, relays, utility and tool-call churn.

E6. Can a short foreign instruction inserted inside a trusted span inherit trust? Three facts make this likely:

- The 150 + 20 splice already trusts some foreign token in 5.3 to 6.1% of trials (`LOG.md:23`, `:55`).
- Our smallest window is 32 private slots, roughly 64 tokens or more (`verifier.py:30`).
- arXiv 2608.14906 argues that consistent localization is impossible within a broad class of rules.

The first experiment is a splice sweep with foreign inserts of 5, 10, 20 and 40 tokens placed in the middle of owner text. Measure foreign tokens trusted with boundary trims of 6 and 12.

E7. What happens on thinking and RL-tuned models? Qwen3-8B with thinking off gives 0.43 nats and 7% recovery at 300 tokens (`LOG.md:41`). None of the surveys found an output-watermark study with numbers on thinking-mode models. The first experiment is `diag_entropy.py` on Qwen3-8B with thinking on, measuring the entropy of the visible answer and of the reasoning trace separately. That shows whether the trace could carry the watermark.

E8. What does a holder of the general key learn, and how linkable are org and general slots across messages? Three facts make this a concern:

- The PRF uses a non-cryptographic splitmix expansion (`main_9_30.tex:100`).
- The general key reveals which positions are private slots (`prf.py:46-64`).
- Org and general races have no nonce, so they produce the same output for a given context across all of an organization's messages (`sampler.py:82-85`).

The first experiment is to measure how often the same 2-token context yields the same org-slot token across messages from different runs of one organization, compared with unwatermarked text. That puts a number on the fingerprint.

E9. What does verification cost with a real registry of 1e5 runs? Each search builds all N × 256 hypotheses per chunk for every window and every peeling round (`verifier.py:238-259`, `:279-302`). The threshold algorithm the paper relies on to avoid this is not implemented (`main_9_30.tex:110`). The first experiment is the baseline command with `--decoys 100000` on one model, timing each `verify` call. Do this before anyone promises an online gate at that scale.