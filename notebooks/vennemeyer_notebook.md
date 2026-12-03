# Design Notebook: Daniel Vennemeyer

Project: Agent-to-Agent Authentication via Private Provenance Watermarking  
Team: Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh  
Advisor: Dr. Tianyu Jiang

My prototype code and experiments are in Daniel-Vennemeyer/auth-watermarking, and my early course materials are in Daniel-Vennemeyer/senior-design. I used Claude Code to write and iterate on prototype code and to suggest wording, as Ethics_Statement.md section 5 records. The design choices and how I read the results are my own.

## Week 1 (Aug 24 to Aug 30, 2026)

**Work:** I wasn't yet enrolled in the course for most of this week. I added the course at the end of the week.

**Decisions:** I chose to look for a project relating to AI safety.

**Hours:** 0

**Blockers:** None.

## Week 2 (Aug 31 to Sep 6, 2026)

**Work:** I wrote my professional biography (C1, due Sep 2), now in Bios/Vennemeyer.md. In it I proposed a protocol that tells an agent which other agents it should help and which it should not.

**Decisions:** I made the agent trust protocol my main pitch and kept a multi-turn sycophancy evaluation as the backup.

**Hours:** 9

**Blockers:** None.

## Week 3 (Sep 7 to Sep 13, 2026)

**Work:** We formed Team AI Safety with Vishesh and Aniruddhan. I committed my week 2 materials and the project description to my course repository (d3629ee and a613c38, Sep 9) for C2.

**Decisions:** We agreed to work as one team in the AI safety area, starting from the agent trust direction.

**Hours:** 9

**Blockers:** None.

## Week 4 (Sep 14 to Sep 20, 2026)

**Work:** I worked on our team constraints essay, "Agent-to-Agent Safety Protocol" (C3, due Sep 18), which covers security, economic, legal and social constraints. We also asked Dr. Tianyu Jiang to be our advisor, and he agreed.

**Decisions:** We made security the main constraint, and we decided to run only open models on our own hardware.

**Hours:** 10

**Blockers:** None.

## Week 5 (Sep 21 to Sep 27, 2026)

**Work:** I read up on LLM watermarking, mainly SynthID-style tournament sampling and Gumbel-max schemes, to decide how an agent could prove who wrote a piece of text.

**Decisions:** I chose a keyed watermark over signatures or message headers. A watermark rides in the words themselves, so it survives text being copied between agents, files and web pages, where metadata gets stripped.

**Hours:** 6

**Blockers:** None.

## Week 6 (Sep 28 to Oct 4, 2026)

**Work:** I built and measured the private provenance watermarking (PPW) prototype in auth-watermarking:

- **PPW-1 (3e34e9f, Sep 29):** a three-layer keyed watermark. One layer says the text is AI-generated, one says it comes from the same organization, and one is a private 32-bit run ID that resolves in a local SQLite provenance database.
- **PPW-2 (ba10739, Sep 30):** slot-multiplexed Gumbel sampling with a fresh nonce for every message, plus a likelihood-ratio verifier.
- **Security games and null calibration (58ba6f5, Sep 30):** the security games, the full decision procedure, and null calibration over the whole decoder.
- **Stress test and method comparison (5d250cb, Oct 1):** a stress test on larger models, and a comparison of the watermark with content recognition and with an HMAC metadata envelope.

The team submitted user stories US-01 to US-05 (C4) and the D0 high-level design (C5). I am primary owner of the Watermarking Sampler and the Verifier in D0. D0's timing budgets, its 100,000-record registry and its splice numbers come from my experiments.

**Decisions:**

- I made PPW-2 the main construction, because per-message nonces make regenerations unlinkable and it closed PPW-1's gaps on length and robustness.
- The Verifier accepts a private ID only if the chance of a false attribution is at most one in a billion, after correcting for searching 100,000 records. This became REQ-05 and keeps human writing Unknown.
- Each part of a text gets its own label. With 20 foreign tokens added to a genuine 150-token text, whole-text labeling trusted the added tokens in 99.5 percent of attacks, and per-part labeling in 3.5 percent. This became REQ-06.
- Everything runs locally from one SQLite file with no server.

**Hours:** 32

**Blockers:**

- Short messages cannot carry all three layers. The 50/100/100-token targets are bound by channel capacity.
- The watermark weakens on low-entropy models. On prose excerpts it fell from 0.97 on Qwen2.5-0.5B to 0.21 on gemma-2-9b and 0.00 on Qwen3-4B. It never gave a false positive, though.
- gemma-2-9b ran out of GPU memory at full scope.

## Week 7 (Oct 5 to Oct 11, 2026)

**Work:** I worked on D1 (C6, due Oct 8) and gave the team my prototype results as the basis for the Verifier's search and the Provenance Registry design. D1's build-versus-reuse table and its choice of language build on the prototype already being in Python with PyTorch and Transformers. Vishesh set up the team repository on Oct 6.

**Decisions:** We kept the prototype's SQLite registry and its direct search over stored runs instead of adding an index server.

**Hours:** 9

**Blockers:** None.

## Week 8 (Oct 12 to Oct 18, 2026)

**Work:** I worked on the Watermarking Sampler and Verifier parts of D2 (C7, due Oct 14), including their interfaces and edge cases, and the team did the peer review.

**Decisions:** When the scoring model, a key or the registry is unavailable, the Verifier keeps working with less evidence and adds a warning, instead of failing. This became REQ-10 and REQ-11.

**Hours:** 10

**Blockers:** I had no measurement of writing overhead or Verifier speed at 100,000 runs yet, so the D2 timing budgets stayed targets.

## Week 9 (Oct 19 to Oct 25, 2026)

**Work:** I went through Aniruddhan's provenance-harness prototype (b8c2eff, Oct 22) and its roadblock review. Its finding about weak watermarks on low-entropy models matched my Oct 1 stress test.

**Decisions:** We agreed that a weak watermark should fail closed to Unknown and never to a wrong label.

**Hours:** 7

**Blockers:** The lab GPU box was unreachable for part of the week.

## Week 10 (Oct 26 to Nov 1, 2026)

**Work:** I helped plan CS 5002 for the Assignment 8 task list and timeline (C8, due Oct 28). I took T6 (Watermarking Sampler), T7 (Verifier), T12 and T13 (the writing and reading speed tests), T16 (system validation) and T17 (final report and demo), along with milestones M1 and M6 and risks RK2, RK3 and RK7.

**Decisions:** We put T13 early, in S8, so that if the Verifier is too slow at 100,000 runs I still have S9 and S10 to speed it up.

**Hours:** 9

**Blockers:** None.

## Week 11 (Nov 2 to Nov 8, 2026)

**Work:** I reviewed the Requirements Document and Technical Specification 1.0 (committed Nov 4) for my components. That included REQ-01's target of finding the exact run in at least 89 percent of 300-token Qwen2.5-7B texts, and REQ-05's accept limits. I also worked on the test plan draft (C10).

**Decisions:** The accept limits went in as testable requirements with three test cases each.

**Hours:** 5

**Blockers:** None.

## Week 12 (Nov 9 to Nov 15, 2026)

**Work:** I drafted an ethics and responsible-use statement in my course repository (Nov 11), with a privacy table for every data item, plus LICENSE and NOTICE. I did the team's Licensing and Attribution check: I collected the dependency list, checked each license against SPDX, and searched the git history for leaked credentials. I signed the AI-use confirmation on Nov 11.

**Decisions:** We wrote all 70 prompts ourselves, so there are no outside datasets to license. Code is MIT licensed, with attributions in NOTICE.

**Hours:** 12

**Blockers:** None.

## Week 13 (Nov 16 to Nov 22, 2026)

**Work:** I prepared and presented slides 1 to 4 (title, team and advisor, project abstract, user stories), which took 4:14 of our 10:24 recording. I rehearsed twice with the team on Nov 18. I prepared answers for anticipated questions 2, 3, 4, 5 and 7: edited text, human writing, short messages, added instructions and overhead.

**Decisions:** Our first run took 13:00, so we cut what we said on each slide and used planned hand-off lines to get under the limit.

**Hours:** 10

**Blockers:** Fitting the full design into ten minutes.

## Week 14 (Nov 23 to Nov 29, 2026)

**Work:** I reviewed Dr. Jiang's feedback and started on the final report. I also planned how to bring my prototype into the team repository for T6 and T7.

**Decisions:** I decided to answer Dr. Jiang's question about whether the watermark beats signing and logging (Q10) partly with my Oct 1 method comparison, and to extend that comparison in the spring.

**Hours:** 5

**Blockers:** None.

**Total hours: 133**

## Summary

My main contribution this semester was the technical foundation of our design. I proposed the agent trust direction in Week 2. In Week 6 I built and measured the PPW-1 and PPW-2 prototype, which gave D0 its budgets and registry size and gave us REQ-05 (the one-in-a-billion accept rule) and REQ-06 (per-part labeling). I own the Watermarking Sampler and the Verifier in D0 and D2. Later I did the ethics statement's licensing and attribution check and presented the opening of our final presentation. In CS 5002 I own T6, T7, T12, T13, T16 and T17. I will build directly in the team repository from the start, and test Dr. Jiang's question of whether chaining several agent edits in a row hurts detection.
