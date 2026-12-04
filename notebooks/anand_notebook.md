# Design Notebook: Vishesh Anand

Project: Agent-to-Agent Authentication via Private Provenance Watermarking  
Team: Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh  
Advisor: Dr. Tianyu Jiang

I didn't keep a notebook or an hour log during the semester, so every entry below is reconstructed. I wrote them on Dec 4, 2026 from commits, file dates and meeting records. The hours are the team's estimate of about 10 a week, not measured. I used Claude Code to write and iterate on code and to draft wording, as Ethics_Statement.md section 5 records.

## Week 1 (Aug 24 to Aug 30, 2026), reconstructed

**Work:** Nothing dated this week.

**Decisions:** None recorded.

**Hours:** 10, estimated

**Blockers:** None recorded.

## Week 2 (Aug 31 to Sep 6, 2026), reconstructed

**Work:** I wrote my professional biography (C1, due Sep 2), now in Bios/Anand.md.

**Decisions:** I said I was looking for a capstone in AI safety and interpretability, or in the research infrastructure behind it.

**Hours:** 10, estimated

**Blockers:** None recorded.

## Week 3 (Sep 7 to Sep 13, 2026), reconstructed

**Work:** Daniel, Aniruddhan and I formed Team AI Safety for the team formation and project description (C2, due Sep 9).

**Decisions:** We agreed to work as one team on AI safety, starting from Daniel's agent trust idea.

**Hours:** 10, estimated

**Blockers:** None recorded.

## Week 4 (Sep 14 to Sep 20, 2026), reconstructed

**Work:** We wrote the team contract and the constraints essay (C3, due Sep 18), and Dr. Jiang agreed to be our advisor. I signed the contract, which lists me as the team's documentation lead.

**Decisions:** As a team we agreed to meet once a week and to meet our advisor at least every two weeks.

**Hours:** 10, estimated

**Blockers:** None recorded.

## Week 5 (Sep 21 to Sep 27, 2026), reconstructed

**Work:** Nothing dated this week.

**Decisions:** None recorded.

**Hours:** 10, estimated

**Blockers:** None recorded.

## Week 6 (Sep 28 to Oct 4, 2026), reconstructed

**Work:** On Sep 30 I wrote a research note on four other ways to defend against mind viruses (db3c47f on docs/mind-virus-research-tracks in Daniel-Vennemeyer/NLD-2.0). On Oct 2 I wrote up our D0 high-level design, the document and its three diagrams (3b3d1aa on vishesh/assignment5_draft in the same repository). D0 makes me owner of the Provenance Registry and the Trust Policy Engine. On Oct 3 I caught up on LLM watermarking and Daniel's draft paper, and looked over the lab GPU servers to plan where experiments would run.

**Decisions:** My note argued that a watermark alone would not have stopped the OpenAI and Hugging Face incident, since the agents there were legitimate insiders. We still kept watermarking as the main direction for the course.

**Hours:** 10, estimated

**Blockers:** I was new to watermarking, so part of the week went into catching up.

## Week 7 (Oct 5 to Oct 11, 2026), reconstructed

**Work:** I created the team repository and made 26 commits on Oct 6 and 7, starting with 04f305f. They added the project layout, a vLLM serving stack for the lab GPUs, the watermark core, a multi-agent sandbox with a probe monitor, and the scaling pipelines. D1 (C6, due Oct 8) gave the Provenance Registry four tables and three methods.

**Decisions:** I used one CUDA build across the serving stack so the same setup runs on every lab machine (244e2ef).

**Hours:** 10, estimated

**Blockers:** None recorded.

## Week 8 (Oct 12 to Oct 18, 2026), reconstructed

**Work:** I met Dr. Jiang one-on-one on Oct 14. D2 (C7, due Oct 14) added two methods to the Provenance Registry and gave the Trust Policy Engine its six rules.

**Decisions:** After the meeting, a teammate means an agent in the same harness, not the same session, and Q4 is closed. D2 also gave the private part of the watermark 80 percent of positions, since Dr. Jiang pointed out that short messages carry little signal.

**Hours:** 10, estimated

**Blockers:** None recorded.

## Week 9 (Oct 19 to Oct 25, 2026), reconstructed

**Work:** I met Dr. Jiang one-on-one on Oct 21.

**Decisions:** He asked whether the watermark does better than signing messages or keeping a log of what our agents wrote. We added this as Q10 in the Requirements Document.

**Hours:** 10, estimated

**Blockers:** None recorded.

## Week 10 (Oct 26 to Nov 1, 2026), reconstructed

**Work:** Nothing of mine is dated this week. Aniruddhan's Assignment 8 plan (Oct 28) gave me T1, T4, T5, T8, T14 and T15 for CS 5002.

**Decisions:** None recorded.

**Hours:** 10, estimated

**Blockers:** None recorded.

## Week 11 (Nov 2 to Nov 8, 2026), reconstructed

**Work:** I went back through Assignments 3 to 8 and started a first draft of the Week 9 documents (version 0.9). Aniruddhan pushed his own version 1.0 on Nov 4.

**Decisions:** None recorded.

**Hours:** 10, estimated

**Blockers:** We drafted the same documents in parallel without knowing it.

## Week 12 (Nov 9 to Nov 15, 2026), reconstructed

**Work:** I brought both Week 9 documents to version 1.1 with the advisor review record (c033623, Nov 11, on vishesh/a9-advisor-review). I also added my two rows to the AI-use table in the ethics statement.

**Decisions:** I built on Aniruddhan's version instead of replacing it, and added only the record of the Oct 14 and Oct 21 meetings.

**Hours:** 10, estimated

**Blockers:** None recorded.

## Week 13 (Nov 16 to Nov 22, 2026), reconstructed

**Work:** On Nov 18 I sent Dr. Jiang our presentation draft. He replied that it looked fine and that we should talk about the watermarking implementation again later. We rehearsed twice the same day, and in the recorded presentation I covered slides 8 to 11 (2:31).

**Decisions:** None recorded.

**Hours:** 10, estimated

**Blockers:** None recorded.

## Week 14 (Nov 23 to Nov 29, 2026), reconstructed

**Work:** We met Dr. Jiang on Nov 25 for the advisor assessment (Assignment 15).

**Decisions:** He asked us to look into whether chaining several agent edits in a row hurts detection, which we'll take up in CS 5002.

**Hours:** 10, estimated

**Blockers:** None recorded.

**Total hours: 140, estimated**

## Summary

My main contributions this fall were the team repository and its first code, our D0 write-up, and the link to our advisor. I set up the repository on Oct 6 and 7 with the serving stack, the watermark core and the sandbox. I own the Provenance Registry and the Trust Policy Engine in D0 and D2. Through the Wednesday one-on-ones, Dr. Jiang's questions changed what a teammate means and added Q10, and I recorded both in version 1.1 of the Week 9 documents. In CS 5002 I own T1, T4, T5, T8, T14 and T15, and I'll keep a weekly hour log from the start.
