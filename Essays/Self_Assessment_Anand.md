# Self-Assessment Essay: Vishesh Anand

Project: Agent-to-Agent Authentication via Private Provenance Watermarking  
Team: Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh  
Advisor: Dr. Tianyu Jiang

This fall our team designed a way for AI agents to decide how much to trust a piece of text based on a hidden signal of who wrote it, not on what the text says about itself. I came into the project with no background in LLM watermarking. Daniel brought the idea and the first prototype, so a good part of my early weeks went into catching up on how watermarks work and how they fit a multi-agent setting.

My part of the design is the Provenance Registry and the Trust Policy Engine (D0 and D2). The Registry keeps one record per agent run, and the Trust Policy Engine turns what the Verifier finds into a trust label for each part of a text. I also wrote up our D0 high-level design and its three diagrams on Oct 2.

On Oct 6 and 7 I set up the team repository and made 26 commits: the project layout, a vLLM serving stack for the lab GPUs, the watermark core, a multi-agent sandbox for testing how a bad instruction spreads between agents, and the scaling pipelines. Claude Code wrote much of that code, and I kept changes only after the tests and smoke runs passed.

I also hold the Wednesday one-on-ones with Dr. Jiang, and two of them changed the design. On Oct 14 he asked whether a teammate should mean the same session or the same harness, and pointed out that short messages carry little signal. We settled on the same harness, and D2 gave the private part of the watermark 80 percent of positions. On Oct 21 he asked whether the watermark does better than signing messages or keeping a log, which became Q10 in the Requirements Document. I recorded both meetings in version 1.1 of the Week 9 documents on Nov 11. On Nov 18 I sent him our presentation draft, and in the recorded presentation I covered slides 8 to 11.

The part of the design I'm least sure about is Q10. If a signature or a log does the job, the watermark isn't needed, and we haven't measured that yet. One thing I'd do differently is how we split the Week 9 documents. I started a draft while Aniruddhan was writing his own, and we only found out when his went up on Nov 4. I built on his version instead of replacing it, but naming one owner per document up front would have saved time. I also didn't keep an hour log this fall, so my hours are estimates.

In CS 5002 I own T1 (Configuration and Logging), T4 (Provenance Registry), T5 (the revoke tool), T8 (Trust Policy Engine), and T14 and T15 (the edge case and attack tests). I'll keep a weekly hour log starting in January.
