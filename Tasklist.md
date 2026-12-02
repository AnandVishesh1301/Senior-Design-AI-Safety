# Tasklist.md

> Note added Dec 2, 2026 by Aniruddhan Ramesh. We keep this plan as we wrote it. T8's question about whether a teammate is an agent in the same harness or in the same session was settled on Oct 14, 2026 after we discussed it with Dr. Jiang (Requirements Document Q4, Technical Specification Section 7), so a teammate is an agent in the same harness and T8 now only builds the label method. The requirement IDs here are D2's. Requirements Document 1.0 renumbered them, so US1 to US5 are US-01 to US-05, FR1 is REQ-06, FR2 is REQ-07, NFR1 is split into NFR-01 for writing and NFR-02 for reading, NFR2 is NFR-08 and NFR3 is NFR-03. NFR-01's target is at most 2 percent, where T12 says 1 to 2 percent.

T1. Develop the Configuration and Logging components, so every setting is checked at startup (load_config) and each event is written as one log line (log_event). Owner: Vishesh.

T2. Develop the Key Manager, which loads the key file, refuses unsafe key files and gives keys only to the Sampler and the Verifier (load, keys_for, codeword_pieces). Owner: Aniruddhan.

T3. Design how the Key Manager shares keys, replaces old keys (key rotation) and gives users the organization key. Owner: Aniruddhan.

T4. Develop the Provenance Registry, which stores each run in a SQLite file and retries a set number of times when the file is locked (register_run, add_chunks, lookup, revoke, chunk_table). Owner: Vishesh.

T5. Develop the command-line tool an administrator uses to revoke a run in the Provenance Registry. Owner: Vishesh.

T6. Develop the Watermarking Sampler, which starts a run and picks each token so the text carries the hidden signal (start_run, choose). Owner: Daniel.

T7. Develop the Verifier, which finds the run that wrote each part of a text and keeps working with less evidence when something it needs is down (verify), and measure how often it finds the right run at 200 and 300 tokens. Owner: Daniel.

T8. Develop the Trust Policy Engine, which gives each part of a text a trust label using D2's six rules (label), and settle whether a teammate is an agent in the same harness, as D2 says, or in the same session, as D1 says. Owner: Vishesh.

T9. Develop the Context Gate, which labels incoming text before the reading agent sees it, removes fake trust markers, enforces a time limit and labels the whole text Unknown if any step fails (receive). Owner: Aniruddhan.

T10. Research whether a simple classifier on the reading agent's internal activations (a linear probe) can flag risky text that the Context Gate labels Unknown. Owner: Aniruddhan.

T11. Develop the integration of all components so the writing flow (D2 Figure 1) and the reading flow (D2 Figure 2) run end to end on one machine. Owner: Aniruddhan.

T12. Test how much the Watermarking Sampler slows down writing, against the 1 to 2 percent target (NFR1). Owner: Daniel.

T13. Test how long the Verifier takes to read a text with 100,000 stored runs (NFR1), and set the Context Gate's time limit from the result. Owner: Daniel.

T14. Test edge cases E1, E2, E4, E5, E6 and E10, such as bad key files, clashing run IDs and a locked Registry, across the Key Manager, Configuration, Logging, Provenance Registry, Sampler, Verifier and Trust Policy Engine. Owner: Vishesh.

T15. Test the Verifier, Trust Policy Engine and Context Gate on edge cases E3, E7, E8 and E9, including added text and fake markers (FR1) and failures that must still end with a label (FR2). Owner: Vishesh.

T16. Validate the whole system against user stories US1 to US5, NFR2 (runs on one machine with no server) and NFR3 (keys never reach the Registry). Owner: Daniel.

T17. Document the system, the test results and the probe findings in the CS 5002 final report and demo. Owner: Daniel.
