# Assignment 8: Task List, Milestones, Timeline, and Effort Matrix

> Note added Dec 2, 2026 by Aniruddhan Ramesh. We keep this plan as we wrote it on Oct 28, 2026, including the milestone statuses in its table (Requirements Document Q18). T8's question about whether a teammate is an agent in the same harness or in the same session was settled on Oct 14, 2026 after we discussed it with Dr. Jiang (Requirements Document Q4, Technical Specification Section 7), so a teammate is an agent in the same harness and T8 now only builds the label method. The requirement IDs here are D2's. Requirements Document 1.0 renumbered them, so US1 to US5 are US-01 to US-05, FR1 is REQ-06, FR2 is REQ-07, NFR1 is split into NFR-01 for writing and NFR-02 for reading, NFR2 is NFR-08 and NFR3 is NFR-03. NFR-01's target is at most 2 percent, where T12 says 1 to 2 percent.

Project: Agent-to-Agent Authentication via Private Provenance Watermarking  
Team: Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh  
Advisor: Dr. Tianyu Jiang

This is our plan for building the system we designed in D0, D1 and D2 during CS 5002 next spring.

Every task uses the component names from D2, which are the Watermarking Sampler, Key Manager, Provenance Registry, Verifier, Trust Policy Engine and Context Gate, along with the Configuration and Logging components that all of them share. D2 does not design tests for edited or paraphrased text yet, so we left those out of this plan.

In this plan, a run is one session of one agent, and its hidden run ID is the secret number that the run's text carries. US1 to US5 are our user stories and the FR and NFR IDs are our requirements, and all of them are rows in D2's requirements table. E1 to E10 are the edge cases from D2 Section 3. A harness is the software that runs a group of agents together, and the Context Gate wraps each part of a text in a marker with one of D2's trust labels, like Current Harness or Unknown. Codeword pieces are the parts of a run's secret code that the Registry stores so the Verifier can search for the run.

All dates come from UC's 2026 to 2027 academic calendar. We call the 14 teaching weeks S1 to S14 and finals week S15. Every task starts on a Monday and ends on a Friday, and all spring dates in the tables are in 2027.

## 1. Task List (official Assignment #5)

Each task is one or two weeks of work for its owner, and each of us owns five or six of them. In the tables, task 1 is T1, task 2 is T2 and so on. Two of the tasks go a little past D2. Task 3 designs key sharing, which D2 lists as not designed yet, and task 10 is research on a backup check for text that the Context Gate labels Unknown.

1. Develop the Configuration and Logging components, so every setting is checked at startup (load_config) and each event is written as one log line (log_event). Owner: Vishesh.
2. Develop the Key Manager, which loads the key file, refuses unsafe key files and gives keys only to the Sampler and the Verifier (load, keys_for, codeword_pieces). Owner: Aniruddhan.
3. Design how the Key Manager shares keys, replaces old keys (key rotation) and gives users the organization key. Owner: Aniruddhan.
4. Develop the Provenance Registry, which stores each run in a SQLite file and retries a set number of times when the file is locked (register_run, add_chunks, lookup, revoke, chunk_table). Owner: Vishesh.
5. Develop the command-line tool an administrator uses to revoke a run in the Provenance Registry. Owner: Vishesh.
6. Develop the Watermarking Sampler, which starts a run and picks each token so the text carries the hidden signal (start_run, choose). Owner: Daniel.
7. Develop the Verifier, which finds the run that wrote each part of a text and keeps working with less evidence when something it needs is down (verify), and measure how often it finds the right run at 200 and 300 tokens. Owner: Daniel.
8. Develop the Trust Policy Engine, which gives each part of a text a trust label using D2's six rules (label), and settle whether a teammate is an agent in the same harness, as D2 says, or in the same session, as D1 says. Owner: Vishesh.
9. Develop the Context Gate, which labels incoming text before the reading agent sees it, removes fake trust markers, enforces a time limit and labels the whole text Unknown if any step fails (receive). Owner: Aniruddhan.
10. Research whether a simple classifier on the reading agent's internal activations (a linear probe) can flag risky text that the Context Gate labels Unknown. Owner: Aniruddhan.
11. Develop the integration of all components so the writing flow (D2 Figure 1) and the reading flow (D2 Figure 2) run end to end on one machine. Owner: Aniruddhan.
12. Test how much the Watermarking Sampler slows down writing, against the 1 to 2 percent target (NFR1). Owner: Daniel.
13. Test how long the Verifier takes to read a text with 100,000 stored runs (NFR1), and set the Context Gate's time limit from the result. Owner: Daniel.
14. Test edge cases E1, E2, E4, E5, E6 and E10, such as bad key files, clashing run IDs and a locked Registry, across the Key Manager, Configuration, Logging, Provenance Registry, Sampler, Verifier and Trust Policy Engine. Owner: Vishesh.
15. Test the Verifier, Trust Policy Engine and Context Gate on edge cases E3, E7, E8 and E9, including added text and fake markers (FR1) and failures that must still end with a label (FR2). Owner: Vishesh.
16. Validate the whole system against user stories US1 to US5, NFR2 (runs on one machine with no server) and NFR3 (keys never reach the Registry). Owner: Daniel.
17. Document the system, the test results and the probe findings in the CS 5002 final report and demo. Owner: Daniel.

## 2. Milestones List (official Assignment #6)

Each milestone is a result we can check on a set date. C1 to C16 are the course deliverables from Canvas, and M1 to M9 are our own milestones during CS 5002, spaced one to three weeks apart. Our three major milestones are M4, M7 and C16, and each one comes at the end of a protected week (P1, P2 and P3). We don't plan any new work in a protected week, so if something slips or a test finds a problem, we have a week to deal with it without moving the milestone. C9 to C15 are fall write-ups and presentations with no build work in them, so the spring build schedule does not depend on them.

| ID | Milestone | Date | Status | What it shows | How it is checked | Checked by |
|---|---|---|---|---|---|---|
| C1 | Assignment 1: Professional biography | Sep 2, 2026 | Complete | Each member's background and skills. | Graded on Canvas | Instructor |
| C2 | Assignment 2: Team formation and project description | Sep 9, 2026 | Complete | Our team and the project we chose. | Graded on Canvas | Instructor |
| C3 | Assignment 3: Advisor selection and design constraints essay | Sep 18, 2026 | Complete | Dr. Jiang as our advisor and the limits the design has to work within. | Graded on Canvas | Instructor |
| C4 | Assignment 4: User stories and use cases | Sep 28, 2026 | Complete | Our five user stories (US1 to US5) and how each one is checked. | Graded on Canvas | Instructor |
| C5 | Assignment 5: Design D0 | Oct 2, 2026 | Complete | The high-level design, with the six components and how they connect. | Graded on Canvas | Instructor |
| C6 | Assignment 6: Design D1 | Oct 8, 2026 | Complete | The detailed design of the Provenance Registry and the Verifier's search. | Graded on Canvas | Instructor |
| C7 | Assignment 7: Design D2 and peer review notes | Oct 14, 2026 | Complete | The detailed design of the other four components, the edge cases E1 to E10 and the requirements table. | Peer review in class in Week 7, then graded | Peer team, instructor |
| C8 | Assignment 8: This plan | Oct 28, 2026 | In Progress | Who builds what and when, for D0 to D2. | Graded on Canvas | Instructor, advisor |
| C9 | Assignment 9: Requirements document and technical specification | Oct 30, 2026 | Planned | D2's requirements table turned into a requirements document and the specification's traceability matrix. | Graded on Canvas | Instructor |
| C10 | Assignment 10: Test and validation plan draft | Nov 4, 2026 | Planned | How we will test each requirement, which T12 to T16 then carry out. | Graded on Canvas | Instructor |
| C11 | Assignment 11: Ethics and responsible-use statement | Nov 11, 2026 | Planned | How the system could be misused and how we limit that. | Graded on Canvas | Instructor |
| C12 | Assignment 12: Presentation draft and documented advisor feedback | Nov 18, 2026 | Planned | A draft of our presentation and the advisor's written feedback on it. | Advisor feedback, then graded | Dr. Jiang, instructor |
| C13 | Assignment 13: Team oral presentation, recorded video and peer reviews | Nov 18, 2026 | Planned | The design presented to the class, with a recording and peer reviews. | Presented in class, then graded | Peers, instructor |
| C14 | Assignment 14: Design report, design notebook, and team and self assessment | Dec 2, 2026 | Planned | The full fall design report, which reproduces Table 1 and Table 2 from this plan with any changes. | Graded on Canvas | Instructor |
| C15 | Assignment 15: Project advisor assessments | Dec 8, 2026 | Planned | The advisor's assessment of each of us for the fall. | Advisor assessment | Dr. Jiang |
| C16 | CS 5002 final submission | Thu, Apr 29, 2027 | Planned | The working system, the final report and the demo (T17). | Graded on Canvas | Instructor, advisor |
| M1 | Settings and logging work | Fri, Jan 15, 2027 | Planned | Bad or missing settings stop the program at startup, and every event is written as one log line with no key in it (T1). | Unit tests run in front of the team | Daniel |
| M2 | Writing side works | Fri, Jan 29, 2027 | Planned | One run starts, gets its hidden run ID, saves its codeword pieces and writes watermarked text (T2, T4, T6), and the key sharing design note is written (T3). | Unit tests and a demo of one run | Teammates, never the task's owner |
| M3 | Reading side works | Fri, Feb 12, 2027 | Planned | The Verifier finds the run that wrote some Sampler text, the Trust Policy Engine labels it, and the Context Gate wraps it in markers (T7, T8, T9). | Unit tests on saved example texts | Teammates, never the task's owner |
| M4 | All components built (major) | Fri, Feb 19, 2027 | Planned | Every D2 component is written, returns the error codes D2 lists and passes its unit tests in one combined test run, and only the revoke tool (T5) comes after this. | Walkthrough at an advisor meeting | Dr. Jiang |
| M5 | Both flows run end to end | Fri, Mar 5, 2027 | Planned | Text written by one agent reaches another agent with the right labels (T11), the revoke tool works (T5), the setup and storage edge cases pass (T14), and we have measured writing and reading speed (T12, T13). | A scripted run, with its log and timing numbers saved | Teammates, never the task's owner |
| M6 | Attack tests done and probe result written | Fri, Mar 26, 2027 | Planned | Edge cases E3, E7, E8 and E9 behave the way D2 says (T15), and the probe research has a written result (T10). | Test report read by the team | Daniel |
| M7 | Code freeze (major) | Fri, Apr 2, 2027 | Planned | Every test passes, and after this only bug fixes go in. | The advisor reads the test report and watches a live run | Dr. Jiang |
| M8 | System validated | Fri, Apr 9, 2027 | Planned | T16 puts its results next to the FR1, FR2 and NFR1 results from T12, T13 and T15, so every US, FR and NFR row in D2's requirements table has a test result. | Report checked row by row | Vishesh |
| M9 | Final report and demo ready | Fri, Apr 23, 2027 | Planned | The CS 5002 report and demo are finished and rehearsed (T17). | Full rehearsal with the advisor | Dr. Jiang |

## 3. Table 1: Timeline (official Assignment #6)

The last 20 percent of every task is buffer, so a one-week task has 4 work days and 1 buffer day, and a two-week task has 8 work days and 2 buffer days. A task can only start once everything under "Must finish first" is done. The components under "Uses" are ones the task calls, and until they are ready the owner builds against a simple stand-in.

The critical path runs T1, then T4 and T6, then T7, T11, T15, T16 and T17. These are marked Yes in the table, because a delay in any of them pushes back the final submission. T8 and T9 are not on the critical path on paper, but their owners are busy with other tasks until S4, so we will check them in the weekly status reports as closely as the critical path tasks (RK4).

Each protected week covers one of our biggest risks. P1 covers a late component (RK4), P2 covers added text that is still trusted after T15 (RK3), and P3, which is finals week, covers a course due date earlier than we planned (RK7). T13 is early, in S8, because of RK2, so Daniel has S9 and S10 to speed up the Verifier if it is too slow.

| ID | Task | Owner or checker | Start | Finish | Days (work + buffer) | Must finish first | Uses | Critical path | Risks |
|---|---|---|---|---|---|---|---|---|---|
| T1 | Develop the Configuration and Logging components, so every setting is checked at startup (load_config) and each event is written as one log line (log_event). | Vishesh | Mon, Jan 11 | Fri, Jan 15 | 4 + 1 | None |  | Yes |  |
| T2 | Develop the Key Manager, which loads the key file, refuses unsafe key files and gives keys only to the Sampler and the Verifier (load, keys_for, codeword_pieces). | Aniruddhan | Mon, Jan 11 | Fri, Jan 22 | 8 + 2 | None |  |  | RK4 |
| T3 | Design how the Key Manager shares keys, replaces old keys (key rotation) and gives users the organization key. | Aniruddhan | Mon, Jan 25 | Fri, Jan 29 | 4 + 1 | T2 |  |  |  |
| T4 | Develop the Provenance Registry, which stores each run in a SQLite file and retries a set number of times when the file is locked (register_run, add_chunks, lookup, revoke, chunk_table). | Vishesh | Mon, Jan 18 | Fri, Jan 29 | 8 + 2 | T1 |  | Yes | RK4 |
| T5 | Develop the command-line tool an administrator uses to revoke a run in the Provenance Registry. | Vishesh | Mon, Feb 22 | Fri, Feb 26 | 4 + 1 | T4 |  |  |  |
| T6 | Develop the Watermarking Sampler, which starts a run and picks each token so the text carries the hidden signal (start_run, choose). | Daniel | Mon, Jan 18 | Fri, Jan 29 | 8 + 2 | T1 | T2, T4 | Yes | RK4, RK6 |
| T7 | Develop the Verifier, which finds the run that wrote each part of a text and keeps working with less evidence when something it needs is down (verify), and measure how often it finds the right run at 200 and 300 tokens. | Daniel | Mon, Feb 1 | Fri, Feb 12 | 8 + 2 | T2, T4, T6 |  | Yes | RK1, RK4, RK6 |
| T8 | Develop the Trust Policy Engine, which gives each part of a text a trust label using D2's six rules (label), and settle whether a teammate is an agent in the same harness, as D2 says, or in the same session, as D1 says. | Vishesh | Mon, Feb 1 | Fri, Feb 12 | 8 + 2 | T1 | T7 |  | RK4 |
| T9 | Develop the Context Gate, which labels incoming text before the reading agent sees it, removes fake trust markers, enforces a time limit and labels the whole text Unknown if any step fails (receive). | Aniruddhan | Mon, Feb 1 | Fri, Feb 12 | 8 + 2 | T1 | T7, T8 |  | RK4 |
| T10 | Research whether a simple classifier on the reading agent's internal activations (a linear probe) can flag risky text that the Context Gate labels Unknown. | Aniruddhan | Mon, Mar 8 | Fri, Mar 26 | 8 + 2 | T9, T11 |  |  | RK1, RK6, RK8 |
| T11 | Develop the integration of all components so the writing flow (D2 Figure 1) and the reading flow (D2 Figure 2) run end to end on one machine. | Aniruddhan | Mon, Feb 22 | Fri, Mar 5 | 8 + 2 | T2, T4, T6, T7, T8, T9 |  | Yes | RK4, RK6 |
| T12 | Test how much the Watermarking Sampler slows down writing, against the 1 to 2 percent target (NFR1). | Daniel | Mon, Feb 22 | Fri, Feb 26 | 4 + 1 | T6 |  |  | RK6 |
| T13 | Test how long the Verifier takes to read a text with 100,000 stored runs (NFR1), and set the Context Gate's time limit from the result. | Daniel | Mon, Mar 1 | Fri, Mar 5 | 4 + 1 | T4, T7, T9 |  |  | RK2, RK6 |
| T14 | Test edge cases E1, E2, E4, E5, E6 and E10, such as bad key files, clashing run IDs and a locked Registry, across the Key Manager, Configuration, Logging, Provenance Registry, Sampler, Verifier and Trust Policy Engine. | Vishesh | Mon, Mar 1 | Fri, Mar 5 | 4 + 1 | T1, T2, T4, T6, T7, T8 |  |  |  |
| T15 | Test the Verifier, Trust Policy Engine and Context Gate on edge cases E3, E7, E8 and E9, including added text and fake markers (FR1) and failures that must still end with a label (FR2). | Vishesh | Mon, Mar 8 | Fri, Mar 26 | 8 + 2 | T5, T11 |  | Yes | RK3 |
| T16 | Validate the whole system against user stories US1 to US5, NFR2 (runs on one machine with no server) and NFR3 (keys never reach the Registry). | Daniel | Mon, Apr 5 | Fri, Apr 9 | 4 + 1 | T12, T13, T14, T15 |  | Yes | RK1, RK6 |
| T17 | Document the system, the test results and the probe findings in the CS 5002 final report and demo. | Daniel | Mon, Apr 12 | Fri, Apr 23 | 8 + 2 | T10, T16 |  | Yes | RK7 |
| P1 | Protected week before M4, with no new work planned | All | Mon, Feb 15 | Fri, Feb 19 | 0 + 5 |  |  |  | RK4 |
| P2 | Protected week before M7, with no new work planned | All | Mon, Mar 29 | Fri, Apr 2 | 0 + 5 |  |  |  | RK3 |
| P3 | Protected week before C16, with no new work planned | All | Mon, Apr 26 | Thu, Apr 29 | 0 + 4 |  |  |  | RK7 |

### Milestone and calendar dates

| ID | Milestone or event | Date | Checked by |
|---|---|---|---|
| C1 | Assignment 1: Professional biography | Sep 2, 2026 | Instructor |
| C2 | Assignment 2: Team formation and project description | Sep 9, 2026 | Instructor |
| C3 | Assignment 3: Advisor selection and design constraints essay | Sep 18, 2026 | Instructor |
| C4 | Assignment 4: User stories and use cases | Sep 28, 2026 | Instructor |
| C5 | Assignment 5: Design D0 | Oct 2, 2026 | Instructor |
| C6 | Assignment 6: Design D1 | Oct 8, 2026 | Instructor |
| C7 | Assignment 7: Design D2 and peer review notes | Oct 14, 2026 | Peer team, instructor |
| C8 | Assignment 8: This plan | Oct 28, 2026 | Instructor, advisor |
| C9 | Assignment 9: Requirements document and technical specification | Oct 30, 2026 | Instructor |
| C10 | Assignment 10: Test and validation plan draft | Nov 4, 2026 | Instructor |
| C11 | Assignment 11: Ethics and responsible-use statement | Nov 11, 2026 | Instructor |
| C12 | Assignment 12: Presentation draft and documented advisor feedback | Nov 18, 2026 | Dr. Jiang, instructor |
| C13 | Assignment 13: Team oral presentation, recorded video and peer reviews | Nov 18, 2026 | Peers, instructor |
| C14 | Assignment 14: Design report, design notebook, and team and self assessment | Dec 2, 2026 | Instructor |
| C15 | Assignment 15: Project advisor assessments | Dec 8, 2026 | Dr. Jiang |
|  | Winter break, after fall finals and before S1, with no work planned | Dec 13, 2026 to Jan 10, 2027 |  |
| M1 | Settings and logging work | Fri, Jan 15, 2027 | Daniel |
|  | Martin Luther King Jr. Day, no classes, covered by the buffers of T2, T4 and T6 | Mon, Jan 18, 2027 |  |
| M2 | Writing side works | Fri, Jan 29, 2027 | Teammates, never the task's owner |
| M3 | Reading side works | Fri, Feb 12, 2027 | Teammates, never the task's owner |
| M4 | All components built (major) | Fri, Feb 19, 2027 | Dr. Jiang |
| M5 | Both flows run end to end | Fri, Mar 5, 2027 | Teammates, never the task's owner |
|  | Spring break, which is not one of S1 to S15, so T10 and T15 pause over it and lose no work days | Mar 15 to 21, 2027 |  |
| M6 | Attack tests done and probe result written | Fri, Mar 26, 2027 | Daniel |
| M7 | Code freeze (major) | Fri, Apr 2, 2027 | Dr. Jiang |
| M8 | System validated | Fri, Apr 9, 2027 | Vishesh |
| M9 | Final report and demo ready | Fri, Apr 23, 2027 | Dr. Jiang |
| C16 | CS 5002 final submission | Thu, Apr 29, 2027 | Instructor, advisor |
|  | Midterms in our other classes, which vary by class and are covered by the task buffers and RK5 | Varies by class |  |

### Week by week

| Week | Aniruddhan | Vishesh | Daniel | Milestone checked at the end of the week |
|---|---|---|---|---|
| S1, Jan 11 to Jan 15 | T2 Key Manager | T1 Configuration and Logging | Helper hours only | M1 Settings and logging work |
| S2, Jan 18 to Jan 22 | T2 Key Manager | T4 Provenance Registry | T6 Watermarking Sampler |  |
| S3, Jan 25 to Jan 29 | T3 Key sharing and rotation design | T4 Provenance Registry | T6 Watermarking Sampler | M2 Writing side works |
| S4, Feb 1 to Feb 5 | T9 Context Gate | T8 Trust Policy Engine | T7 Verifier |  |
| S5, Feb 8 to Feb 12 | T9 Context Gate | T8 Trust Policy Engine | T7 Verifier | M3 Reading side works |
| S6, Feb 15 to Feb 19 | P1, protected week | P1, protected week | P1, protected week | M4 All components built (major) |
| S7, Feb 22 to Feb 26 | T11 Integration of both flows | T5 Revoke command-line tool | T12 Writing speed test |  |
| S8, Mar 1 to Mar 5 | T11 Integration of both flows | T14 Edge case tests, setup and storage | T13 Reading speed test | M5 Both flows run end to end |
| S9, Mar 8 to Mar 12 | T10 Linear probe research | T15 Edge case and attack tests, reading side | Helper hours only |  |
| S10, Mar 22 to Mar 26 | T10 Linear probe research | T15 Edge case and attack tests, reading side | Helper hours only | M6 Attack tests done and probe result written |
| S11, Mar 29 to Apr 2 | P2, protected week | P2, protected week | P2, protected week | M7 Code freeze (major) |
| S12, Apr 5 to Apr 9 | Helper hours only | Helper hours only | T16 System validation | M8 System validated |
| S13, Apr 12 to Apr 16 | Helper hours only | Helper hours only | T17 Final report and demo |  |
| S14, Apr 19 to Apr 23 | Helper hours only | Helper hours only | T17 Final report and demo | M9 Final report and demo ready |
| S15, Apr 26 to Apr 29 | P3, protected week | P3, protected week | P3, protected week | C16 CS 5002 final submission (major) |

## 4. Table 2: Effort Matrix (official Assignment #6)

For each task, the owner estimates three numbers in hours, a best case, a likely case and a worst case, and we combine them as (best + 4 × likely + worst) / 6. That number goes in the owner's column in bold, since the owner is the one person responsible for the task. The other two of us put 0 to 3 hours into most tasks for questions, code review and helping join the parts together, so the owner always does the most work on their own task. Altogether each of us plans about 57 to 60 hours, which comes to about four hours a week.

| ID | Task | Owner | Best / Likely / Worst | Aniruddhan | Vishesh | Daniel | Total |
|---|---|---|---|---:|---:|---:|---:|
| T1 | Configuration and Logging | Vishesh | 3 / 5 / 10 | 1 | **5.5** | 1 | 7.5 |
| T2 | Key Manager | Aniruddhan | 5 / 8 / 14 | **8.5** | 1 | 1 | 10.5 |
| T3 | Key sharing and rotation design | Aniruddhan | 3 / 5 / 10 | **5.5** | 1 | 0 | 6.5 |
| T4 | Provenance Registry | Vishesh | 6 / 9 / 15 | 1 | **9.5** | 1 | 11.5 |
| T5 | Revoke command-line tool | Vishesh | 2 / 4 / 7 | 1 | **4.2** | 0 | 5.2 |
| T6 | Watermarking Sampler | Daniel | 6 / 10 / 18 | 1 | 1 | **10.7** | 12.7 |
| T7 | Verifier | Daniel | 7 / 11 / 20 | 1 | 2 | **11.8** | 14.8 |
| T8 | Trust Policy Engine | Vishesh | 5 / 8 / 13 | 2 | **8.3** | 0 | 10.3 |
| T9 | Context Gate | Aniruddhan | 5 / 8 / 14 | **8.5** | 2 | 1 | 11.5 |
| T10 | Linear probe research | Aniruddhan | 6 / 10 / 20 | **11** | 0 | 2 | 13 |
| T11 | Integration of both flows | Aniruddhan | 6 / 10 / 18 | **10.7** | 3 | 3 | 16.7 |
| T12 | Writing speed test | Daniel | 3 / 5 / 9 | 0 | 0 | **5.3** | 5.3 |
| T13 | Reading speed test | Daniel | 3 / 5 / 10 | 0 | 1 | **5.5** | 6.5 |
| T14 | Edge case tests, setup and storage | Vishesh | 4 / 6 / 10 | 2 | **6.3** | 0 | 8.3 |
| T15 | Edge case and attack tests, reading side | Vishesh | 4 / 7 / 12 | 2 | **7.3** | 0 | 9.3 |
| T16 | System validation | Daniel | 5 / 8 / 14 | 2 | 2 | **8.5** | 12.5 |
| T17 | Final report and demo | Daniel | 4 / 6 / 10 | 3 | 3 | **6.3** | 12.3 |
|  | Total hours |  |  | 60.2 | 57.1 | 57.1 | 174.4 |
|  | Share of total |  |  | 34.5% | 32.7% | 32.7% | 100% |

The columns are close but not equal, since Aniruddhan has about 3 hours more than the others (60.2 against 57.1), mostly because he owns the integration (T11) and the probe research (T10). We are fine keeping a gap this small, but we will compare everyone's logged hours with this table at M4. If Aniruddhan is more than 10 percent above either teammate by then, Daniel takes about 1.5 of the T10 hours in S9 and S10, when he has no tasks of his own, and Vishesh takes about 1.5 of Aniruddhan's hours on T17, which brings all three of us to between 57 and 59 hours. If RK2 also fires, Daniel's time in S9 and S10 goes to speeding up the Verifier first. We will check again at M7 and move helper hours toward whoever is furthest behind. Daniel's own tasks also come late in the semester with T16 and T17, which is why Aniruddhan and Vishesh both have helper hours on those two tasks.

## 5. Work breakdown structure

The project splits into four phases and every task sits in exactly one of them. Phase 0 is the fall semester's design work and course documents, some already done and some still due.

- Phase 0: Fall design work and course documents, Sep 2 to Dec 8, 2026
  - C1, Assignment 1: Professional biography
  - C2, Assignment 2: Team formation and project description
  - C3, Assignment 3: Advisor selection and design constraints essay
  - C4, Assignment 4: User stories and use cases
  - C5, Assignment 5: Design D0
  - C6, Assignment 6: Design D1
  - C7, Assignment 7: Design D2 and peer review notes
  - C8, Assignment 8: This plan
  - C9, Assignment 9: Requirements document and technical specification
  - C10, Assignment 10: Test and validation plan draft
  - C11, Assignment 11: Ethics and responsible-use statement
  - C12, Assignment 12: Presentation draft and documented advisor feedback
  - C13, Assignment 13: Team oral presentation, recorded video and peer reviews
  - C14, Assignment 14: Design report, design notebook, and team and self assessment
  - C15, Assignment 15: Project advisor assessments
- Phase 1: Build the components, S1 to S5
  - T1, Configuration and Logging (Configuration, Logging), owned by Vishesh
  - T2, Key Manager (Key Manager), owned by Aniruddhan
  - T3, Key sharing and rotation design (Key Manager), owned by Aniruddhan
  - T4, Provenance Registry (Provenance Registry), owned by Vishesh
  - T6, Watermarking Sampler (Watermarking Sampler), owned by Daniel
  - T7, Verifier (Verifier), owned by Daniel
  - T8, Trust Policy Engine (Trust Policy Engine), owned by Vishesh
  - T9, Context Gate (Context Gate), owned by Aniruddhan
- Phase 2: Integrate, test and research, S7 to S10
  - T5, Revoke command-line tool (Provenance Registry), owned by Vishesh
  - T10, Linear probe research (Context Gate, as an extension), owned by Aniruddhan
  - T11, Integration of both flows (All components), owned by Aniruddhan
  - T12, Writing speed test (Watermarking Sampler), owned by Daniel
  - T13, Reading speed test (Verifier, Context Gate), owned by Daniel
  - T14, Edge case tests, setup and storage (Key Manager, Configuration, Logging, Provenance Registry, Watermarking Sampler, Verifier, Trust Policy Engine), owned by Vishesh
  - T15, Edge case and attack tests, reading side (Verifier, Trust Policy Engine, Context Gate), owned by Vishesh
- Phase 3: Validate and deliver, S12 to S14
  - T16, System validation (All components), owned by Daniel
  - T17, Final report and demo (All components), owned by Daniel

## 6. Risk register

We rate likelihood and impact as High, Medium or Low, and each risk has a strategy of avoid, reduce, transfer or accept. The trigger is the sign that a risk is happening, and when we see it, the risk's owner starts the mitigation.

| ID | Category | Risk | Likelihood | Impact | Strategy | Mitigation | Owner | Trigger |
|---|---|---|---|---|---|---|---|---|
| RK1 | Technical | The Verifier often cannot tell which run wrote a short message. In D2 it found the right run in only 53 percent of 200-token messages, so a lot of short teammate messages end up labeled Unknown. | High | High | Reduce | T7 measures this at 200 and 300 tokens before M3, T10 tests probes as a backup check, and T16 reports results by message length. | Daniel | At M3, T7 still finds the right run in 53 percent or fewer of 200-token messages. |
| RK2 | Technical | The Verifier is too slow with 100,000 stored runs (NFR1). | Medium | High | Reduce | T13 measures it in S8, and if it is too slow, Daniel speeds up the search in S9 and S10 when he has no tasks of his own. Until it is fixed, a slow read times out and the text gets labeled Unknown (FR2). | Daniel | T13 measures more than 40 ms per token, the top of D0's reading budget. |
| RK3 | Technical | Text an attacker adds to the end of a teammate's message still gets trusted, which D2 lists as an open gap under FR1. | Medium | High | Reduce | T15 tests this over two weeks, and if it is still a problem, Daniel tunes how many tokens the Verifier trims from the edges of trusted parts during P2. | Daniel | T15 still finds added tokens trusted in 28 percent or more of trials. |
| RK4 | Team | One late component holds up T11, which needs six components. | Medium | High | Reduce | Each owner builds against D2's interfaces with simple stand-ins for the parts they call, and everyone reports status every week. If a component still slips, P1 can absorb a week. | Aniruddhan | Any of T2, T4, T6, T7, T8 or T9 is not done by its finish date. |
| RK5 | Team | Midterms and other classes cut someone's hours in some weeks. | Medium | Medium | Reduce | Every task has a buffer, the plan only asks for about four hours a week, and teammates' helper hours can cover part of a task. None of us has a co-op rotation in the spring, and winter break is before S1, so no task falls in it. | Vishesh | Someone's logged hours are 25 percent behind Table 2 for two weeks in a row. |
| RK6 | External | The Cincy NLP lab GPUs are down or out of memory in a week that needs them (T6, T7, T10, T11, T12, T13, T16). | Medium | Medium | Reduce | Unit tests use small saved example texts and need no GPU, and we book GPU time for S2 to S12 ahead of time. | Aniruddhan | The GPUs are unavailable for two working days in a week that needs them. |
| RK7 | External | The CS 5002 syllabus sets a due date earlier than the dates in this plan, or adds a deliverable. | Medium | Medium | Accept | We check the syllabus in the first week of classes and move milestones to match, and P3 can absorb one week. If we need more than that, we will agree with the advisor on what to cut from T17. | Daniel | The syllabus has a due date before the matching milestone in this plan. |
| RK8 | Technical | The probe research (T10) finds nothing useful. | Medium | Low | Accept | T10 is extra work beyond D0 to D2 and only the write-up in T17 depends on it, so we would report the result as it is. | Aniruddhan | By the end of S9, the probe does no better than chance on new examples. |
