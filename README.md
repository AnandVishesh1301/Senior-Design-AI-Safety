# Agent-to-Agent Authentication via Private Provenance Watermarking

CS 5001 final design report, Fall 2026, Dec 2, 2026  
Team AI Safety: Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh  
Advisor: Dr. Tianyu Jiang

This README is our final design report. It collects the user stories, the D0, D1 and D2 designs, the requirements, specification and test plan, the plan for CS 5002, and our essays and evidence, and every course document is one link away from here.

Contents

1. [Team Names and Project Abstract](#1-team-names-and-project-abstract)
2. [Project Description](#2-project-description)
3. [User Stories and Design Diagrams](#3-user-stories-and-design-diagrams)
4. [Project Tasks and Timeline](#4-project-tasks-and-timeline)
5. [ABET Concerns Essay](#5-abet-concerns-essay)
6. [PPT Slideshow](#6-ppt-slideshow)
7. [Self-Assessment Essays](#7-self-assessment-essays)
8. [Professional Biographies](#8-professional-biographies)
9. [Budget](#9-budget)
10. [Appendix](#10-appendix)

## 1. Team Names and Project Abstract

| Name | Role | Design components owned (D0 and D2) | CS 5002 tasks (Assignment 8 plan) |
|---|---|---|---|
| Daniel Vennemeyer | Team member | Watermarking Sampler, Verifier | T6, T7, T12, T13, T16, T17 |
| Vishesh Anand | Team member, holds the Wednesday one-on-ones with our advisor | Provenance Registry, Trust Policy Engine | T1, T4, T5, T8, T14, T15 |
| Aniruddhan Ramesh | Team member, presentation timekeeper | Key Manager, Context Gate | T2, T3, T9, T10, T11 |
| Dr. Tianyu Jiang | Advisor | | |

### Abstract

AI agents often act on requests from other agents without checking who wrote them, so an attacker can steer an agent by posing as a teammate. We designed a system that hides a private watermark in the tokens our agents write and checks it when an agent reads, so each part of a text gets one of five trust labels. Human writing stays Unknown, and everything runs on one machine.

## 2. Project Description

The full description is in the [Requirements Document](Requirements_Document.md), version 1.2, in [section 2, purpose and scope](Requirements_Document.md#2-purpose-and-scope) and [section 3, stakeholders and user goals](Requirements_Document.md#3-stakeholders-and-user-goals). This is a summary of those two sections.

AI agents tend to help and follow other agents whether or not they should, so an attacker can get an agent to act just by pretending to be one of its teammates. Our system lets an agent decide how much to trust a piece of text from a hidden, verifiable signal of who wrote it, rather than from what the text says about itself. When one of our agents writes, the system hides a signal in its token choices. When an agent is about to read text, the system checks for that signal and gives each part of the text one of five trust labels, which are Current Harness, Historical Agent, Same Organization, Revoked and Unknown.

The release we designed this fall is what we build and test in CS 5002 from Jan 11 to Apr 29, 2027. It covers the six D0 components (Watermarking Sampler, Key Manager, Provenance Registry, Verifier, Trust Policy Engine and Context Gate), the Configuration and Logging components and the revoke command, all running on one machine. [Requirements section 7](Requirements_Document.md#7-moscow-summary) lists what this release will not do, such as handling edited or paraphrased text, building key sharing and rotation, and running a central verification server.

Our primary stakeholder is the AI agent user, the person who deploys and pays for the agents, who wants their agents to trust only real collaborators with no extra work (US-01, US-02). The secondary stakeholder is the organization AI administrator, who wants agents to recognize content from inside the organization while users, projects and sessions stay separate, and who needs to revoke compromised or retired agents (US-03, US-04). The hidden stakeholders are the security or compliance auditor, who checks whether an agent relied on an authorized source without seeing private provenance data (US-04), the human content author, whose writing must never be marked as coming from a trusted agent without real evidence (US-05), and the frontier lab post-training team, who might one day train models to use the protocol and have no story in this release.

The [Technical Specification](Technical_Specification.md) says how we build it, and the [Test Plan](Test_Plan.md) says how we show it works. The [Ethics Statement](Ethics_Statement.md) covers privacy, security, licensing, attribution and our AI use.

## 3. User Stories and Design Diagrams

### User stories

Our five user stories, the use case UC-01 and the acceptance criteria are in [User_Stories.md](User_Stories.md), which is the text of our Assignment 4 submission (Sep 28, 2026).

US-01 and US-02 belong to the AI agent user. In US-01 the user's active agents recognize content from agents in the same active harness, so they cooperate without trusting unrelated agents, and its acceptance criterion AC-01.1 needs the label Current Harness. In US-02 earlier agent content resolves to locally stored provenance records, so the user's agents tell current collaborators apart from agents of earlier sessions, and AC-01.2 needs the label Historical Agent.

US-03 belongs to the organization AI administrator. The organization's agents recognize content from its authorized agents without revealing the organization or the author, and the label is Same Organization. US-03 has no acceptance criterion of its own, but REQ-12 attaches AC-01.3 to it while D2 and User_Stories.md tie AC-01.3 to US-05, and Requirements Q19 asks which story it belongs to.

US-04 belongs to the agent operator or security administrator, who can revoke trust in an agent or session without changing any text it already wrote, and AC-01.4 needs the label Revoked. US-05 belongs to the human content author, whose writing stays labeled human or Unknown unless there is enough provenance evidence otherwise, and AC-01.3 needs the label Unknown.

The use case UC-01 says it expands US-01 and US-02, and its exception flows are written UC-01 E1 (no signal can be checked) and UC-01 E2 (the record is revoked) so they are not confused with D2's edge cases E1 to E10.

### Design diagrams

We wrote three design documents this fall. D0 is the high-level design ([D0_High_Level_Design.pdf](Design_Diagrams/D0_High_Level_Design.pdf), also as [.docx](Design_Diagrams/D0_High_Level_Design.docx)). D1 ([D1_Detailed_Design.md](Design_Diagrams/D1_Detailed_Design.md), [PDF](Design_Diagrams/D1_Detailed_Design.pdf)) details the Provenance Registry and the Verifier's search. D2 ([D2_Detailed_Design.md](Design_Diagrams/D2_Detailed_Design.md)) details the Watermarking Sampler, Key Manager, Trust Policy Engine and Context Gate, the edge cases E1 to E10 and the design rationale. The markdown versions of D1 and D2 each carry a dated note at the top that says what in them is out of date and where the current version is.

The D0 figures below are the ones we submitted on Oct 2. They still show the right components and layers, but they show the interfaces from before D2 revised I1, I3, I5, I9 and I10, so [Technical Specification section 3](Technical_Specification.md#3-interfaces-and-data-formats) is the current version of every interface. Two numbers in them also differ from what D2 measured. Figure 3's length budget says 80 percent at 150 tokens and 97 percent at 200, while D2 measured 53 percent at 200 tokens and 89 percent at 300 on Qwen2.5-7B. Figure 2 says the prototype adds about 11 percent to writing time, while D2 says writing time is not measured yet, and Requirements Q15 asks which is right.

![D0 Figure 1, block diagram](Design_Diagrams/D0_Block_Diagram.png)

D0 Figure 1, block diagram. Blue boxes are components we build, gray dashed boxes are outside systems or people, and I1 to I12 are the interfaces. Source: [D0_Block_Diagram.drawio](Design_Diagrams/D0_Block_Diagram.drawio).

![D0 Figure 2, writing flow](Design_Diagrams/D0_Data_Flow_Flow_A_Writing.png)

D0 Figure 2, data flow A (writing). Source: [D0_Data_Flow_Diagram.drawio](Design_Diagrams/D0_Data_Flow_Diagram.drawio).

![D0 Figure 3, reading flow](Design_Diagrams/D0_Data_Flow_Flow_B_Reading.png)

D0 Figure 3, data flow B (reading).

![D1 Figure 1, Registry data model](Design_Diagrams/D1_Figure1_Data_Model.png)

D1 Figure 1, the Provenance Registry data model. D1's AgentRun and CodewordChunk are the agent_run and codeword_chunk tables in the Technical Specification. Source: [D1_Data_Model.html](Design_Diagrams/D1_Data_Model.html).

![D1 Figure 2, reading flow](Design_Diagrams/D1_Figure2_Reading_Flow.png)

D1 Figure 2, how incoming text gets a trust label. D1's text says agents in the same session are teammates, which was replaced on Oct 14, 2026 by agents in the same harness (Requirements Q4). Source: [D1_Call_Sequence.html](Design_Diagrams/D1_Call_Sequence.html).

![D2 Figure 1, run lifecycle](Design_Diagrams/D2_Figure1_Run_Lifecycle.png)

D2 Figure 1, the life of an agent run. Source: [D2_Run_Lifecycle.html](Design_Diagrams/D2_Run_Lifecycle.html).

![D2 Figure 2, reading errors](Design_Diagrams/D2_Figure2_Reading_Errors.png)

D2 Figure 2, how incoming text gets a trust label, with every error path. Every red path ends with the whole text labeled Unknown. Source: [D2_Reading_Errors.html](Design_Diagrams/D2_Reading_Errors.html).

The D1 and D2 figures are rendered with [render_figures.sh](Design_Diagrams/render_figures.sh) and [render_figures_d2.sh](Design_Diagrams/render_figures_d2.sh).

### Conventions

The IDs follow the [Requirements Document ID conventions](Requirements_Document.md#id-conventions). User stories are US-01 to US-05 and their acceptance criteria are AC-01.1 to AC-01.4. D0 calls the stories User story 1 to 5, and D1 and D2 write them US1 to US5 and AC1 to AC4. Requirements are REQ-01 to REQ-14, non-functional requirements are NFR-01 to NFR-08 and inherited constraints are CON-01 to CON-05. D2 had its own requirement IDs, and they map to ours as FR1 to REQ-06, FR2 to REQ-07, NFR1 split into NFR-01 for writing and NFR-02 for reading, NFR2 to NFR-08 and NFR3 to NFR-03, so D2's NFR2 is not our NFR-02. Interfaces are D0's I1 to I12, D0's decisions are DL1 to DL5, and E1 to E10 are D2's edge cases. Open questions are Q1 to Q19 and assumptions A1 to A4, in [Requirements section 9](Requirements_Document.md#9-assumptions-and-open-questions). A test case ID is the requirement's two-digit number followed by the case number, plus 200 for NFR IDs and 300 for CON IDs, so REQ-01's cases are TC-011 to TC-013 and CON-01's case is TC-311.

The trust labels are written Current Harness, Historical Agent, Same Organization, Revoked and Unknown in prose, and CURRENT_HARNESS, HISTORICAL_AGENT, SAME_ORGANIZATION, REVOKED and UNKNOWN in code, markers and test cases. The Trust Policy Engine applies them in a fixed order. A broken part is Unknown, a revoked run is Revoked, a run in the reader's own harness is Current Harness, any other run of the user's is Historical Agent, a part with the organization signal is Same Organization, and everything else is Unknown.

A run is one agent working in one harness session, with its own record in the Provenance Registry and its own hidden run ID. A harness is the software that runs one or more agents together on one task, and a teammate is an agent in the reader's own harness. A part is a stretch of a text that gets one trust label. The hidden run ID is the 32-bit number the watermark's private part carries, and it points to one record in the user's own Registry. Codeword pieces are three 16-bit numbers the Key Manager computes from a run's hidden run ID and the private key, which the Registry stores so the Verifier can search for the run without the Registry holding a key. A nonce is a number from 0 to 255 picked fresh for each message, so two messages from one run cannot be linked. The keys are the general key shared by every user, the organization key shared inside one organization and the private key held only by its owner. The scoring model is a local language model the Verifier uses to score token probabilities, and the text-only test is the Verifier's check without it. The full glossary is [Requirements section 4](Requirements_Document.md#4-glossary).

### Components

We use D2's component names everywhere. In running text the Watermarking Sampler is sometimes the Sampler and the Provenance Registry the Registry.

The Watermarking Sampler (owner Daniel) picks each next token so the text carries the run's hidden signal, and it gives every message a fresh nonce. The Key Manager (owner Aniruddhan) loads the key file, refuses a missing, broken or shared one, and gives keys only to the Sampler and the Verifier. It also computes each run's codeword pieces with a keyed hash.

The Provenance Registry (owner Vishesh) stores one record per run, found by its hidden run ID, in one SQLite file, along with each run's codeword pieces. The revoke command is a small command-line tool that an administrator runs with a hidden run ID to set that run's revoked flag.

The Verifier (owner Daniel) finds which run, if any, wrote each part of a text, and checks each part for the organization and general signals. When the scoring model, a key or the Registry is missing, it keeps going with less evidence and adds a warning to its result. The Trust Policy Engine (owner Vishesh) turns the Verifier's result into one trust label for each part using D2's six rules.

The Context Gate (owner Aniruddhan) makes sure the reading agent gets incoming text only with trust labels attached. It removes fake trust markers, sends the text to the Verifier within a time limit, wraps each part in a marker that shows only its label, and labels the whole text Unknown if any step fails. Our final deck's D0 slide no longer shows the Context Gate (Advisor_Feedback F2), and Requirements Q11 asks whether we removed it from the design or only from the slide. Until that is answered the design keeps the gate.

Configuration reads every setting once at start and stops the program with an error that names a missing or out-of-range setting. Logging writes one line per event with the time, component, code and hidden run ID, never a key, and it never raises.

### Requirements, specification and test plan

The [Requirements Document](Requirements_Document.md) ([PDF](Requirements_Document.pdf)) is version 1.2. The [Technical Specification](Technical_Specification.md) ([PDF](Technical_Specification.pdf)) is version 1.2 and traces to Requirements 1.2. The [Test Plan](Test_Plan.md) ([PDF](Test_Plan.pdf)) is version 1.1 and traces to both. On Dec 2 we brought these and D2 into agreement for this report. No requirement, test case or ID changed, the Spec matrix now starts each design element that belongs to one D2 component with that component's name, and the matrix rows for REQ-05, NFR-01, NFR-02 and NFR-03 now list D2 elements the 1.0 matrix had left out. The change logs at the top of each document list every change.

### Traceability matrix

This matrix is rebuilt from [Technical Specification section 6](Technical_Specification.md#6-traceability-matrix) and [Test Plan section 4](Test_Plan.md#4-test-cases), and the US rows come from D2's own traceability table. It has every one of our 27 requirement and constraint IDs and all 65 test cases. Must and Should requirements have three test cases each, and Could requirements and constraints have one. The design cells are copied from the Spec with their source tags, so each element says whether it comes from D0, D1 or D2. The US rows list the test cases of the requirement whose source story is that story, REQ-01 to REQ-05 for US-01 to US-05 ([Requirements ID conventions](Requirements_Document.md#id-conventions)), and in T16 Daniel also runs each story end to end against its acceptance criteria (Test Plan section 2), which is an acceptance run and not a test case.

| ID | Requirement | Legacy D2 ID | Design element (component names from D2, source D0/D1/D2) | Test cases |
|---|---|---|---|---|
| US-01 | Recognize text from agents in the same active harness (AC-01.1) | US1 | Watermarking Sampler message steps, Verifier verify (I9), Trust Policy Engine rule 3, Figure 2 (D2) | TC-011, TC-012, TC-013 (REQ-01) |
| US-02 | Match earlier agent text to stored records and label it Historical Agent (AC-01.2) | US2 | Provenance Registry add_chunks and lookup (I8), Trust Policy Engine rule 4, Figure 1 (D2) | TC-021, TC-022, TC-023 (REQ-02) |
| US-03 | Recognize text from the user's organization without revealing it | US3 | Key Manager organization key, Verifier organization check, Trust Policy Engine rule 5, E1 (D2) | TC-031, TC-032, TC-033 (REQ-03) |
| US-04 | Revoke a run without changing its text, and never label it Current Harness (AC-01.4) | US4 | Provenance Registry revoke (I12) and the revoke command, Trust Policy Engine rule 2, E9, Figure 1 (D2) | TC-041, TC-042, TC-043 (REQ-04) |
| US-05 | Keep human writing labeled Unknown, and accept a match only at a wrong-match chance of at most one in a billion (AC-01.3, DL5) | US5 | Verifier accept limits (D1), Trust Policy Engine rule 6, Context Gate trust marker (I11), E3 (D2) | TC-051, TC-052, TC-053 (REQ-05) |
| REQ-01 | Label a part Current Harness when a non-revoked run in the reader's harness wrote it, and the Verifier finds the exact run in at least 89 percent of 300-token Qwen2.5-7B texts (Must) | None. Source story US-01, D2 row US1 | Watermarking Sampler message steps (D2), Verifier search (D1), Trust Policy Engine rule 3 (D2) | TC-011, TC-012, TC-013 |
| REQ-02 | Historical Agent, never Current Harness, for the user's non-revoked runs in another harness, in 100 percent of texts where the run is found (Should) | None. D2 row US2 | Provenance Registry add_chunks and lookup (D1, D2), Trust Policy Engine rule 4 (D2) | TC-021, TC-022, TC-023 |
| REQ-03 | Same Organization at a plain-text chance of at most one in a million, and Unknown without the organization key (Should) | None. D2 row US3 | Key Manager organization key (D2), Verifier organization check (D2), Trust Policy Engine rule 5 (D2) | TC-031, TC-032, TC-033 |
| REQ-04 | Revoke by hidden run ID without changing text, then Revoked from the next read (Should) | None. D2 row US4 | Provenance Registry revoke and the revoke command (D1, D2), Trust Policy Engine rule 2, E9 (D2) | TC-041, TC-042, TC-043 |
| REQ-05 | Accept a match only at a false match chance of at most one in a billion and a confusion chance of at most one in a million, so human text stays Unknown (Must) | None. D2 row US5 | Verifier accept limits (D1), Trust Policy Engine rule 6 (D2), Context Gate trust marker (I11), E3 (D2), DL5 (D0) | TC-051, TC-052, TC-053 |
| REQ-06 | Label each part separately with 12-token edge trimming, and added text trusted in at most 28 percent of trials (Must) | FR1 | Verifier edge trimming, Context Gate receive step 5, E8 (D2), DL4 (D0) | TC-061, TC-062, TC-063 |
| REQ-07 | Never pass unlabeled text, and a Verifier failure, a timeout or a labeling failure labels the whole text Unknown, while a single broken part is labeled Unknown on its own (Must) | FR2 | Context Gate receive step 6, Figure 2 red paths, E3 and E7 (D2), I11 (D0) | TC-071, TC-072, TC-073 |
| REQ-08 | Remove fake trust markers before checking, in 100 percent of trials (Must) | None, new in Requirements 1.0 | Context Gate receive step 2, E8 (D2) | TC-081, TC-082, TC-083 |
| REQ-09 | An unused nonce from 0 to 255 for each message, and an error after 256 (Must) | None, new in Requirements 1.0 | Watermarking Sampler message step 1, E4, rationale 4 (D2) | TC-091, TC-092, TC-093 |
| REQ-10 | Keep writing without the private part when the Registry or private key is missing, and log why (Should) | None, new in Requirements 1.0 | Watermarking Sampler start_run, E6 (D2), I3 (D0) | TC-101, TC-102, TC-103 |
| REQ-11 | Text-only test plus a SCORER_UNAVAILABLE warning when the scoring model is down (Should) | None, new in Requirements 1.0 | Verifier fallback, E7 (D2), I7 (D0) | TC-111, TC-112, TC-113 |
| REQ-12 | The marker shows only the label, never IDs, records or keys (Should) | None, new in Requirements 1.0 | Context Gate marker (D2), I11 (D0) | TC-121, TC-122, TC-123 |
| REQ-13 | Report the general signal for auditors, and it never changes a label (Could) | None, new in Requirements 1.0 | Verifier general check, general_signal in the result, and the reverse check (D2) | TC-131 |
| REQ-14 | A linear probe flags risky Unknown text better than chance (Could, Planned) | None, new in Requirements 1.0 | Context Gate (D0), as the extension planned in Assignment 8 task T10 | TC-141 |
| NFR-01 | The Watermarking Sampler adds at most 2 percent to writing time (Should) | NFR1, writing half | Watermarking Sampler choose on the GPU (D2), Logging once per message, E10 (D2), D0 Figure 2 budget | TC-211, TC-212, TC-213 |
| NFR-02 | The Verifier takes at most 40 ms per checked token plus one scoring pass, with 100,000 stored runs (Should) | NFR1, reading half | Verifier search, Provenance Registry chunk_lookup index on chunk_pos and chunk_value (D1), Context Gate receive time limit, E7 (D2), D0 Figure 3 budget | TC-221, TC-222, TC-223 |
| NFR-03 | Keys go only to the Watermarking Sampler and Verifier, never into the Registry, the log or markers (Must) | NFR3 | Key Manager keys_for, Provenance Registry add_chunks, E1, rationale 3 (D2), D0 layers | TC-231, TC-232, TC-233 |
| NFR-04 | Refuse a missing, broken or shared key file, and never make up a key (Should) | None (Requirements ID conventions). Traced to D2 E1 | Key Manager load, E1 (D2) | TC-241, TC-242, TC-243 |
| NFR-05 | Unique hidden run IDs, all-or-nothing revoke, retry when locked (Should) | None (Requirements ID conventions). Traced to D2 E4 and E6 | Provenance Registry SQLite schema and API (D1), E4 and E6 (D2) | TC-251, TC-252, TC-253 |
| NFR-06 | One-command revoke, Revoked at the next read with no restart (Should) | None (Requirements ID conventions). Traced to the D2 revoke command | Provenance Registry and the revoke command, with the Provenance Registry checked on every read (D2) | TC-261, TC-262, TC-263 |
| NFR-07 | A bad setting stops the program with an error that names it (Could) | None, new in Requirements 1.0 | Configuration load_config, E1 (D2) | TC-271 |
| NFR-08 | One machine, free open models, one SQLite file, no server (Must) | NFR2 | Layered and pipeline patterns (D0), Provenance Registry SQLite file (D1), all eight D2 components as function calls in one process (D2) | TC-281, TC-282, TC-283 |
| CON-01 | Local only, with no server | None, inherited | Rejected microservices and client-server patterns (D0), Provenance Registry SQLite file (D1) | TC-311 |
| CON-02 | Free, open models and tools (conflicts with the Assignment 3 essay, Q12) | None, inherited | Build-versus-reuse table (D1), D0 Constraints | TC-321 |
| CON-03 | One machine with Cincy NLP lab GPUs | None, inherited | Hosting and hardware choice (D1), rationale 1 (D2) | TC-331 |
| CON-04 | Private data stays on the machine | None, inherited | Provenance layer (D0), Context Gate marker shows only the label (D2) | TC-341 |
| CON-05 | Three people, Jan 11 to Apr 29, 2027, about four hours a week each | None, inherited | Assignment 8 plan, Tables 1 and 2 | TC-351 |

We checked the matrix in both directions with a script on Dec 2. Every one of the 27 IDs names a design element and at least one test case, every test case in Test Plan section 4 names exactly one REQ, NFR or CON ID, and the Spec matrix and the Test Plan hold the same 65 test cases mapped to the same IDs, so there is no orphan in either direction at the level of IDs. Going from the design back to the requirements, D2's own reverse check found that every design element traces to a requirement except two. The general signal check changes no label, so D2 keeps it only for auditing, and REQ-13 now covers it. register_run can take a chosen ID, which D2 keeps only for tests. At the level of single clauses the check is less clean, and we left these gaps for the team to fix in CS 5002. No test case covers REQ-07's single broken part (SPAN_MALFORMED, E5), and no test case cites E5. The REQ-07 row in the Spec matrix also does not list Trust Policy Engine rule 1 or E5, which handle that broken part. Some test cases also cite a D2 edge case or interface that their requirement's matrix row does not list. These are E3 in TC-013 (REQ-01) and TC-223 (NFR-02), E6 in TC-023 (REQ-02), I12 in TC-043 (REQ-04) and TC-263 (NFR-06), E1 in TC-102 (REQ-10), E10 in TC-233 (NFR-03), and E2 and E9 in TC-262 (NFR-06). TC-241 to TC-243 do not check NFR-04's "never make up a key". TC-131 checks that the general signal never changes a label but not that it is reported. The Requirements Document verifies REQ-13 by Inspection and NFR-06 by Demonstration, while their test cases are automated tests. TC-023, a locked Registry case, may belong under NFR-05 rather than REQ-02. The Requirements 1.0 change log says NFR-07 and REQ-08 to REQ-14 are new but does not say where NFR-04 to NFR-06 came from.

## 4. Project Tasks and Timeline

Our plan for CS 5002 is the [Assignment 8 plan](Planning/Assignment8_Plan.md) ([PDF](Planning/Assignment8_Plan.pdf)), and the task list on its own is [Tasklist.md](Tasklist.md). The plan has 17 tasks, T1 to T17, and each of us owns five or six of them. The tasks build the components (T1, T2, T4, T6, T7, T8, T9) and the revoke tool (T5), design key sharing and rotation (T3), research a linear probe as a backup check on text labeled Unknown (T10), join both flows end to end (T11), test speed and edge cases (T12 to T15), validate the whole system against the user stories (T16), and write the CS 5002 final report and demo (T17). The critical path runs T1, then T4 and T6, then T7, T11, T15, T16 and T17.

The milestones are C1 to C16, the course deliverables, and M1 to M9, our own checkpoints in CS 5002. Our three major milestones are M4 (all components built, Feb 19, 2027), M7 (code freeze, Apr 2, 2027) and C16 (final submission, Apr 29, 2027), and each comes at the end of a protected week (P1, P2 and P3) with no new work planned, so a slip or a failed test has a week to be fixed. The plan also has a risk register, RK1 to RK8, in [plan section 6](Planning/Assignment8_Plan.md#6-risk-register).

All of these dates are in 2027. M1, settings and logging work, is on Friday, Jan 15, and Daniel checks it. M2, the writing side works, is on Friday, Jan 29, and M3, the reading side works, is on Friday, Feb 12, and teammates who do not own the task check both. M4, all components built, is on Friday, Feb 19, and Dr. Jiang checks it. M5, both flows run end to end, is on Friday, Mar 5, and teammates who do not own the task check it. M6, attack tests done and the probe result written, is on Friday, Mar 26, and Daniel checks it. M7, code freeze, is on Friday, Apr 2, and Dr. Jiang checks it. M8, system validated, is on Friday, Apr 9, and Vishesh checks it. M9, final report and demo ready, is on Friday, Apr 23, and Dr. Jiang checks it. C16, the CS 5002 final submission, is on Thursday, Apr 29, and the instructor and advisor check it.

### Changes since Oct 28, 2026

No task, owner, date or hour estimate has changed since we committed the plan on Oct 28, 2026, so Tables 1 and 2 below are as the plan has them. A few things around them have changed, and on Dec 2 we added a dated note to the top of the plan and of Tasklist.md that records them. T8 was also meant to settle whether a teammate is an agent in the same harness or in the same session, but that was settled on Oct 14, 2026 after we discussed it with Dr. Jiang (Requirements Q4), so T8 now only builds the label method. The plan uses D2's requirement IDs, which Requirements 1.0 renumbered as in section 3 above. T12 tests writing time against D2's 1 to 2 percent target, while NFR-01 now says at most 2 percent. On Nov 4 we fixed the plan's wording so it says the Context Gate, not the Verifier, labels Unknown. The milestone table in the plan still shows C8 as In Progress and C9 to C14 as Planned, as we wrote it on Oct 28, and Requirements Q18 asks which of C8 to C13 we submitted and on which dates.

### Table 1: Timeline

The last 20 percent of every task is buffer. A task starts only once everything under "Must finish first" is done, and until a component under "Uses" is ready the owner builds against a simple stand-in. Task names here are the short names from Table 2, and the full task descriptions are in [Tasklist.md](Tasklist.md). All dates are in 2027.

| ID | Task | Owner | Start | Finish | Days (work + buffer) | Must finish first | Uses | Critical path | Risks |
|---|---|---|---|---|---|---|---|---|---|
| T1 | Configuration and Logging | Vishesh | Mon, Jan 11 | Fri, Jan 15 | 4 + 1 | None | | Yes | |
| T2 | Key Manager | Aniruddhan | Mon, Jan 11 | Fri, Jan 22 | 8 + 2 | None | | | RK4 |
| T3 | Key sharing and rotation design | Aniruddhan | Mon, Jan 25 | Fri, Jan 29 | 4 + 1 | T2 | | | |
| T4 | Provenance Registry | Vishesh | Mon, Jan 18 | Fri, Jan 29 | 8 + 2 | T1 | | Yes | RK4 |
| T5 | Revoke command-line tool | Vishesh | Mon, Feb 22 | Fri, Feb 26 | 4 + 1 | T4 | | | |
| T6 | Watermarking Sampler | Daniel | Mon, Jan 18 | Fri, Jan 29 | 8 + 2 | T1 | T2, T4 | Yes | RK4, RK6 |
| T7 | Verifier | Daniel | Mon, Feb 1 | Fri, Feb 12 | 8 + 2 | T2, T4, T6 | | Yes | RK1, RK4, RK6 |
| T8 | Trust Policy Engine (the teammate question was settled Oct 14, 2026) | Vishesh | Mon, Feb 1 | Fri, Feb 12 | 8 + 2 | T1 | T7 | | RK4 |
| T9 | Context Gate | Aniruddhan | Mon, Feb 1 | Fri, Feb 12 | 8 + 2 | T1 | T7, T8 | | RK4 |
| T10 | Linear probe research | Aniruddhan | Mon, Mar 8 | Fri, Mar 26 | 8 + 2 | T9, T11 | | | RK1, RK6, RK8 |
| T11 | Integration of both flows | Aniruddhan | Mon, Feb 22 | Fri, Mar 5 | 8 + 2 | T2, T4, T6, T7, T8, T9 | | Yes | RK4, RK6 |
| T12 | Writing speed test | Daniel | Mon, Feb 22 | Fri, Feb 26 | 4 + 1 | T6 | | | RK6 |
| T13 | Reading speed test | Daniel | Mon, Mar 1 | Fri, Mar 5 | 4 + 1 | T4, T7, T9 | | | RK2, RK6 |
| T14 | Edge case tests, setup and storage | Vishesh | Mon, Mar 1 | Fri, Mar 5 | 4 + 1 | T1, T2, T4, T6, T7, T8 | | | |
| T15 | Edge case and attack tests, reading side | Vishesh | Mon, Mar 8 | Fri, Mar 26 | 8 + 2 | T5, T11 | | Yes | RK3 |
| T16 | System validation | Daniel | Mon, Apr 5 | Fri, Apr 9 | 4 + 1 | T12, T13, T14, T15 | | Yes | RK1, RK6 |
| T17 | Final report and demo | Daniel | Mon, Apr 12 | Fri, Apr 23 | 8 + 2 | T10, T16 | | Yes | RK7 |
| P1 | Protected week before M4, with no new work planned | All | Mon, Feb 15 | Fri, Feb 19 | 0 + 5 | | | | RK4 |
| P2 | Protected week before M7, with no new work planned | All | Mon, Mar 29 | Fri, Apr 2 | 0 + 5 | | | | RK3 |
| P3 | Protected week before C16, with no new work planned | All | Mon, Apr 26 | Thu, Apr 29 | 0 + 4 | | | | RK7 |

The same plan gives the weeks this way.

| Week | Aniruddhan | Vishesh | Daniel | Milestone checked at the end of the week |
|---|---|---|---|---|
| S1, Jan 11 to Jan 15 | T2 Key Manager | T1 Configuration and Logging | Helper hours only | M1 Settings and logging work |
| S2, Jan 18 to Jan 22 | T2 Key Manager | T4 Provenance Registry | T6 Watermarking Sampler | |
| S3, Jan 25 to Jan 29 | T3 Key sharing and rotation design | T4 Provenance Registry | T6 Watermarking Sampler | M2 Writing side works |
| S4, Feb 1 to Feb 5 | T9 Context Gate | T8 Trust Policy Engine | T7 Verifier | |
| S5, Feb 8 to Feb 12 | T9 Context Gate | T8 Trust Policy Engine | T7 Verifier | M3 Reading side works |
| S6, Feb 15 to Feb 19 | P1, protected week | P1, protected week | P1, protected week | M4 All components built (major) |
| S7, Feb 22 to Feb 26 | T11 Integration of both flows | T5 Revoke command-line tool | T12 Writing speed test | |
| S8, Mar 1 to Mar 5 | T11 Integration of both flows | T14 Edge case tests, setup and storage | T13 Reading speed test | M5 Both flows run end to end |
| S9, Mar 8 to Mar 12 | T10 Linear probe research | T15 Edge case and attack tests, reading side | Helper hours only | |
| S10, Mar 22 to Mar 26 | T10 Linear probe research | T15 Edge case and attack tests, reading side | Helper hours only | M6 Attack tests done and probe result written |
| S11, Mar 29 to Apr 2 | P2, protected week | P2, protected week | P2, protected week | M7 Code freeze (major) |
| S12, Apr 5 to Apr 9 | Helper hours only | Helper hours only | T16 System validation | M8 System validated |
| S13, Apr 12 to Apr 16 | Helper hours only | Helper hours only | T17 Final report and demo | |
| S14, Apr 19 to Apr 23 | Helper hours only | Helper hours only | T17 Final report and demo | M9 Final report and demo ready |
| S15, Apr 26 to Apr 29 | P3, protected week | P3, protected week | P3, protected week | C16 CS 5002 final submission (major) |

Spring break, Mar 15 to 21, 2027, is not one of S1 to S15, so T10 and T15 pause over it.

### Table 2: Effort Matrix

For each task the owner estimated a best, likely and worst case in hours and combined them as (best + 4 x likely + worst) / 6, and that number is the owner's entry, marked here with an asterisk. The other two of us put 0 to 3 helper hours into most tasks. These are planned spring hours for CS 5002, which the plan calls about four hours a week each, and they are not the hours we spent this fall.

| ID | Task | Owner | Best / Likely / Worst | Aniruddhan | Vishesh | Daniel | Total |
|---|---|---|---|---:|---:|---:|---:|
| T1 | Configuration and Logging | Vishesh | 3 / 5 / 10 | 1 | 5.5* | 1 | 7.5 |
| T2 | Key Manager | Aniruddhan | 5 / 8 / 14 | 8.5* | 1 | 1 | 10.5 |
| T3 | Key sharing and rotation design | Aniruddhan | 3 / 5 / 10 | 5.5* | 1 | 0 | 6.5 |
| T4 | Provenance Registry | Vishesh | 6 / 9 / 15 | 1 | 9.5* | 1 | 11.5 |
| T5 | Revoke command-line tool | Vishesh | 2 / 4 / 7 | 1 | 4.2* | 0 | 5.2 |
| T6 | Watermarking Sampler | Daniel | 6 / 10 / 18 | 1 | 1 | 10.7* | 12.7 |
| T7 | Verifier | Daniel | 7 / 11 / 20 | 1 | 2 | 11.8* | 14.8 |
| T8 | Trust Policy Engine | Vishesh | 5 / 8 / 13 | 2 | 8.3* | 0 | 10.3 |
| T9 | Context Gate | Aniruddhan | 5 / 8 / 14 | 8.5* | 2 | 1 | 11.5 |
| T10 | Linear probe research | Aniruddhan | 6 / 10 / 20 | 11* | 0 | 2 | 13 |
| T11 | Integration of both flows | Aniruddhan | 6 / 10 / 18 | 10.7* | 3 | 3 | 16.7 |
| T12 | Writing speed test | Daniel | 3 / 5 / 9 | 0 | 0 | 5.3* | 5.3 |
| T13 | Reading speed test | Daniel | 3 / 5 / 10 | 0 | 1 | 5.5* | 6.5 |
| T14 | Edge case tests, setup and storage | Vishesh | 4 / 6 / 10 | 2 | 6.3* | 0 | 8.3 |
| T15 | Edge case and attack tests, reading side | Vishesh | 4 / 7 / 12 | 2 | 7.3* | 0 | 9.3 |
| T16 | System validation | Daniel | 5 / 8 / 14 | 2 | 2 | 8.5* | 12.5 |
| T17 | Final report and demo | Daniel | 4 / 6 / 10 | 3 | 3 | 6.3* | 12.3 |
| | Total hours | | | 60.2 | 57.1 | 57.1 | 174.4 |
| | Share of total | | | 34.5% | 32.7% | 32.7% | 100% |

Aniruddhan has about 3 hours more than the others because he owns T10 and T11. The plan says we will compare logged hours with this table at M4, and if Aniruddhan is more than 10 percent above either teammate, Daniel takes about 1.5 of the T10 hours and Vishesh about 1.5 of Aniruddhan's T17 hours.

### Readiness for CS 5002

Requirements Q10 asks whether the watermark does better than simpler options such as signing each message or keeping a log of what our agents wrote. Dr. Jiang raised it with Vishesh on Oct 21, 2026, Aniruddhan owns it, and it is open item F1 in [Advisor_Feedback.md](Presentation/Advisor_Feedback.md), which was expected to close today, Dec 2. On Dec 2 we found no write-up of the comparison in the repository. We think Q10 is the least certain part of the design. We rank it above the 53 percent exact-run recovery at 200 tokens (RK1) and the 28 percent added-text trust (Q5, RK3), because those two are measured in D2 and already have tasks and risks in the plan (T7 and RK1, T15 and RK3), while Q10 decides whether the watermark is needed at all and is not measured yet. The roadblock review in our Oct 22 prototype snapshot (commit b8c2eff on [aniruddh/ppw-harness](https://github.com/AnandVishesh1301/Senior-Design-AI-Safety/tree/aniruddh/ppw-harness)) also found that nothing so far shows the watermark beating a sender allowlist, signatures or an owner-side log.

The plan to resolve it uses the metadata-loss benchmark in that snapshot (scripts/hop_bench.py). It strips the sender from watermarked and plain texts, passes them through hops such as excerpts, word edits and paraphrase, and compares the watermark with a MAC over each message, a MAC over each sentence and a keyed log of word 8-grams. So far it has had only a smoke run with 8 texts on Qwen2.5-0.5B, which its log says is far too few to conclude anything. Aniruddhan runs it at full size on Qwen2.5-7B and reads it by the rule the log wrote down on Oct 22 before any real run. The watermark counts as better only on a hop where it attributes the text to the right run and both the sentence MAC and the n-gram log do not, with intervals that do not overlap. If there is no such hop, we narrow the claim to storage and to the false-match guarantee and report it that way. Then we go over the result and the watermarking implementation with Dr. Jiang to close F1, and record the outcome in Q10 and the Requirements change log. It does not have a new date yet.

The other open questions the build depends on have owners and dates in [Requirements section 9](Requirements_Document.md#9-assumptions-and-open-questions).

| ID | Open question | Owner | Date |
|---|---|---|---|
| Q1 | How long the Context Gate waits for the Verifier | Daniel | Mar 5, 2027 (T13) |
| Q2 | Whether the direct search is fast enough at 100,000 runs | Daniel | Mar 5, 2027 (T13) |
| Q3 | How users receive the organization key and how a leaked key is replaced | Aniruddhan | Jan 29, 2027 (T3) |
| Q5 | How to get added-text trust below 28 percent | Daniel | Apr 2, 2027 (P2, RK3) |
| Q6 | How many times the Registry retries a locked file | Vishesh | Jan 29, 2027 (T4) |
| Q7 | Part positions in tokens (D1) or characters (D2) | Aniruddhan | Feb 12, 2027 (T9) |
| Q10 | Watermark against signing and logging | Aniruddhan | Not set |
| Q11 | Whether the Context Gate was removed from the design or only from slide 5 | Aniruddhan | Not set |
| Q12 | Which version of CON-02 is true, given the essay's personal API credits | Aniruddhan | Not set |
| Q13 | Whether the essay's Legal and Social constraints become CON IDs | Aniruddhan | Not set |
| Q14 | Whether slide 6's authority attribute is part of the design | Aniruddhan | Not set |
| Q15 | Whether D0's 11 percent writing overhead was measured | Aniruddhan | Not set |
| Q16 | Whether the Nov 11 walkthrough with Dr. Jiang happened and what it changed | Aniruddhan | Not set |
| Q17 | Where the Week 7 peer review notes are | Aniruddhan | Not set |
| Q18 | Which of C8 to C13 we submitted and when | Aniruddhan | Not set |
| Q19 | Whether AC-01.3 belongs to US-03, as REQ-12 cites it, or to US-05, as D2 and User_Stories.md have it | Aniruddhan | Not set |

Q11 bears on the build because T9 builds the Context Gate from Feb 1, and REQ-07, REQ-08 and REQ-12 depend on it. After Q10, Q11 matters most for the build.

## 5. ABET Concerns Essay

Our Assignment 3 constraints essay (due Sep 18, 2026, Week 4) is [Essays/ABET_Concerns_Essay.md](Essays/ABET_Concerns_Essay.md), "Agent-to-Agent Safety Protocol", which lists all three of us. It describes the project as an agent-to-agent protocol and a harness that tracks communication, detects suspicious propagation of goals between agents and intervenes before misaligned goals lead to real-world actions.

On security, the essay says the system has to tell legitimate delegation apart from instructions another agent introduced, so the harness has to keep the origin and chain of agent-to-agent messages, and because an unsafe action may be irreversible once it reaches an outside tool, the prototype has to stop suspicious requests before they trigger file access, network calls, code execution or more delegation. On economics, it says multi-agent experiments need repeated inference across several models and agents, so most development and large-scale testing would use locally runnable open models such as Llama 3.1 8B or Qwen2.5-7B, "funded through personal API credits", with frontier models such as Claude and GPT-5 kept for a validation set, and the safety mechanism should not depend on one proprietary model. On legal limits, it says that because our experiments may involve agents writing malicious instructions or attempting unauthorized actions, all testing has to happen in sandboxed environments and not on production systems or third-party services we are not authorized to use. On social limits, it says the protocol is meant for developers and researchers building multi-agent systems, and before real deployment it would need testing with outside users to see whether it disrupts collaboration or gives too many false positives. It names one trade-off, between security and usability, where a more sensitive detector catches more misaligned goals but raises more false positives.

On Dec 2 we compared the Assignment 3 essay with our inherited constraints (Requirements Q9). CON-01 and CON-03 match it only in part, CON-04 and CON-05 are not in it, and CON-02, which allows only free tools and no paid services, does not match its plan for personal API credits and frontier-model validation (Q12). The essay's Legal and Social constraints are not among CON-01 to CON-05 (Q13).

### Ethics, privacy and licensing

Our [Ethics and Responsible-Use Statement](Ethics_Statement.md) ([PDF](Ethics_Statement.pdf)) is the Assignment 11 statement, version 1.0, Nov 11, 2026. On privacy, the system has no user accounts and stores no message text, names or email addresses. Incoming text, which can include human writing, is held only in memory while it is checked, and the operator turns everything on through the configuration file, since the key file, Registry file, log folder and reader harness ID have no defaults. Unknown is the same label for human writing and for text with no watermark, so the system never calls a person's writing AI-generated. We delete the key files and Registry files from the lab machine when the project ends on Apr 29, 2027, which removes every link from a text to a run.

On security, the design has no accounts, passwords or network endpoints, because every component is a function call in one process on one machine. The only server in our code is the vLLM server our experiment scripts start, which binds 127.0.0.1 and makes a new random API key each time it starts. On Nov 11, 2026 we searched every commit on all branches for credentials and found none. On licensing, our code is MIT ([LICENSE](LICENSE)), [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) lists all 224 packages in our lock files, and [NOTICE](NOTICE) has the attributions. We keep three weak copyleft packages because we install them unmodified and never ship their files, we use models with research-only or provider licenses only for research inside the lab, and we keep ELI5, which has no license on its card, inside the lab.

### AI-use disclosure

The course policy says generative AI tools may be used for drafting and code assistance but not for the design decisions or written analysis that are assessed. All three of us used Claude, and [Ethics Statement section 5](Ethics_Statement.md#5-ai-use-disclosure) lists every use. Aniruddhan used Claude Code to draft and edit the Assignment 8 plan, the Week 9 documents and the ethics statement, to implement the prototype on aniruddh/ppw-harness and run its experiments, and to find and summarize related papers. Vishesh used Claude Code to implement the vLLM serving stack and the sandbox, probe and scaling pipelines, and to draft version 1.1 of the Week 9 documents after the advisor review. Daniel used Claude to draft and edit his sections of the course documents, to write and debug experiment code and to explain watermarking papers. Each use lists how we checked it, by reading and editing every sentence, checking numbers against D2, and keeping code only after its tests passed.

The statement says we made every design decision ourselves. The work log in the Oct 22 prototype snapshot records one place where that is not exact. For four details D1 left open, Aniruddhan told the agent to pick whatever was best, and it picked a 32-bit hidden run ID, codeword pieces computed by the Key Manager and only stored by the Provenance Registry, an 8-bit nonce per message, and it kept D1's reading of a session as one stretch of work inside a harness. We then kept these in the Technical Specification. The same log records that on Oct 21 Aniruddhan started an AI workflow to draft Assignment 7 (D2) on a local branch.

We also used Claude Code to assemble this report on Dec 2, 2026. It read our course documents, the git history and the dates of our files, brought the requirement IDs, component names and test case IDs into agreement across the Requirements Document, D2, the Technical Specification and the Test Plan, and drafted this README from them. Where a fact was missing it did not write one, and we left out what we could not confirm.

## 6. PPT Slideshow

The final deck is [Team_AI_Safety_Presentation_Final.pptx](Presentation/Team_AI_Safety_Presentation_Final.pptx) ([PDF](Presentation/Team_AI_Safety_Presentation_Final.pdf)), our Assignment 13 presentation. The Assignment 12 draft is [Fall_Design_Presentation_Draft.pptx](Presentation/Fall_Design_Presentation_Draft.pptx) ([PDF](Presentation/Fall_Design_Presentation_Draft.pdf)), and Dr. Jiang's review of it and our changes are in [Advisor_Feedback.md](Presentation/Advisor_Feedback.md) ([PDF](Presentation/Advisor_Feedback.pdf)). The speakers, hand-off lines, anticipated questions and rehearsal log are in [Run_Sheet.md](Presentation/Run_Sheet.md).

Daniel presented slides 1 to 4 (title, team and advisor, abstract, user stories), Aniruddhan presented slides 5 to 7 (the D0 system design, an example with a poisoned SOUL.md file, and the major constraints), and Vishesh presented slides 8 to 11 (progress, what we expect by the end of term, division of work, and the demo we expect at Expo). We rehearsed twice on Nov 18, 2026. The first full run took 13:00, 3 minutes over the limit, so we cut down what we said on each slide, and the second run was the recorded video at 10:24, with Daniel at 4:14, Aniruddhan at 3:39 and Vishesh at 2:31. We recorded with OBS, and the link is on SharePoint.

Dr. Jiang reviewed draft 1 by email on Nov 18 and replied "Presentation looks fine. Lets talk about the watermarking implementation again later." He asked for no slide changes. We made four changes of our own between the draft and the final, logged as F2 to F5. The main one removed the Context Gate box from the D0 diagram on slide 5, which Requirements Q11 now asks about. Slide 6 shows provenance tags with an authority attribute, which our trust marker design does not have, and Q14 asks whether it is part of the design. The speaker notes on slide 8 say our design documents run up to the test plan on Nov 12, and git shows the test plan was committed on Nov 11 and 12, 2026.

## 7. Self-Assessment Essays

[Essays/Self_Assessment_Ramesh.md](Essays/Self_Assessment_Ramesh.md) is Aniruddhan's essay. It describes his part of the design (the Key Manager and the Context Gate), his dated work from the Oct 22 prototype through the Nov 18 and 19 presentation commits, what the prototype log shows about which choices the agent made, and his five CS 5002 tasks.

[Essays/Self_Assessment_Vennemeyer.md](Essays/Self_Assessment_Vennemeyer.md) is Daniel's essay. It covers the PPW-1 and PPW-2 prototype he built from Sep 29 to Oct 1, the measurements that set REQ-05, REQ-06 and D0's budgets, and his CS 5002 tasks.

[Essays/Self_Assessment_Anand.md](Essays/Self_Assessment_Anand.md) is Vishesh's essay. It covers the Provenance Registry and Trust Policy Engine he owns, the team repository he set up on Oct 6 and 7, his one-on-ones with Dr. Jiang and what they changed, and his CS 5002 tasks.

## 8. Professional Biographies

[Bios/Ramesh.md](Bios/Ramesh.md). Aniruddhan Ramesh is a fifth-year CS major with a math minor at the University of Cincinnati, graduating spring 2027, who has worked as an ML engineer intern at Oumi, an ML intern at Kinetic Vision, a software engineering intern at Phillips Edison and a part-time software engineer at the iCDCU lab, and who looked for a capstone on an empirical AI safety problem.

[Bios/Vennemeyer.md](Bios/Vennemeyer.md). Daniel Vennemeyer is a Computer Science and Mathematics student whose research is in AI safety, including work on LLM sycophancy as a research assistant with the Cincinnati NLP Group, and who was a MATS research fellow in summer 2026.

[Bios/Anand.md](Bios/Anand.md). Vishesh Anand is a senior CS major graduating April 2027 and a research assistant in the CincyNLP Lab with Dr. Jiang, working on mechanistic interpretability, who did EleutherAI's SOAR program in summer 2026 and three terms at Kinetic Vision, and who looked for a capstone in AI safety or the infrastructure behind it.

## 9. Budget

We have had no expenses to date.

| Donated item | Source | Value |
|---|---|---|
| GPU time on the Cincy NLP lab's GPU nodes, which run the writing model and the scoring model for our prototype and experiments (CON-03) | Cincy NLP lab GPU nodes | Not priced, since the lab does not bill us for it |

Every model and tool in our design is free and open, as CON-02 requires (Technical Specification section 4), so the design itself needs no paid service. Requirements Q12 records that our Assignment 3 constraints essay (due Sep 18, Week 4) planned personal API credits for frontier-model validation, and we have not spent any.

## 10. Appendix

### References

These are the papers and sources that our [Ethics Statement attribution list](Ethics_Statement.md#4-attribution-list) and [NOTICE](NOTICE) name. Our [papers/INDEX.md](papers/INDEX.md) has no entries yet.

1. Prompt Infection, arXiv 2410.07283. Our agent name tag follows it.
2. KGW watermark, arXiv 2301.10226. Our human-text control follows it.
3. Hines et al. 2024. Our datamarking defense follows it.
4. ORBIT, arXiv 2609.33102, appendix H, and https://github.com/wlanderson0/orbit (Apache-2.0). Our monitor prompts are ported from it.
5. mindvirus-viruschain, https://github.com/frotaur/mindvirus-viruschain (MIT). Our sandbox payloads, agent templates and judge rubric come from it.
6. Datasets. C4 realnewslike, ELI5, MBPP, GSM8K and Hermes function calling v1, with their licenses in [Ethics Statement section 3](Ethics_Statement.md#3-licensing-summary).
7. Libraries. Every library we use, with its license, is in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

### Repository links

The team repository is https://github.com/AnandVishesh1301/Senior-Design-AI-Safety. The branches that hold our fall work are main, [aniruddh/ppw-harness](https://github.com/AnandVishesh1301/Senior-Design-AI-Safety/tree/aniruddh/ppw-harness) (the Oct 22 prototype snapshot, not meant to be merged), [vishesh/a9-advisor-review](https://github.com/AnandVishesh1301/Senior-Design-AI-Safety/tree/vishesh/a9-advisor-review) (Requirements and Specification 1.1), and [docs/assignment12](https://github.com/AnandVishesh1301/Senior-Design-AI-Safety/tree/docs/assignment12) and [docs/assignment13](https://github.com/AnandVishesh1301/Senior-Design-AI-Safety/tree/docs/assignment13) (the decks).

| Document | Files |
|---|---|
| User stories (Assignment 4) | [User_Stories.md](User_Stories.md) |
| D0 high-level design (Assignment 5) | [PDF](Design_Diagrams/D0_High_Level_Design.pdf), [DOCX](Design_Diagrams/D0_High_Level_Design.docx) |
| D1 detailed design (Assignment 6) | [Markdown](Design_Diagrams/D1_Detailed_Design.md), [PDF](Design_Diagrams/D1_Detailed_Design.pdf) |
| D2 detailed design (Assignment 7) | [Markdown](Design_Diagrams/D2_Detailed_Design.md) |
| Task list, milestones, timeline and effort matrix (Assignment 8) | [Tasklist.md](Tasklist.md), [Assignment8_Plan.md](Planning/Assignment8_Plan.md), [PDF](Planning/Assignment8_Plan.pdf) |
| Requirements Document (Assignment 9) | [Markdown](Requirements_Document.md), [PDF](Requirements_Document.pdf) |
| Technical Specification (Assignment 9) | [Markdown](Technical_Specification.md), [PDF](Technical_Specification.pdf) |
| Test and validation plan (Assignment 10) | [Markdown](Test_Plan.md), [PDF](Test_Plan.pdf) |
| Ethics and responsible-use statement (Assignment 11) | [Markdown](Ethics_Statement.md), [PDF](Ethics_Statement.pdf) |
| Presentation draft and advisor feedback (Assignment 12) | [Draft PPTX](Presentation/Fall_Design_Presentation_Draft.pptx), [Draft PDF](Presentation/Fall_Design_Presentation_Draft.pdf), [Advisor_Feedback.md](Presentation/Advisor_Feedback.md), [PDF](Presentation/Advisor_Feedback.pdf) |
| Final presentation and run sheet (Assignment 13) | [PPTX](Presentation/Team_AI_Safety_Presentation_Final.pptx), [PDF](Presentation/Team_AI_Safety_Presentation_Final.pdf), [Run_Sheet.md](Presentation/Run_Sheet.md) |
| Constraints essay (Assignment 3) | [ABET_Concerns_Essay.md](Essays/ABET_Concerns_Essay.md) |
| PDF build files | [Planning/](Planning/) holds the Typst build file for each PDF |

### Meeting notes

This table has every meeting we have a record of. Only the Oct 14 and Oct 21 one-on-ones and the Nov 18 email review are recorded as having happened with Dr. Jiang, and Vishesh was the team member in all three.

| Date | Who | What happened | Source |
|---|---|---|---|
| Wednesdays, Aug 26 to Dec 2, 2026, 5 to 7 pm | Senior Design class | A recurring class block in Arts and Sciences Hall on Aniruddhan's Google Calendar, read on Dec 2, 2026. It shows when class was scheduled, not who attended. | Aniruddhan's Google Calendar |
| Week 7 in the plan, date not recorded | Our team and a peer team | In-class peer review of D2 (C7). D2 says the notes are in Peer_Review_Notes.md, which is not in the repository (Q17). | [Assignment 8 plan, C7 row](Planning/Assignment8_Plan.md#2-milestones-list-official-assignment-6) |
| Regular Wednesdays, other dates not recorded | Vishesh and Dr. Jiang | One-on-one progress and design updates. | [Spec section 7](Technical_Specification.md#7-advisor-review-record) |
| Oct 14, 2026 | Vishesh and Dr. Jiang | Whether a teammate means the same session or the same harness, and his concern that short messages carry little signal. A teammate now means the same harness and Q4 is closed. D2 gave the private part 80 percent of positions, which raised exact-run recovery at 200 tokens from 14 to 53 percent, and REQ-01 is measured on 300-token texts. The prototype's LOG.md dates the 80 percent measurement to Oct 21. | [Spec section 7](Technical_Specification.md#7-advisor-review-record) |
| Oct 21, 2026 | Vishesh and Dr. Jiang | Whether the watermark does better than signing messages or keeping a log. This added Q10, and the prototype tests now compare against those options. | [Spec section 7](Technical_Specification.md#7-advisor-review-record) |
| Oct 22, 2026 | Aniruddhan with a ten-agent AI review workflow, not a human meeting | Roadblock review of the prototype harness | [docs/roadblocks-2026-10-22.md on aniruddh/ppw-harness](https://github.com/AnandVishesh1301/Senior-Design-AI-Safety/blob/aniruddh/ppw-harness/docs/roadblocks-2026-10-22.md) |
| Nov 11, 2026, listed as scheduled | Our team and Dr. Jiang | A planned walkthrough of the Requirements Document, Technical Specification and traceability matrix. No record shows that it took place (Q16). | [Spec section 7](Technical_Specification.md#7-advisor-review-record) |
| Nov 18, 2026 | Dr. Jiang and Vishesh, by email | Review of presentation draft 1. Reply: "Presentation looks fine. Lets talk about the watermarking implementation again later." | [Advisor_Feedback.md](Presentation/Advisor_Feedback.md) |
| Nov 18, 2026 | Daniel, Vishesh, Aniruddhan | Rehearsal 1, the first full run, 13:00 | [Run_Sheet.md section 4](Presentation/Run_Sheet.md#4-rehearsal-log) |
| Nov 18, 2026 | Daniel, Vishesh, Aniruddhan | Rehearsal 2 and the recorded video, 10:24 | [Run_Sheet.md section 4](Presentation/Run_Sheet.md#4-rehearsal-log) |
| Dec 2, 2026, expected | Our team (owner Aniruddhan) and Dr. Jiang | Go over the watermarking implementation and the comparison with signing and logging (F1). | [Advisor_Feedback.md section 4](Presentation/Advisor_Feedback.md#4-open-items) |

### Effort evidence

Each of us keeps a design notebook with one entry per week, [notebooks/ramesh_notebook.md](notebooks/ramesh_notebook.md), [notebooks/vennemeyer_notebook.md](notebooks/vennemeyer_notebook.md) and [notebooks/anand_notebook.md](notebooks/anand_notebook.md). Aniruddhan's notebook is written, and every entry in it is labeled reconstructed. Daniel's notebook is written with his own per-week hours. Vishesh's notebook is written, and every entry in it is labeled reconstructed. None of us kept an hour log this fall, so the hours below are not measured. Aniruddhan's and Vishesh's come from the team's own estimate, given on Dec 2, 2026, of about 10 hours a week each, and Daniel's are his own per-week figures from his notebook. The Table 2 effort matrix is planned spring work, so we do not reuse it here. Commit counts show output and not time, and Claude Code wrote much of the code (section 5).

The tables give each member's hours and evidence by course week, where Week 1 starts Mon Aug 24, 2026. Our team repository starts on Oct 6, 2026, so for Weeks 1 to 6 the evidence is due dates, local file dates and commits in our own earlier repositories. Some changes were committed on two branches, and we count each of them once.

Aniruddhan Ramesh (git author aniruddh-alt)

| Week | Dates | Hours | Evidence |
|---|---|---|---|
| 1 | Aug 24 to Aug 30 | 10, estimated | Nothing dated in this week |
| 2 | Aug 31 to Sep 6 | 10, estimated | Professional biography (C1, due Sep 2), local drafts dated Sep 2, [Bios/Ramesh.md](Bios/Ramesh.md) |
| 3 | Sep 7 to Sep 13 | 10, estimated | Commits cc42b77 and 3cd4371 in aniruddh-alt/senior-design, Sep 9 (C2) |
| 4 | Sep 14 to Sep 20 | 10, estimated | Team constraints essay (C3, due Sep 18) lists all three of us, local notes dated Sep 16 and Sep 19, team contract PDF dated Sep 18 |
| 5 | Sep 21 to Sep 27 | 10, estimated | Nothing dated in this week |
| 6 | Sep 28 to Oct 4 | 10, estimated | User stories (C4, Sep 28), local files dated Sep 29, D0 (C5, Oct 2) names him owner of the Key Manager and Context Gate |
| 7 | Oct 5 to Oct 11 | 10, estimated | No commit. D1 (C6, Oct 8). The prototype log says D1 was written on a local branch but gives no date. |
| 8 | Oct 12 to Oct 18 | 10, estimated | D2 (C7, Oct 14) names him owner of the Key Manager and Context Gate, local files dated Oct 14 |
| 9 | Oct 19 to Oct 25 | 10, estimated | Prototype snapshot b8c2eff, Oct 22, with LOG.md, gap analysis and roadblock review |
| 10 | Oct 26 to Nov 1 | 10, estimated | Assignment 8 plan and task list, 2d4dc87 (same change as f9802a1), Oct 28 |
| 11 | Nov 2 to Nov 8 | 10, estimated | Requirements and Specification 1.0 with the design documents, 3cee31c, Nov 4 |
| 12 | Nov 9 to Nov 15 | 10, estimated | Ethics statement, 7998778, e01303a, 782ac81 and 9f155c9 (Nov 11). Test plan, 8585319 (Nov 11), dbc04fc and 23d4ad5 (Nov 12) |
| 13 | Nov 16 to Nov 22 | 10, estimated | 19 commits on Nov 18 and 19 (the decks, the advisor feedback file and the run sheet), both rehearsals, presented slides 5 to 7 (3:39) |
| 14 | Nov 23 to Nov 29 | 10, estimated | Nothing dated in this week |
| Total | | 140, estimated | |

Vishesh Anand (git author Vishesh)

| Week | Dates | Hours | Evidence |
|---|---|---|---|
| 1 | Aug 24 to Aug 30 | 10, estimated | Nothing dated in this week |
| 2 | Aug 31 to Sep 6 | 10, estimated | Professional biography (C1), [Bios/Anand.md](Bios/Anand.md) |
| 3 | Sep 7 to Sep 13 | 10, estimated | Nothing dated in this week |
| 4 | Sep 14 to Sep 20 | 10, estimated | Team constraints essay (C3) lists all three of us |
| 5 | Sep 21 to Sep 27 | 10, estimated | Nothing dated in this week |
| 6 | Sep 28 to Oct 4 | 10, estimated | User stories (C4), D0 (C5) names him owner of the Provenance Registry and Trust Policy Engine, research note db3c47f (Sep 30) and D0 write-up 3b3d1aa (Oct 2), both in Daniel-Vennemeyer/NLD-2.0 |
| 7 | Oct 5 to Oct 11 | 10, estimated | Created the team repository and made 26 commits on Oct 6 and 7, starting with 04f305f (scaffold, vLLM serving stack, PPW watermark core, mind-virus sandbox and probe monitor, PPW sampler and scaling pipelines) |
| 8 | Oct 12 to Oct 18 | 10, estimated | One-on-one with Dr. Jiang, Oct 14. D2 (C7) names him owner of the Provenance Registry and Trust Policy Engine |
| 9 | Oct 19 to Oct 25 | 10, estimated | One-on-one with Dr. Jiang, Oct 21 |
| 10 | Oct 26 to Nov 1 | 10, estimated | Nothing dated in this week |
| 11 | Nov 2 to Nov 8 | 10, estimated | Nothing dated in this week |
| 12 | Nov 9 to Nov 15 | 10, estimated | Requirements and Specification 1.1, c033623, Nov 11, on vishesh/a9-advisor-review. Git records the author as Claude, and both change logs credit Vishesh. |
| 13 | Nov 16 to Nov 22 | 10, estimated | Attendee of Dr. Jiang's email review, Nov 18, both rehearsals, presented slides 8 to 11 (2:31) |
| 14 | Nov 23 to Nov 29 | 10, estimated | Advisor assessment meeting with Dr. Jiang, Nov 25 |
| Total | | 140, estimated | |

Daniel Vennemeyer

| Week | Dates | Hours | Evidence |
|---|---|---|---|
| 1 | Aug 24 to Aug 30 | 0 | Not yet enrolled; added the course at the end of the week |
| 2 | Aug 31 to Sep 6 | 9 | Professional biography (C1), [Bios/Vennemeyer.md](Bios/Vennemeyer.md), whose "Project Sought" section proposes the agent trust protocol direction |
| 3 | Sep 7 to Sep 13 | 9 | Commits d3629ee and a613c38 (Sep 9) in Daniel-Vennemeyer/senior-design (C2) |
| 4 | Sep 14 to Sep 20 | 10 | Team constraints essay (C3) lists all three of us |
| 5 | Sep 21 to Sep 27 | 6 | Watermarking background reading, no dated file |
| 6 | Sep 28 to Oct 4 | 32 | PPW prototype in Daniel-Vennemeyer/auth-watermarking: 3e34e9f (PPW-1, Sep 29), ba10739 (PPW-2, Sep 30), 58ba6f5 (security games and null calibration, Sep 30), 5d250cb (larger-model stress test and provenance-method comparison, Oct 1). User stories (C4). D0 (C5) names him owner of the Watermarking Sampler and Verifier and uses his prototype's budgets, 100,000-record registry and splice results |
| 7 | Oct 5 to Oct 11 | 9 | D1 (C6) builds on his Python prototype |
| 8 | Oct 12 to Oct 18 | 10 | D2 (C7) names him owner of the Watermarking Sampler and Verifier |
| 9 | Oct 19 to Oct 25 | 7 | Review of the Oct 22 harness prototype, no dated file |
| 10 | Oct 26 to Nov 1 | 9 | Assignment 8 plan gives him T6, T7, T12, T13, T16, T17, M1, M6 and RK2, RK3, RK7 |
| 11 | Nov 2 to Nov 8 | 5 | Review of Requirements and Specification 1.0, no dated file |
| 12 | Nov 9 to Nov 15 | 12 | Ethics statement draft, LICENSE and NOTICE in Daniel-Vennemeyer/senior-design (Nov 11), licensing and attribution check, signed AI-use confirmation |
| 13 | Nov 16 to Nov 22 | 10 | Both rehearsals on Nov 18, presented slides 1 to 4 (4:14) |
| 14 | Nov 23 to Nov 29 | 5 | Final report preparation, no dated file |
| Total | | 133 | |

The course asks for evidence of 45 hours of effort per member. Aniruddhan and Vishesh each come to 140 hours from the team estimate, and Daniel to 133 from his notebook, so each of us meets 45. Since none of these are from an hour log, the commits and meeting records are what back the dated work. Aniruddhan's team-repository commits back up dated work only in Weeks 9 to 13, plus two Sep 9 commits in his earlier repository (Week 3). Vishesh's 26 commits on Oct 6 and 7 added the scaffold, serving stack, watermark core and pipelines in the team repository, and together with the Oct 14 and Oct 21 meetings, the version 1.1 documents and the presentation they are dated evidence of his work. Daniel's code is in his own repository and not in the team repository. His four commits from Sep 29 to Oct 1 in Daniel-Vennemeyer/auth-watermarking are the PPW-1 and PPW-2 prototype D0 is built on, and its docs/RESULTS.md holds the measurements D0 cites. His other dated evidence is two commits in Daniel-Vennemeyer/senior-design on Sep 9, the ethics statement draft and licensing check on Nov 11, both rehearsals and his 4:14 of the recorded video on Nov 18, and the five anticipated questions he owns in the run sheet (2, 3, 4, 5 and 7).

### Code

The repository also holds our research code (Cincy NLP lab), in Python 3.12 with uv.

```bash
uv sync                      # create the environment
uv run pytest tests/unit -q  # unit tests
```

Pure domain modules and `*_io.py` files are in `src/senior_design_ai_safety/`, each pipeline has one `run(cfg)` per file in `pipelines/`, thin command-line scripts are in `scripts/`, configs are in `configs/` and tests are in `tests/`. [ARCHITECTURE.md](ARCHITECTURE.md) describes the layers, the modules and how we serve models with vLLM on the lab GPUs, and [docs/DATA_LAYOUT.md](docs/DATA_LAYOUT.md) gives the run contract and where outputs go, since they never go in the repository. The current state of the code is in [docs/STATUS.md](docs/STATUS.md). The code is MIT licensed ([LICENSE](LICENSE)), with attributions in [NOTICE](NOTICE) and package licenses in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
