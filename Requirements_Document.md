# Requirements Document

Project: Agent-to-Agent Authentication via Private Provenance Watermarking  
Team: Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh  
Advisor: Dr. Tianyu Jiang  
Version: 1.2, Dec 2, 2026

## 1. Version and change log

| Version | Date | Change | Author |
|---|---|---|---|
| 1.0 | Nov 4, 2026 | First version. It collects the user stories (User_Stories.md), D0, D1, D2 and the Assignment 8 plan into one list of requirements with stable IDs. D2's FR1 and FR2 are now REQ-06 and REQ-07, D2's NFR1 is split into NFR-01 for writing and NFR-02 for reading, NFR2 is now NFR-08 and NFR3 is now NFR-03. NFR-07 is new, and so are REQ-08 to REQ-14, which come from D2's components and edge cases. | Aniruddhan Ramesh |
| 1.1 | Nov 11, 2026 | Added what came out of our advisor meetings, which the Technical Specification's Section 7 records. Q4 is closed: a teammate is an agent in the same harness. Q8 is answered, and Q10 is new. | Vishesh Anand |
| 1.2 | Dec 2, 2026 | No requirement, priority, verification method or ID changed. We added the ID conventions below, which say how our IDs match the ones in D0, D1, D2 and User_Stories.md, and we gave the Sampler and Registry their short names in the glossary. We found our Week 3 constraints essay, so the Section 8 introduction now points to it and Q9 is answered with what matches and what does not. Q10 is still open and has no new date yet. Q11 to Q19 are new and record questions we found while checking the course documents against each other for the final design report, and Q19 asks which story AC-01.3 belongs to. | Aniruddhan Ramesh |

IDs are never reused. If we drop a requirement, we mark it Withdrawn in its table and log the change here, and we don't renumber the others.

### ID conventions

The user stories are US-01 to US-05 and their acceptance criteria are AC-01.1 to AC-01.4, as in User_Stories.md. D0 calls the stories User story 1 to 5, and D1 and D2 write them as US1 to US5 and the acceptance criteria as AC1 to AC4, so US1 is US-01 and AC1 is AC-01.1.

D2's requirement IDs map to ours as the 1.0 change log says. FR1 is REQ-06, FR2 is REQ-07, NFR1 is split into NFR-01 for writing and NFR-02 for reading, NFR2 is NFR-08 and NFR3 is NFR-03. So D2's NFR1 is not NFR-01 alone, and D2's NFR2 is not NFR-02. REQ-01 to REQ-05 have no D2 requirement ID. Their source stories are US-01 to US-05, which D2 traces in its rows US1 to US5. NFR-04, NFR-05 and NFR-06 have no D2 requirement ID either, and Technical Specification Section 6 traces them to D2's edge cases E1, E4 and E6 and the revoke command.

E1 to E10 in our documents are D2's edge cases. The use case in User_Stories.md also has exception flows named E1 and E2, which mean something else (no signal can be checked, and the record is revoked), so we always write those as UC-01 E1 and UC-01 E2. Q1 is the question D2 calls open question 1.

The trust labels are written Current Harness, Historical Agent, Same Organization, Revoked and Unknown in prose, and CURRENT_HARNESS, HISTORICAL_AGENT, SAME_ORGANIZATION, REVOKED and UNKNOWN in code, markers and test cases. Component names are D2's. In running text the Sampler is the Watermarking Sampler and the Registry is the Provenance Registry, as D2 writes them.

## 2. Purpose and scope

This document says what our system must do and for whom. The Technical Specification (Technical_Specification.md) says how we will build it, and it traces to version 1.2 of this document.

AI agents tend to help and follow other agents whether or not they should, so an attacker can get an agent to act just by pretending to be one of its teammates. Our system lets an agent decide how much to trust a piece of text from a hidden, verifiable signal of who wrote it, rather than from what the text says about itself. When one of our agents writes, the system hides a signal in its token choices. When an agent is about to read text, the system checks for that signal and gives each part of the text one of five trust labels.

This release is what we build and test in CS 5002 from Jan 11 to Apr 29, 2027, following the Assignment 8 plan. It covers the six D0 components (Watermarking Sampler, Key Manager, Provenance Registry, Verifier, Trust Policy Engine and Context Gate), the Configuration and Logging components and the revoke command, all running on one machine. Section 7 lists what this release will not do.

## 3. Stakeholders and user goals

These come from Assignment 4, and User_Stories.md has the full stories, use case and acceptance criteria.

| Stakeholder | Type | Goal | Stories |
|---|---|---|---|
| AI agent user, the person deploying and paying for the agents | Primary | Their agents trust only real collaborators and spend the budget on the assigned task, with no extra work for the user, and this works for text that travels over the open internet. | US-01, US-02 |
| Organization AI administrator | Secondary | Agents recognize content made inside the organization while users, projects and sessions stay separate, and the administrator can revoke compromised or retired agents. | US-03, US-04 |
| Security or compliance auditor | Hidden | Check whether an agent relied on an authorized source without seeing private provenance data. | US-04 |
| Human content author | Hidden | Their writing is never marked as coming from a trusted agent without real provenance evidence. | US-05 |
| Frontier lab post-training team | Hidden | Train future models to understand the protocol and use it in an aligned way. | None in this release |

The five stories are these. US-01 recognizes text from agents in the same active harness. US-02 matches earlier agent text to locally stored records, so current teammates are told apart from agents of earlier sessions. US-03 recognizes text from the user's organization without revealing the organization or the author. US-04 revokes trust in an agent run without changing any text it wrote. US-05 keeps human writing labeled Unknown unless there is enough evidence otherwise.

## 4. Glossary

| Term | Meaning |
|---|---|
| Agent run (run) | One agent working in one harness session. Each run has its own record in the Provenance Registry and its own hidden run ID. |
| Harness | The software that runs one or more agents together on one task. Agents in the same harness are teammates (see Q4). |
| Session | One stretch of work inside a harness (D1). |
| Teammate | An agent in the reader's own harness. |
| Part (span) | A stretch of a text that gets one trust label. One text can have several parts. |
| Writing agent, reading agent | The agent whose text gets the hidden signal, and the agent about to read incoming text. |
| AI agent user | The person who deploys and pays for the agents, our primary stakeholder. |
| Organization AI administrator | The person who manages AI policy for an organization and revokes compromised or retired runs. |
| Administrator | Whoever runs the revoke command, either the organization AI administrator or the agent user. |
| Security or compliance auditor | A person who checks whether an agent relied on an authorized source, without seeing private provenance data. |
| Human content author | Anyone whose writing agents read. |
| Frontier lab post-training team | The people who train future models, who might one day teach models to use this protocol. |
| Token | A word or a piece of a word. Language models write text one token at a time. |
| Watermark, hidden signal | A pattern hidden in a text's token choices. Readers cannot see it, and someone with the matching key can detect it. Ours has a general part, an organization part and a private part (D0). |
| General signal, organization signal | The general part shows the text came from an agent that uses this system. The organization part shows it came from a given organization, and only members of that organization can check it. |
| Hidden run ID | The 32-bit number the private part carries. It points to one record in the user's own Registry and reveals nothing on its own. |
| Codeword | The run's code that the private part hides in a message, made from the run's codeword pieces and the message's nonce. |
| Codeword pieces | Three 16-bit numbers computed from a run's hidden run ID and the private key. The Registry stores them so the Verifier can search for the run. |
| Nonce | A number from 0 to 255 picked fresh for each message, so two messages from the same run cannot be linked. |
| Keys | The general key, shared by every user of the system, the organization key, shared inside one organization, and the private key, held only by its owner. All three live in one key file. |
| Scoring model | A local language model the Verifier uses to score how likely each token is, which helps it find the signal in shorter text. |
| Text-only test | The Verifier's check without the scoring model, which needs longer text before it can name a run. |
| Run record | A run's row in the Registry, with its agent, project, harness, session and whether it is revoked. |
| Linear probe | A simple classifier trained on a model's internal activations. |
| False match chance | The chance that a match is wrong, which the Verifier computes for every match. |
| Trust label | One of the five labels below, given to each part of an incoming text. |
| Current Harness | The part was written by a run in the reader's own harness that is not revoked. |
| Historical Agent | The part was written by one of the user's own runs outside the reader's harness. |
| Same Organization | The part carries the organization signal but matches none of the user's runs. |
| Revoked | The part was written by a run whose trust has been withdrawn. |
| Unknown | There is not enough evidence to say who wrote the part. Human writing ends here. |
| Trust marker | The plain-text tag the Context Gate puts around each part, such as `<trust label="UNKNOWN">`. |
| Revoke | Withdraw trust from a run without changing any text it already wrote. |
| Watermarking Sampler (Sampler) | Picks each next token so the text carries the run's hidden signal. |
| Key Manager | Gives each component only the keys it is allowed to use. |
| Provenance Registry (Registry) | Stores one record per run, found by its hidden run ID, in one SQLite file. |
| Verifier | Finds which run, if any, wrote each part of a text. |
| Trust Policy Engine | Turns the Verifier's result into a trust label for each part. |
| Context Gate | Makes sure the reading agent gets incoming text only with trust labels attached. |
| MoSCoW | The priorities Must, Should, Could and Won't. |

## 5. Functional requirements

Verification methods are Test (an automated check with a pass or fail result), Demonstration (a run watched by a checker), Inspection (reading code, files or output) and Analysis (computing a result from measured data).

| ID | Requirement | Priority | Source story | Verification |
|---|---|---|---|---|
| REQ-01 | The system shall label a part Current Harness when it was written by a run in the reader's own harness that is not revoked, and the Verifier shall find the exact run in at least 89 percent of 300-token texts written with Qwen2.5-7B, the rate D2 measured. | Must | US-01 (AC-01.1) | Test, Analysis |
| REQ-02 | The system shall label a part Historical Agent, and never Current Harness, when it was written by one of the user's runs that is not revoked and belongs to a different harness from the reader, in 100 percent of texts where the run is found. | Should | US-02 (AC-01.2) | Test |
| REQ-03 | The system shall label a part Same Organization when it carries the organization signal with a chance of at most one in a million of appearing in plain text, and a reader without the organization key shall get Unknown for that part. | Should | US-03 | Test |
| REQ-04 | The system shall let an administrator revoke a run by its hidden run ID without changing any text the run wrote, and from the next read on, every part that matches the run shall be labeled Revoked and never Current Harness. | Should | US-04 (AC-01.4) | Test, Demonstration |
| REQ-05 | The Verifier shall accept a match only when its false match chance is at most one in a billion and its chance of being confused with another of the owner's runs is at most one in a million, so that none of the human-written texts in the test set our Week 10 test plan defines gets any label other than Unknown. | Must | US-05 (AC-01.3) | Test, Analysis |
| REQ-06 | The system shall label each part of a text separately and trim 12 tokens at each edge of a trusted part, so that when 5 tokens are added to the end of a teammate's text, some added token is trusted in at most 28 percent of trials. | Must | US-01, US-05 | Test, Analysis |
| REQ-07 | The system shall never pass unlabeled text to the reading agent, in 100 percent of injected failures. When the Verifier fails or passes the time limit, or labeling fails, the whole text shall be labeled Unknown. Failures the Verifier works around (REQ-10, REQ-11) and a single broken part, which is labeled Unknown on its own, still end with every part labeled. | Must | US-05 | Test |
| REQ-08 | The Context Gate shall remove anything that looks like a trust marker from incoming text before it is checked, so that no marker written by the text's author reaches the reading agent, in 100 percent of trials. | Must | US-01, US-05 | Test |
| REQ-09 | The Watermarking Sampler shall give each message a run writes a nonce from 0 to 255 that the run has not used before, so no two messages from one run share a codeword, and a run that has used all 256 nonces shall stop with an error. | Must | US-01, US-03 | Test, Inspection |
| REQ-10 | When the Registry cannot be reached or the private key is missing, the system shall let the run keep writing without the private part and log why, so its text can be labeled Same Organization at most. | Should | US-02 | Test |
| REQ-11 | When the scoring model is down, the Verifier shall switch to the text-only test, add a SCORER_UNAVAILABLE warning to its result and finish the read. | Should | US-01 | Test |
| REQ-12 | The trust marker shall show only the label, and the reading agent shall never receive a hidden run ID, a run record or a key, in 100 percent of labeled outputs. | Should | US-03 (AC-01.3) | Test, Inspection |
| REQ-13 | The Verifier shall report the general signal it finds in each part in its result, so an auditor can see it, and the general signal shall never change a label. | Could | US-04 (auditor) | Inspection |
| REQ-14 | The system shall flag risky text that was labeled Unknown with a linear probe on the reading agent's activations, and the probe shall do better than chance on held-out examples. | Could | US-05 | Analysis |

## 6. Non-functional requirements

| ID | Type | Requirement | Priority | Source story | Verification |
|---|---|---|---|---|---|
| NFR-01 | Performance | The Watermarking Sampler shall add at most 2 percent to the time it takes to write a message, compared with plain sampling on the same model and prompts. | Should | US-01 | Test |
| NFR-02 | Performance | The Verifier shall take at most 40 ms per checked token plus one scoring model pass, with 100,000 runs stored in the Registry. | Should | US-01 | Test |
| NFR-03 | Security | Only the Watermarking Sampler and the Verifier shall receive keys. Every request from any other component shall be refused, and no key shall appear in the Registry file, the log or a trust marker, in 100 percent of checks. | Must | US-03 | Test, Inspection |
| NFR-04 | Security | The system shall refuse to start when the key file is missing, broken or readable by any account other than its owner, and it shall never make up a new key, in 100 percent of trials. | Should | US-03 | Test |
| NFR-05 | Reliability | The Registry shall never hold two runs with the same hidden run ID, and a revoke that is cut off at any point shall leave the run either fully revoked or unchanged, in 100 percent of trials. When the file is locked, it shall retry before returning REGISTRY_UNAVAILABLE (see Q6). | Should | US-02, US-04 | Test |
| NFR-06 | Usability | An administrator shall revoke a run with one command that takes only the hidden run ID, and the next read of that run's text shall show Revoked with no restart, in 100 percent of trials. | Should | US-04 | Demonstration |
| NFR-07 | Usability | When a setting is missing or out of range, the program shall stop before anything runs and print an error that names the setting, for 100 percent of the bad settings we try. | Could | US-01 | Test |
| NFR-08 | Deployment | The whole system shall run on one machine as local Python modules, using free open models and one SQLite file, with no server and no network call. | Must | US-01 | Inspection, Demonstration |

## 7. MoSCoW summary

We have 22 requirements, and 8 of them are Must. Those 8 are the smallest system that does what the project promises. It writes watermarked text, labels teammate text Current Harness, keeps human text Unknown, labels each part on its own, never hands over unlabeled text or fake markers, keeps keys inside the provenance layer and runs on one machine.

Must: REQ-01, REQ-05, REQ-06, REQ-07, REQ-08, REQ-09, NFR-03, NFR-08.

Should: REQ-02, REQ-03, REQ-04, REQ-10, REQ-11, REQ-12, NFR-01, NFR-02, NFR-04, NFR-05, NFR-06.

Could: REQ-13, REQ-14, NFR-07.

Won't, for this release:

- Handling or testing edited or paraphrased text, which D2 lists as not designed.
- Building key sharing and key rotation. This release only designs them (Assignment 8, T3).
- A central verification server, which D0 rejected.
- A separate organization-check service, which D0 leaves for a later decision.
- A web dashboard. The only human action is the revoke command (D1).
- Telling a running harness about a revoke the moment it happens. The change shows at the next read (D2).
- Training models to understand the protocol, which is the post-training team's goal.
- Running on machines without NVIDIA GPUs, since vLLM needs Linux and NVIDIA (D2 rationale 1).

## 8. Inherited constraints

These constraints come from D0's Constraints and Hardware rows, D2's rationale and the Assignment 8 plan. We could not find our Week 3 constraints essay when we wrote version 1.0. We found it for version 1.2 (Essays/ABET_Concerns_Essay.md), and Q9 below says which constraints match it and which do not.

| ID | Constraint | Where it comes from |
|---|---|---|
| CON-01 | Everything runs locally on one machine, with no server to host or maintain. | D0, Constraints |
| CON-02 | We use only free, open language models and free tools, with no paid services. | D0, Constraints |
| CON-03 | We need one machine that can run the writing model and the scoring model, which for us is the Cincy NLP lab GPUs on Linux with NVIDIA cards. | D0, Hardware, and D2 rationale 1 |
| CON-04 | Private text, keys and provenance records stay on the user's machine. | D0, rejected patterns, and the US-03 and auditor needs |
| CON-05 | Three people build the system in CS 5002, from Jan 11 to Apr 29, 2027, at about four hours a week each. | Assignment 8 plan |

## 9. Assumptions and open questions

| ID | Assumption or question | Owner | Date |
|---|---|---|---|
| A1 | We assume the reading agent's harness sends every incoming text through the Context Gate before the agent sees it (D0's I4). We check this when both flows run end to end. | Aniruddhan | Mar 5, 2027 (T11) |
| A2 | We assume the Cincy NLP lab GPUs are free for us from S2 to S12, and we book the time ahead (RK6). | Aniruddhan | Jan 15, 2027 |
| A3 | We assume D2's measured rates on Qwen2.5-7B, 53 percent at 200 tokens, 89 percent at 300 and 28 percent for added text, hold once the Verifier is rebuilt. | Daniel | Feb 12, 2027 (T7) |
| A4 | We assume a reading agent can read plain-text trust markers without any change to the agent. | Aniruddhan | Feb 12, 2027 (T9) |
| Q1 | How long should the Context Gate wait for the Verifier before it labels a text Unknown? We set it from the measured reading time. | Daniel | Mar 5, 2027 (T13) |
| Q2 | Is the direct search fast enough at 100,000 stored runs, or do we need D1's threshold search? | Daniel | Mar 5, 2027 (T13) |
| Q3 | How do users receive the organization key, and how do we replace a key that leaks? | Aniruddhan | Jan 29, 2027 (T3) |
| Q4 | Is a teammate an agent in the same harness, as D2 says, or in the same session, as D1 says? Closed: the same harness, after we discussed it with Dr. Jiang. | Vishesh | Closed Oct 14, 2026 |
| Q5 | How do we get added-text trust below the 28 percent in REQ-06? | Daniel | Apr 2, 2027 (P2, RK3) |
| Q6 | How many times does the Registry retry a locked file before it returns REGISTRY_UNAVAILABLE (E6)? | Vishesh | Jan 29, 2027 (T4) |
| Q7 | Does the verification result give part positions in tokens, as D1 does, or in characters, as D2's revised I9 does? | Aniruddhan | Feb 12, 2027 (T9) |
| Q8 | What does the advisor review change? Answered: the Technical Specification's Section 7 records our meetings with Dr. Jiang and what they changed. | Aniruddhan | Nov 11, 2026 |
| Q9 | Do CON-01 to CON-05 match our Week 3 constraints essay? Answered: we found the essay (Essays/ABET_Concerns_Essay.md) and compared it with each constraint. CON-01 matches only in part, because the essay plans to use locally runnable open models but says nothing about one machine or having no server. CON-03 matches only in part, because the essay names Qwen2.5-7B, which is our main test model, but not the Cincy NLP lab GPUs. CON-04 and CON-05 are not in the essay, and they come from D0 and the Assignment 8 plan. CON-02 does not match. The essay says development and large-scale testing use open models such as Llama 3.1 8B or Qwen2.5-7B "funded through personal API credits", and it keeps frontier models such as Claude and GPT-5 for a validation set, but CON-02 allows only free tools and no paid services (Q12). The essay also has two constraints that CON-01 to CON-05 leave out, which are testing only in sandboxed environments (Legal) and testing with external users for false positives (Social) (Q13). | Aniruddhan | Answered Dec 2, 2026 |
| Q10 | Does the watermark do better than simpler options, such as signing messages or keeping a log of what our agents wrote? Dr. Jiang raised this on Oct 21, 2026. It was due Dec 2, 2026, and on that date we found no write-up of this comparison in the repository, so it is still open. [ASK: was the comparison done, and if so what was measured and where is it? If not, what is the new date?] | Aniruddhan | [ASK] |
| Q11 | The final deck's D0 slide (slide 5) no longer shows the Context Gate, and Advisor_Feedback.md (F2) says the gate overlapped with the Verifier and the Trust Policy Engine. This document, the Technical Specification, the Test Plan, D0, D2 and the rest of the deck still have the gate, and REQ-07, REQ-08 and REQ-12 depend on it. Did we remove the Context Gate from the design, or only from the slide? Until this is answered the design keeps the gate. | Aniruddhan | [ASK] |
| Q12 | Which version of CON-02 is true now? CON-02 and Technical Specification Section 5 rule out paid model APIs, but the Week 3 essay plans frontier-model validation and personal API credits (Q9). Did we use or plan frontier-model API validation on personal credits, and when did we submit the essay? Technical Specification Section 5 and TC-321 follow whichever CON-02 we keep. | Aniruddhan | [ASK] |
| Q13 | Should the essay's Legal constraint (all testing in sandboxed environments) and Social constraint (testing with external users for false positives) become new CON IDs with their own test cases? | Aniruddhan | [ASK] |
| Q14 | The deck's slide 6 shows provenance tags with an authority attribute ("instruct" or "data") and says the harness can remove an Unknown part, but REQ-12 and Technical Specification I11 define a marker that shows only the label. Is the authority attribute part of the design, or only an illustration on the slide? | Aniruddhan | [ASK] |
| Q15 | D0 Figure 2 says the prototype adds about 11 percent to writing time, but D2 says we have not measured how much the Sampler slows down writing. Was the 11 percent measured, and on what model? D0 Figures 1 to 3 also show interfaces from before D2 revised I1, I3, I5, I9 and I10, and Technical Specification Section 3 has the current interfaces. | Aniruddhan | [ASK] |
| Q16 | Technical Specification Section 7 lists a walkthrough with Dr. Jiang on Nov 11, 2026 as scheduled and says its changes would be version 1.2. Did it take place, and did it change the Must list, Q5 or NFR-02? Version 1.2 of both documents has no changes from that meeting. | Aniruddhan | [ASK] |
| Q17 | D2 Section 6 says the full peer review notes are in Peer_Review_Notes.md, but that file is not in the repository. Where are the Week 7 peer review notes? | Aniruddhan | [ASK] |
| Q18 | The milestone table in the Assignment 8 plan still shows C8 as In Progress and C9 to C14 as Planned, as we committed it on Oct 28, 2026. Which of C8 to C13 did we submit, and on which dates? | Aniruddhan | [ASK] |
| Q19 | REQ-12 cites US-03 (AC-01.3) as its source story, but D2 and User_Stories.md tie AC-01.3 to US-05, which REQ-05 also cites. Which story does AC-01.3 belong to? | Aniruddhan | [ASK] |
