# Run Sheet

Project: Agent-to-Agent Authentication via Private Provenance Watermarking  
Team: Team AI Safety (Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh)  
Advisor: Dr. Tianyu Jiang  
Deck: Presentation/Team_AI_Safety_Presentation_Final.pptx  
Timekeeper: Aniruddhan Ramesh

## 1. Slides, speakers and hand-offs

The talk is planned at 10:00, followed by 5 minutes of questions. Start times are minutes and seconds from the first word.

| Slide | Title | Speaker | Start | Seconds | Hand-off line |
|---|---|---|---|---|---|
| 1 | Title | Aniruddhan | 0:00 | 40 | "Here is who we are." |
| 2 | Team and advisor | Aniruddhan | 0:40 | 20 | "Here is the project in one paragraph." |
| 3 | Project abstract | Aniruddhan | 1:00 | 70 | "Vishesh will show who needs this and what each of them needs." |
| 4 | User stories | Vishesh | 2:10 | 60 | "Daniel will show how the system produces these labels." |
| 5 | System design (D0) | Daniel | 3:10 | 70 | "Here is what that looks like on a real file." |
| 6 | Example: a poisoned SOUL.md | Daniel | 4:20 | 70 | "Vishesh will cover what limits this design." |
| 7 | Major project constraints | Vishesh | 5:30 | 60 | "Daniel will show where the prototype stands against those limits." |
| 8 | Review of project progress | Daniel | 6:30 | 60 | "Vishesh will cover what we finish before the term ends." |
| 9 | Expected by end of term | Vishesh | 7:30 | 40 | "Aniruddhan will show how we split the spring build." |
| 10 | Division of work | Aniruddhan | 8:10 | 70 | "Vishesh will close with what we will show at Expo." |
| 11 | Expected demo at Expo | Vishesh | 9:20 | 40 | "That is our project, and we are happy to take questions." |

## 2. Speaking roles

Aniruddhan opens with the title, team and abstract (slides 1 to 3) and presents the division of work (slide 10), for 200 seconds. Vishesh presents the user stories, constraints, end-of-term plan and the Expo demo (slides 4, 7, 9 and 11), for 200 seconds. Daniel presents the design, the SOUL.md example and the progress results (slides 5, 6 and 8), for 200 seconds.

Aniruddhan is the timekeeper. He shows one finger to the speaker if a section runs 15 seconds over its start time on the next row, and he signals at 9:00 if the talk is behind. During questions, the owner in Section 3 answers first and the others add to it, and anyone can open a backup slide (D0, D1 and D2 figures, slides 13 to 17) to point at the answer.

## 3. Anticipated questions

Questions 2, 6 and 11 are ones we cannot fully answer yet, so the answer says what we know and our next step.

| # | Question | Owner | Short answer |
|---|---|---|---|
| 1 | Why not just sign each message or keep a log of what our agents wrote? | Aniruddhan | A signature or metadata is lost when text is copied between files, web pages and messages, and the watermark travels with the words (D0 decision 1). Dr. Jiang asked us this too, and we are comparing the watermark with both options by Dec 2 (Q10). |
| 2 | What if someone paraphrases or edits the text? | Daniel | Not handled in this release, and we list it as a Won't in the Requirements Document. An edited part loses the watermark and comes back Unknown, which is the safe label. Testing edits is future work. |
| 3 | Could a person's writing be labeled as coming from a trusted agent? | Daniel | The Verifier accepts a match only when the chance it is wrong is at most one in a billion (REQ-05). Our test plan requires 0 of 10,000 human-written news texts to get any label other than Unknown. |
| 4 | Does it work on short messages? | Daniel | Less well. The exact run is found in 89 percent of 300-token texts and 53 percent at 200 tokens. A text too short to match gets Same Organization at most, otherwise Unknown (edge case E3). |
| 5 | What if an attacker adds instructions to the end of a teammate's message? | Daniel | We label each part on its own and trim 12 tokens at each edge of a trusted part (REQ-06). With 5 added tokens, an added token is still trusted in 28 percent of trials, and bringing that down is open question Q5 for the Apr 2 code freeze. |
| 6 | What happens if a key leaks? | Aniruddhan | We have not answered that yet. Sharing keys and replacing a leaked one is task T3, which we design by Jan 29, 2027 (Q3), and this release does not build it. |
| 7 | Does the watermark slow the agent down? | Daniel | Our targets are at most 2 percent extra writing time (NFR-01) and 40 ms per checked token with 100,000 stored runs (NFR-02). We measure both in March (T12 and T13), so we do not have numbers yet. |
| 8 | Why only open-weight models? | Vishesh | The Sampler has to choose each token from the model's probabilities, and closed model APIs do not let us do that. We also run everything on our own machine with free models (CON-01, CON-02). |
| 9 | How does revocation work? | Vishesh | An administrator runs one command with the run's hidden ID. From the next read on, that run's text is labeled Revoked, with no restart and no change to text it already wrote (REQ-04, NFR-06). |
| 10 | How does an agent recognize text from its own organization? | Aniruddhan | The organization part of the watermark is checked with an organization key, and a reader without that key gets Unknown (REQ-03). How users receive that key is part of the T3 design. |
| 11 | Will an agent actually respect the labels? | Aniruddhan | We assume a reading agent can follow plain-text labels without any change to the agent (assumption A4), and we check that when the Context Gate is built on Feb 12, 2027 (T9). The probe research in T10 looks at flagging risky Unknown text as a second check. |
| 12 | What is a harness, and who counts as a teammate? | Vishesh | A harness is the software that runs a group of agents together on one task. A teammate is an agent in the same harness, which we settled with Dr. Jiang on Oct 14 (Q4). |

## 4. Rehearsal log

We log every full-group timed rehearsal here. Per-section time is each speaker's total across their slides.

| Date | Attendees | Total time | Aniruddhan (slides 1 to 3, 10) | Vishesh (slides 4, 7, 9, 11) | Daniel (slides 5, 6, 8) | What we changed |
|---|---|---|---|---|---|---|
| Nov 18, 2026 | Daniel, Vishesh, Aniruddhan | 13:00 | not timed | not timed | not timed | First full run, which went 3 minutes over the limit. |
| Nov 18, 2026 | Daniel, Vishesh, Aniruddhan | 10:00 | 3:00 | 3:00 | 4:00 | We cut down what we said on each slide and used the planned hand-off lines. |
