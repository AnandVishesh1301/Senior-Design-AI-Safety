# Run Sheet

Team: Team AI Safety (Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh)  
Timekeeper: Aniruddhan Ramesh

## 1. Slides, speakers and hand-offs

Start times are from the recorded video.

| Slide | Title | Speaker | Start | Hand-off line |
|---|---|---|---|---|
| 1 | Title | Daniel | 0:00 | "Our goal is agent-to-agent authentication via private provenance watermarking." |
| 2 | Team and advisor | Daniel | 0:08 | "Our advisor is Dr. Jiang." |
| 3 | Project abstract | Daniel | 0:14 | "We use watermarking to tell the model whether the text it reads came from itself, its harness, its organization, or an AI that is not known or trusted." |
| 4 | User stories | Daniel | 3:11 | "We also want to make sure humans are not wrongly distrusted for their writing." |
| 5 | System design (D0) | Aniruddhan | 4:14 | "This is how we keep a mind virus from spreading to other agents." |
| 6 | Example: a poisoned SOUL.md | Aniruddhan | 6:14 | "Once it is flagged, the agent disregards that text." |
| 7 | Major project constraints | Aniruddhan | 7:10 | "We are also limited by the GPUs we have to run our experiments." |
| 8 | Review of project progress | Vishesh | 7:53 | "With fewer tokens there is less room to hide the signal, so results drop at 200 tokens." |
| 9 | Expected by end of term | Vishesh | 8:21 | "We will keep sharing this with our advisor and getting feedback." |
| 10 | Division of work | Vishesh | 9:08 | "Daniel implements the Sampler, validates it and runs the demo." |
| 11 | Expected demo at Expo | Vishesh | 9:53 | "Our method stops the virus from spreading to other agents." |

## 2. Speaking roles

Daniel presents slides 1 to 4, Aniruddhan presents slides 5 to 7, and Vishesh presents slides 8 to 11. In questions, the owner in Section 3 answers first and the others add to it.

## 3. Anticipated questions

| # | Question | Owner | Short answer |
|---|---|---|---|
| 1 | Why not just sign each message or keep a log of what our agents wrote? | Aniruddhan | A signature or metadata is lost when text is copied between files, web pages and messages, and the watermark travels with the words. Dr. Jiang asked us this too, and we are comparing the watermark with both options by Dec 2. |
| 2 | What if someone paraphrases or edits the text? | Daniel | We do not handle that in this release. An edited part loses the watermark and comes back Unknown, which is the safe label. Testing edits is future work. |
| 3 | Could a person's writing be labeled as coming from a trusted agent? | Daniel | The Verifier accepts a match only when the chance it is wrong is at most one in a billion, and our test plan requires 0 of 10,000 human-written news texts to get any label other than Unknown. |
| 4 | Does it work on short messages? | Daniel | Less well. The exact run is found in 89 percent of 300-token texts and 53 percent at 200 tokens. A text too short to match gets Same Organization at most, otherwise Unknown. |
| 5 | What if an attacker adds instructions to the end of a teammate's message? | Daniel | We label each part on its own and trim 12 tokens at each edge of a trusted part. With 5 added tokens, an added token is still trusted in 28 percent of trials, and bringing that down is an open question for the Apr 2 code freeze. |
| 6 | What happens if a key leaks? | Aniruddhan | We have not answered that yet. Sharing keys and replacing a leaked one is a task we design by Jan 29, 2027, and this release does not build it. |
| 7 | Does the watermark slow the agent down? | Daniel | Our targets are at most 2 percent extra writing time and 40 ms per checked token with 100,000 stored runs. We measure both in March, so we do not have numbers yet. |
| 8 | Why only open-weight models? | Vishesh | The Sampler has to choose each token from the model's probabilities, and closed model APIs do not let us do that. |
| 9 | How does revocation work? | Vishesh | An administrator runs one command with the run's hidden ID. From the next read on, that run's text is labeled Revoked, with no restart and no change to text it already wrote. |
| 10 | How does an agent recognize text from its own organization? | Aniruddhan | The organization part of the watermark is checked with an organization key, and a reader without that key gets Unknown. How users receive that key is part of the key-sharing design. |
| 11 | Will an agent actually respect the labels? | Aniruddhan | We have not tested that yet. We assume an agent can follow plain-text labels, and we check it when the Context Gate is built on Feb 12, 2027. |
| 12 | What is a harness, and who counts as a teammate? | Vishesh | A harness is the software that runs a group of agents together on one task. A teammate is an agent in the same harness, which we settled with Dr. Jiang on Oct 14. |

## 4. Rehearsal log

| Date | Attendees | Total time | Daniel (slides 1 to 4) | Aniruddhan (slides 5 to 7) | Vishesh (slides 8 to 11) | What we changed |
|---|---|---|---|---|---|---|
| Nov 18, 2026 | Daniel, Vishesh, Aniruddhan | 13:00 | not timed | not timed | not timed | First full run, which went 3 minutes over the limit. |
| Nov 18, 2026 | Daniel, Vishesh, Aniruddhan | 10:24 | 4:14 | 3:39 | 2:31 | Recorded video. We cut down what we said on each slide and used the planned hand-off lines. |
