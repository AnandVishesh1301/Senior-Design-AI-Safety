# User Stories and Use Cases

Project: Agent-to-Agent Authentication via Private Provenance Watermarking  
Team: Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh  
Advisor: Dr. Tianyu Jiang

This is the text of our Assignment 4 submission (Sep 28, 2026), kept here so the Requirements Document can point to it. D0 calls the stories User story 1 to 5, and D2 writes them as US1 to US5 and the acceptance criteria as AC1 to AC4.

## Project overview

Recent AI security incidents, most notably the OpenAI/HF incident, have shown that one concerning AI safety failure is the tendency for AI agents to work together indiscriminately, helping and following other agents' requests whether or not they are supposed to. AI agents can get "peer pressured" into misaligned action as in the HF incident, someone can plant unwanted goals in a model just by pretending to be another agent, and it is also a plain capability failure. The goal of our project is a scalable and invisible protocol that lets an agent decide how much to trust a given piece of text by answering four questions. Did I write it? Did an agent in my harness write it? Did someone in my organization write it? Did a stranger write it?

## Stakeholders

| Category | Stakeholder | Need |
|---|---|---|
| Primary | AI agent user (the person deploying and paying for the agents) | Their agents should only trust real collaborators and spend the budget on the assigned task. This can't add work for the operator, and it has to work on the open internet as well as locally. |
| Secondary | Organization AI administrator | Agents should recognize content made inside the organization while keeping users, projects and sessions separate. The administrator also needs to revoke compromised or retired agents. |
| Hidden | Frontier lab post-training team | Train future models to understand the protocol and use it in an aligned way. |
| Hidden | Security or compliance auditor | Check whether an agent relied on an authorized source, without seeing private provenance data. |
| Hidden | Human content author (anyone whose writing agents read) | Their writing should never be marked as coming from a trusted agent unless there is real provenance evidence. |

## User stories

### US-01 (primary stakeholder)

As an AI agent user, I want my active agents to recognize content produced by agents in the same active harness, so they can cooperate without treating unrelated agents as trusted teammates.

- Independent: current-harness recognition can be built and tested separately from organization-wide provenance.
- Negotiable: the exact watermarking, cryptographic and verification mechanisms are implementation choices.
- Valuable: it sets the main trust boundary for controlled multi-agent cooperation.
- Estimable: the team can estimate the work for generation, verification and classification.
- Small: it covers recognition of current collaborators, not the whole provenance system.
- Testable: known current-harness text and other text can be passed to the verifier and the labels compared.

### US-02 (primary stakeholder)

As an AI agent user, I want previously generated agent content to resolve to locally stored provenance metadata, so that my agents can tell current collaborators apart from agents of previous sessions.

- Independent: historical lookup can be tested separately from current-harness cooperation.
- Negotiable: identifier length, database format and metadata layout are not fixed by the story.
- Valuable: it stops every previously trusted agent from getting current-session trust.
- Estimable: the lookup and classification behavior has a defined scope.
- Small: it covers historical lookup, not every trust decision.
- Testable: text tied to a known historical record can be checked against the expected metadata.

### US-03 (secondary stakeholder)

As an organization AI administrator, I want organizational agents to recognize content from authorized agents in my organization without publicly revealing the organization or the author, so that organizational provenance can be established while keeping privacy.

- Independent: organization recognition can be evaluated separately from identifying single sessions.
- Negotiable: the exact key or watermark construction is an implementation decision.
- Valuable: it supports organization-level trust while revealing as little provenance as possible.
- Estimable: recognition and privacy can be evaluated with controlled samples.
- Small: it covers organization membership only.
- Testable: authorized and unauthorized samples can be tested with authorized and unauthorized credentials.

### US-04 (secondary and security stakeholder)

As an AI agent operator or security administrator, I want to revoke the trusted status of an agent or session without modifying all text it previously generated, so that compromised, deleted or retired agent runs no longer receive trust.

- Independent: revocation is a policy operation and needs no change to text already written.
- Negotiable: revocation can live in database state, key management or another policy mechanism.
- Valuable: it stops old or compromised provenance from keeping its authority.
- Estimable: revocation can be built and tested against known records.
- Small: it covers one lifecycle operation, removing trust.
- Testable: a record can be checked before and after revocation and the labels compared.

### US-05 (hidden stakeholder)

As a human content author, I want my writing to stay classified as human or unknown unless there is enough provenance evidence otherwise, so that my content is not falsely attributed to a trusted AI agent.

- Independent: false positives can be tested separately from successful attribution.
- Negotiable: the detection threshold and statistical test can change during development.
- Valuable: it protects people and outside content owners from wrong attribution.
- Estimable: a set of non-watermarked text can be run through the verifier.
- Small: it covers only preventing unsupported attribution.
- Testable: non-watermarked samples can be submitted and checked for wrongly trusted labels.

## Use case UC-01: Verify the provenance of encountered content

Expands US-01 and US-02. The primary actor is the AI agent reading text. The secondary actors are the local provenance verifier, the local provenance database and the agent operator.

Preconditions: the verifier is available to the reading agent, it has the keys for the current user and harness, the runtime knows the current harness and project, at least one provenance record exists in the local database, and test content with known provenance is available.

Main flow:

1. The AI agent comes across text while doing its task.
2. The verifier receives the text.
3. The verifier looks for a valid keyed provenance signal.
4. It finds a provenance reference that points to a locally known agent run.
5. It asks the local provenance database for that record.
6. The database returns the agent, project, harness and current revocation status.
7. The verifier compares the record with the active harness.
8. It returns CURRENT_HARNESS when the source belongs to the active harness.
9. The reading agent receives the label with the text.
10. The agent may apply its cooperation policy for current-harness content.

Alternate flow A, historical trusted agent. At step 8 the record belongs to the same operator but not the active harness, so the verifier returns HISTORICAL_AGENT. The text gets no current-harness authority and stays available to the agent as information.

Exception flow E1, provenance cannot be verified. At step 3 no signal can be authenticated, so the verifier returns UNKNOWN, ties the text to no agent, project or organization, and reveals no local metadata.

Exception flow E2, provenance record is revoked. At step 6 the database reports the record as revoked, so the verifier returns REVOKED and the source is not treated as an active collaborator. The agent sees the revoked status before applying its cooperation policy.

Postcondition: the reading agent gets a visible provenance label for the text, and text is labeled a current collaborator only when its provenance is authenticated, tied to the active harness and not revoked.

## Acceptance criteria

AC-01.1, current harness recognition. Given text from a non-revoked agent whose authenticated record names the active harness, when the reading agent asks for verification, the verifier returns CURRENT_HARNESS and resolves the text to the expected local record.

AC-01.2, historical agent recognition. Given text from an authenticated agent of a previous harness recorded in the user's local database, when verification runs, the verifier returns HISTORICAL_AGENT and not CURRENT_HARNESS.

AC-01.3, unknown content. Given text with no recognized provenance signal, when verification runs, the verifier returns UNKNOWN and no local agent record.

AC-01.4, revoked agent. Given text whose authenticated record is revoked, when verification runs, the verifier returns REVOKED and does not return CURRENT_HARNESS.
