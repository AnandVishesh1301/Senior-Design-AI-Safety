# Design D2: Detailed System Design, Part 2

> Note added Dec 2, 2026 by Aniruddhan Ramesh. This is D2 as we submitted it for Assignment 7, and we keep its text unchanged. Its component names are the ones all later documents use. Its requirement IDs were renumbered in Requirements Document 1.0, so US1 to US5 are US-01 to US-05, AC1 to AC4 are AC-01.1 to AC-01.4, FR1 is REQ-06, FR2 is REQ-07, NFR1 is split into NFR-01 and NFR-02, NFR2 is NFR-08 and NFR3 is NFR-03. The current traceability matrix is Technical Specification Section 6, and the index Section 4 calls the chunk_table index is the chunk_lookup index in Technical Specification Section 3. Whether I9 gives part positions in characters, as Section 2 says, or in tokens, as the Context Gate example does, is still open as Requirements Document Q7. Open question 1 is Requirements Document Q1. The current requirements, interfaces and tests are in Requirements_Document.md, Technical_Specification.md and Test_Plan.md.

**Team:** Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh

**Advisor:** Dr. Tianyu Jiang

**Course:** Senior Design, Assignment 7: Detailed System Design, Part 2 (Design D2)

## 1. Header, conventions, and D2 overview

**Project title**
Agent-to-Agent Authentication via Private Provenance Watermarking

**Goal statement**
Let an AI agent decide how much to trust a piece of text based on a hidden, verifiable signal of who wrote it, rather than on what the text claims about itself.

**Conventions**
We use D0's component names, user stories US1 to US5, interfaces I1 to I12, and decisions DL1 to DL5. AC1 to AC4 are the acceptance criteria AC-01.1 to AC-01.4 from our Assignment 4 user stories.

D2 adds requirement IDs (FR and NFR), edge cases E1 to E10, and six numbered rationale entries.

In Figure 1, each rounded box is a state of one agent run and the black dot is where a run starts. Each arrow is a change of state, labeled with what causes it. Solid black arrows are the normal path, orange dashed arrows are failures where the run keeps working with less, and red dashed arrows are failures that return an error. Yellow notes give the label a reader gives the run's text in that state.

In Figure 2, blue boxes are steps inside components we build and gray dashed boxes are outside systems, as in D1. Solid arrows are the normal flow and circled numbers give the order. Dashed arrows are error paths. After an orange box the flow continues with less evidence, and a red box stops the flow. Every red path ends the same way, with the whole text labeled Unknown.

**Overview**
When one of our agents writes, the Watermarking Sampler picks each token so the text carries a hidden signal with three parts (D0). When an agent is about to read the text, the Context Gate sends it to the Verifier, which finds which agent wrote each part. The Trust Policy Engine turns that into a trust label, and the reading agent gets the text with a marker around each part.

D1 detailed two of the six components, the Provenance Registry and the Verifier's search. D2 finishes the other four, the Watermarking Sampler, the Key Manager, the Trust Policy Engine, and the Context Gate.

**Known gaps**
We have not measured how much the Sampler slows down writing. We timed the Verifier at about half a second for a 450-token text with 1,004 stored runs, but not at the 100,000 runs D0's prototype used. On the larger 7B and 8B models, the exact run is found less often than D0's length budget says. Key sharing, key rotation, and tests for edited or paraphrased text are not designed yet.

**Open questions**

1. How long should the Context Gate wait for the Verifier before it labels a text Unknown? One check took about 0.5 to 1.2 seconds with 1,004 stored runs, and we will set the limit after timing it at 100,000.
2. Is the direct search fast enough at 100,000 stored runs, or do we need D1's faster threshold search?
3. How will users receive the organization key, and how do we replace a key that leaks?

## 2. Finished components, the D2 diagrams

### Revised D0 interfaces

We changed four D0 interfaces. I1 sent the run details with every token, so now the Sampler gets them once in start_run and each token after that only carries the probabilities. I3 gets a second call, add_chunks, which stores the run's three codeword pieces for the Verifier's search, so the Registry never holds a key (rationale 3). In I5 the Verifier now returns its result to the Context Gate, which calls the Trust Policy Engine itself, so the time limit and the error handling sit in one place. The verification result in I9 and I10 no longer carries the nonce, which stays inside the Verifier, or the reader's harness ID, which the Context Gate already knows, and it now gives each part's character positions in the text the gate sent, so the gate can wrap that text directly.

### Watermarking Sampler

Daniel Vennemeyer owns the Watermarking Sampler (D0). It chooses each next token so the text carries the run's hidden signal (US1, US3).

**Data model.** No persistent data. While a run is going it holds the run's hidden run ID, its three codeword pieces, and the nonces it has already used, and it drops them when the run ends.

**Behavior.** When a run starts (Figure 1):

1. The writing agent's harness calls start_run with the run details.
2. The Sampler registers the run with the Registry and gets back a new hidden run ID (I3).
3. It gets the run's three codeword pieces from the Key Manager and stores them in the Registry.
4. If the Registry cannot be reached or there is no private key, the run writes without the private part and logs why, as D0 says. If the run details are missing, the run does not start.

For each message:

1. Pick a random nonce from 0 to 255 that this run has not used yet, so no two messages from the same run share a codeword and they cannot be linked.
2. Combine the run's codeword with the nonce to get this message's codeword.
3. For each token, use the previous two tokens and the general key to decide whether this position carries the general, organization, or private part.
4. Pick the token using that part's key, as in D1. If there are not yet two earlier tokens, or the same two tokens were already used, pick the token the normal way.

**Interface.**

| Method | Inputs | Output | Errors |
|---|---|---|---|
| start_run (I1, I3) | agent_id, project_id, harness_id, session_id, all required non-empty strings | carries_private_part, a boolean | INVALID_ARGUMENT, REGISTRY_UNAVAILABLE, KEY_MISSING |
| choose (I1) | next_token_probabilities, a list of floats | chosen_token, an integer | SAMPLING_FAILED, SAMPLER_PLAIN_FALLBACK |

**Errors.** INVALID_ARGUMENT means the run details are missing, and the run does not start. REGISTRY_UNAVAILABLE and KEY_MISSING are logged and the run writes without the private part, so its text can reach Same Organization at most. SAMPLER_PLAIN_FALLBACK means bad probabilities, so the token is picked the normal way and logged, as in D0's I1. SAMPLING_FAILED means no token could be picked at all, and the harness gets the error.

### Key Manager

Aniruddhan Ramesh owns the Key Manager (D0). It gives each component only the secret keys it is allowed to use (US1, US2, US3).

**Data model.** One key file per owner, readable only by the owner's account on the machine. It holds the general key, shared by everyone who uses the system, the organization key, shared inside one organization, and the private key, held only by the owner. The organization and private keys can be missing. The file also stores how the positions are split between the three parts, so a writer and a reader always agree.

**Behavior.**

1. At start, read the key file and check that only the owner can read it. If the file is missing, broken, or readable by others, stop with an error and never make up a new key in its place.
2. Keep the keys in memory until the program restarts.
3. Give the keys only to the Watermarking Sampler and the Verifier. The other components and the language model never see them, as D0's layers require.
4. Compute each run's three codeword pieces from the private key with a keyed hash, so the Registry can store the pieces without holding the key.

**Interface.**

| Method | Inputs | Output | Errors |
|---|---|---|---|
| load | key_file, a path | none | KEY_FILE_INVALID, CONFIG_INVALID |
| keys_for (I2, I6) | component, "sampler" or "verifier" | the key ring | KEY_REQUEST_REFUSED |
| codeword_pieces (I3) | hidden_run_id, a 32-bit integer | three 16-bit integers | INVALID_ARGUMENT, KEY_MISSING |

**Errors.** KEY_FILE_INVALID and CONFIG_INVALID stop the program at start. KEY_REQUEST_REFUSED means a component other than the Sampler or the Verifier asked for keys. KEY_MISSING means there is no private key, so the Sampler leaves out the private part (D0's I2).

### Provenance Registry and the revoke command

Vishesh Anand owns the Provenance Registry (D0). D1 gave it four tables and three methods. D2 adds two methods for the codeword pieces, and register_run now picks each hidden run ID at random.

| Method | Inputs | Output | Errors |
|---|---|---|---|
| add_chunks (I3) | hidden_run_id, and the run's three codeword pieces | none | INVALID_ARGUMENT, REGISTRY_UNAVAILABLE |
| chunk_table | none | every run's ID and its three pieces, for the Verifier's search | REGISTRY_UNAVAILABLE |

**Errors.** As in D1. INVALID_ARGUMENT means a bad input and nothing is stored. REGISTRY_UNAVAILABLE means the database file is locked or missing.

The administrator revokes a run with a small command-line tool, as D1 chose (I12). It takes a hidden run ID, calls revoke, and prints the confirmation, or prints the error and changes nothing. Revoked runs stay in the Registry, so their text still matches and is labeled Revoked (US4).

![Figure 1](D2_Figure1_Run_Lifecycle.png)

**Figure 1.** Life of an agent run.

### Verifier

Daniel Vennemeyer owns the Verifier (D0). D1 gave its search for the private part. D2 adds the organization check and what happens when something it depends on fails. It keeps no persistent data.

**Behavior.** After the private search, the Verifier checks each part of the text for the organization signal with the organization key, using the same kind of test D1 uses. It sets the organization signal only if the chance of seeing that much signal in plain text is at most one in a million. It runs the same check with the general key, which D0's record includes.

If something fails, the Verifier keeps going with less evidence and adds a warning to its result.

- If the scoring model is down, it uses the text-only test, as D0 and D1 say.
- If a key is missing, it skips that check (D0's I6).
- If the Registry cannot be reached, no part gets a run record, so nothing can be labeled above Same Organization (D0's I8).
- Any other error goes to the Context Gate.

**Interface.**

| Method | Inputs | Output | Errors |
|---|---|---|---|
| verify (I5, I9) | text, a string | the verification result (I9) | SCORER_UNAVAILABLE, KEY_MISSING, REGISTRY_UNAVAILABLE |

**Errors.** These three come back as warnings in the result instead of being raised, and the Verifier keeps going as above.

The result follows D0's I9. Each part of the text has its start and end, its general and organization signals, its hidden run ID and run record or null, the two chances from D1 (wrong match and confusion with another run), and whether the match was accepted.

### Trust Policy Engine

Vishesh Anand owns the Trust Policy Engine (D0). It turns a verification result into a trust label for each part of the text (US1, US2, US4, US5).

**Data model.** No persistent data.

**Behavior.** For each part of the text, the first rule that fits gives the label.

1. If the part's fields are broken, label it Unknown and log SPAN_MALFORMED, as D0's I9 says.
2. If it matched a revoked run, label it Revoked. This comes first so a revoked run is never labeled Current Harness.
3. If it matched a run in the reader's own harness, label it Current Harness. A teammate is any agent in the same harness, as D0 defines it.
4. If it matched any other run of ours, label it Historical Agent.
5. If it has the organization signal, label it Same Organization.
6. Otherwise label it Unknown.

Neighboring parts with the same label are then joined.

**Interface.**

| Method | Inputs | Output | Errors |
|---|---|---|---|
| label (I9, I10) | the verification result, and reader_harness_id | labeled parts (I10) | INVALID_ARGUMENT |

**Errors.** INVALID_ARGUMENT means the reader's harness ID is missing, and the Context Gate labels the whole text Unknown.

### Context Gate

Aniruddhan Ramesh owns the Context Gate (D0). It makes sure the reading agent receives incoming text only with trust labels attached (US1, US5).

**Data model.** No persistent data. It knows the reader's harness ID and its time limit from the configuration.

**Behavior.** For each incoming text (Figure 2):

1. If the text is empty or unreadable, pass it on labeled Unknown, as D0's I4 says.
2. Remove anything in the text that looks like a trust marker, so a writer cannot fake one.
3. Send the cleaned text to the Verifier and wait no longer than the time limit.
4. Send the result and the reader's harness ID to the Trust Policy Engine.
5. Wrap each part of the cleaned text in a marker that shows its label.
6. If any step fails or takes too long, label the whole text Unknown and log it. The reading agent never gets unlabeled text (D0's I11).

The marker shows only the label, never the hidden run ID or the run record, so the reading agent learns nothing private (AC3).

**Interface.**

| Method | Inputs | Output | Errors |
|---|---|---|---|
| receive (I4, I11) | incoming_text, a string | labeled_text, the text with fake markers removed and a trust marker around each part | none |

**Errors.** receive never raises. A failure is logged as VERIFY_TIMEOUT or GATE_FAIL_CLOSED and the whole text is labeled Unknown.

**Example.** Using D0's I9 example, tokens 0 to 148 match planner-2's run in harness-17, tokens 149 to 171 were added by someone else, and the reader is in harness-17. The Verifier trims 12 tokens at the edge between the two parts so that added text is not trusted, so the trusted part ends at token 136.

```
Request:   ContextGate.receive(incoming_text="<172 tokens of text>")
Response:  <trust label="CURRENT_HARNESS">[text of tokens 0 to 136]</trust>
           <trust label="UNKNOWN">[text of tokens 137 to 171]</trust>
```

![Figure 2](D2_Figure2_Reading_Errors.png)

**Figure 2.** How incoming text gets a trust label, with every error path. This is the riskiest flow, because a mistake here trusts text more than it should.

### Authentication and notifications

There are no user accounts or passwords, since everything runs on one machine (D0). Whoever can read the key file holds the keys, and whoever can write the Registry file can register or revoke runs. There are no notifications either. A running harness is not told about a revoke, because the Verifier checks the Registry on every read, so the change shows up at the next read. Neither one has data, steps, or an interface of its own.

### Configuration

The configuration is read once at start and does not change while the program runs. Each run saves the values it used next to its output.

| Setting | Default | Used by |
|---|---|---|
| Share of positions for each part | 80 percent for the private part (rationale 5) | Sampler, Verifier |
| Wrong-match limit | one in a billion (DL5) | Verifier |
| Confusion limit | one in a million (D1) | Verifier |
| Number of stored runs the search is sized for | 100,000 (D0) | Verifier |
| Use the scoring model | yes (DL2) | Verifier |
| Verifier time limit | set after timing (open question 1) | Context Gate |
| Reader's harness ID | none, required | Context Gate |
| Key file | none, required | Key Manager |
| Registry file | none, required | Registry |
| Log folder | none, required | Logging |

**Behavior.** Read the values from a file or the command line, fill in defaults, and check them. If a value is missing or out of range, stop before anything runs.

| Method | Inputs | Output | Errors |
|---|---|---|---|
| load_config | config_file, a path or none, and the command-line values | the settings above | CONFIG_INVALID |

### Logging

Each program writes one local log file with one event per line, giving the time, the component, the code, and the hidden run ID when there is one. Keys are never logged. Components log the warnings and errors named in this document, and a revoke is logged as RUN_REVOKED. If the log cannot be written, the program prints one warning and keeps going, and logging never changes a label. Components write each event with one call, log_event(component, code, hidden_run_id), which never raises.

## 3. Edge cases and error handling

Edge cases that end in the same decision share a row, so one row can cover more than one component. Across the ten rows every component has all four categories, boundary values, timing and concurrency, bad or missing input, and outside dependencies. Each decision is to retry, degrade, fall back, or return an error. Figure 1 shows the writing side and Figure 2 the reading side.

| ID | Component | Category | Edge case | Decision | Handled by | Recoverable |
|---|---|---|---|---|---|---|
| E1 | Key Manager, Configuration | Boundary, Input, Outside | The key file or configuration is missing, broken, out of range or readable by others | Return an error and stop at start, and never make up a key. If only the organization or private key is missing, the system runs without that part. | load, load_config | Yes, once the file is fixed |
| E2 | Sampler, Key Manager, Configuration, Verifier | Timing | The key file or configuration changes while running, or a run is registered during a search | Changes apply after a restart, and a search uses the runs that existed when it started. | load, load_config, verify | Yes, on restart or the next read |
| E3 | Sampler, Verifier, Context Gate | Boundary | A text is too short or too weak to match, or it is empty or unreadable | No run matches, so the text is labeled Same Organization at most, and otherwise Unknown. | choose, verify, receive | No, for that text |
| E4 | Sampler, Registry | Boundary | A new hidden run ID is already taken, or a run has used all 256 nonces | Pick a new random ID. A run that has used every nonce stops with an error, and the harness starts a new run. | choose, register_run | Yes |
| E5 | Sampler, Registry, Trust Policy Engine | Input | Run details are missing, a Registry call gets a bad input, or a part's fields are broken | Return an error and change nothing. A broken part is labeled Unknown. | start_run, Registry methods, label | Yes |
| E6 | Registry, Sampler, Trust Policy Engine | Outside, Timing | The Registry file is missing or locked, or two writes happen at once | Try again while the file is locked, then return an error. The Sampler writes without the private part, and readers get Same Organization at most. | Registry methods, start_run, label | Yes, once the file is back |
| E7 | Verifier, Context Gate | Outside, Timing | The scoring model is down, or the Verifier fails or takes too long | Without the scoring model the Verifier uses the text-only test, and any other failure labels the whole text Unknown. | verify, receive | Yes, on the next read |
| E8 | Verifier, Context Gate | Input | Someone adds text to a teammate's message or writes a fake trust marker | Trim 12 tokens at the edges of each trusted part, and remove fake markers before the text is checked. | verify, receive | No, for added text already trusted |
| E9 | Trust Policy Engine | Boundary, Timing | A run is revoked while it is in the reader's harness, or after its text was already labeled | Revoked always wins, and text already delivered shows Revoked at the next read. | label | Yes |
| E10 | Logging | All four | The log grows too large, a warning fires on every token, an event would hold a key, or the disk is full | Start a new file, log once per message, write only the fixed fields, and keep going if the disk is full. | log_event | Yes |

On the reading side every row ends with a lower label, Unknown, or an error, which is what DL5 asks for.

## 4. Requirements traceability table

The US rows are our Assignment 4 user stories, with their priorities and the acceptance criteria they cover. The FR and NFR rows come from D0's design and decision log.

| ID | Requirement | Priority | Design elements | How | Gap |
|---|---|---|---|---|---|
| US1 | Recognize text from agents in the same active harness (AC1) | Primary | Sampler message steps, verify (I9), label rule 3, Figure 2 | The private part carries the run ID, and rule 3 gives Current Harness only when the run's harness matches the reader's. | On Qwen2.5-7B the exact run is found in 53 percent of 200-token texts, so short teammate messages often come out Unknown. |
| US2 | Match earlier agent text to stored records and label it Historical Agent (AC2) | Primary | add_chunks, lookup (I8), label rule 4, Figure 1 | Each run's pieces are stored when it starts, so its text still matches after the run ends. | None |
| US3 | Recognize text from the user's organization without revealing it | Secondary | Organization key, Verifier organization check, label rule 5, E1 | Only someone with the organization key can run the check, and the marker shows only the label. | How users receive the organization key is not designed yet. |
| US4 | Revoke a run without changing its text, and never label it Current Harness (AC4) | Secondary | revoke (I12), revoke command, label rule 2, E9, Figure 1 | Revoking sets one flag in the Registry, and rule 2 runs before rule 3. | None |
| US5 | Keep human writing labeled Unknown, and accept a match only if the chance it is wrong is at most one in a billion (AC3, DL5) | Hidden | verify accept limits (D1), label rule 6, trust marker (I11), E3 | Human text has no signal, so it fails the accept limits, which count every run and nonce searched, and ends at rule 6. | None, and we have seen no false matches. |
| FR1 | Label each part of a text separately (DL4) | Must | verify edge trimming, receive step 5, E8 | Each part gets its own marker, and 12 tokens are cut at each edge of a trusted part. | When 5 tokens are added to the end of a teammate's text, 28 percent of trials still trust some of them. |
| FR2 | Never pass unlabeled text to the reading agent (D0's I11) | Must | receive step 6, Figure 2 red paths, E3, E7 | Every failure on the reading side ends with the whole text labeled Unknown. | None |
| NFR1 | Writing and reading stay within D0's time budgets, with writing adding only 1 to 2 percent | Should | choose on the GPU, verify, chunk_table index (D1), receive time limit, E7, E10 | The sampler's extra work runs on the GPU, the index avoids scanning every run, and a slow read falls back to Unknown. | Writing time is not measured yet, and reading was timed at about half a second per text with 1,004 stored runs, not 100,000. |
| NFR2 | Run on one machine with free, open models and no server (D0) | Must | Function calls in one process, SQLite file (D1) | Every component is a local module, and the Registry is one local file. | None |
| NFR3 | Keys stay in the provenance layer, and the Registry never holds one (D0) | Must | keys_for, add_chunks, E1 | Only the Sampler and the Verifier get keys, and the Registry stores only codeword pieces. | None |

**Reverse check.** Every design element traces back to a row above except two. The general signal check changes no label, so we keep it only for auditing. register_run can take a chosen ID, which we keep only for tests.

## 5. Design rationale

These build on D0's decision log, DL1 to DL5, without repeating it.

1. We chose vLLM to serve the models over plain Hugging Face Transformers, because it already supports the Gumbel-max decoding our sampler builds on and it batches requests from many agents much faster (D1). We accepted the trade-off that vLLM only installs on Linux machines with NVIDIA GPUs, which makes it harder for others to adopt, because all of our components run on the Cincy NLP lab GPUs anyway (D1).

2. We chose SQLite for the Registry over a JSON file or PostgreSQL, because it is one local file with no server, and it enforces unique IDs and makes each revoke all or nothing (US4). We accepted the trade-off of only one writer at a time, because writes only happen when a run is registered or revoked (D1, E6).

3. We chose to have the Key Manager compute each run's codeword pieces and the Registry only store them over letting the Registry compute them, because then a leaked Registry file does not let anyone fake our text. We accepted the trade-off of registering a run in two calls, because if the second call fails the run only loses its private part, which D0's I3 already allows.

4. We chose a fresh nonce for every message over one fixed codeword per run, because a fixed codeword would let anyone link messages from the same run (US3). We accepted the trade-off of a search 256 times larger and a limit of 256 messages per run, because a bigger nonce would make the search bigger again.

5. We chose to give the private part 80 percent of the positions over D1's half, because it raised exact-run recovery on Qwen2.5-7B from 14 to 53 percent at 200 tokens and from 59 to 89 percent at 300, without changing the one-in-a-billion limit. We accepted the trade-off of the organization check getting only a tenth of the positions, which we have not tuned, because every label above Same Organization depends on the private part.

6. We chose to trust only the parts of a text with strong evidence, cutting 12 tokens at each edge, over trusting the whole text once it matches, because an attacker can add text to a teammate's message. When we added 5 tokens to the end of a teammate's text, trusting the whole text also trusted the added tokens in 54 percent of trials, and trimming cut that to 28 percent. We accepted the trade-off that the reader sees less of a teammate's own text, about 18 percent of it instead of 61 percent, because trusting an attacker's text is worse than missing a teammate's (DL5).

## 6. Peer design review notes

The full notes are in Peer_Review_Notes.md.
