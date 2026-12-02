# Design D1: Detailed System Design, Part 1

> Note added Dec 2, 2026 by Aniruddhan Ramesh. This is D1 as we submitted it for Assignment 6, and we keep its text unchanged. Three things in it are out of date. Section 2 says agents in the same session are teammates, but Q4 was closed on Oct 14, 2026 after we discussed it with Dr. Jiang, and a teammate is now an agent in the same harness (D2, Requirements Document Q4, Technical Specification Section 7). D1 names Python 3.11, and the stack is now Python 3.12, as the Technical Specification 1.0 change log (Nov 4, 2026) says. D1 gives part positions in tokens and D2 gives them in characters, which is still open as Requirements Document Q7, and the Technical Specification uses token positions until then. The current requirements, interfaces, data model and traceability matrix are in Requirements_Document.md, Technical_Specification.md and Test_Plan.md, where D1's AgentRun and CodewordChunk are the agent_run and codeword_chunk tables and US1 to US5 are US-01 to US-05.

**Team:** Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh

**Advisor:** Dr. Tianyu Jiang

**Course:** Senior Design, Assignment 6: Detailed System Design, Part 1 (Design D1)

## 1. Header, scope, and conventions

**Project title**
Agent-to-Agent Authentication via Private Provenance Watermarking

**Goal statement**
Let an AI agent decide how much to trust a piece of text based on a hidden, verifiable signal of who wrote it, rather than on what the text claims about itself.

**Scope**
This document details two of the six D0 components, the Provenance Registry and the Verifier, and defers the Watermarking Sampler, the Key Manager, the Trust Policy Engine, and the Context Gate to D2.

**Conventions**
We use D0's component names, user stories US1 to US5, interfaces I1 to I12, and decisions DL1 to DL5.

In Figure 1, each box is a table and each line is a foreign key link. PK marks a primary key, FK a foreign key, and IX two fields indexed together. The number at each end of a line gives the cardinality, where 1 means exactly one, 0..* zero or more, and 3 exactly three.

In Figure 2, blue boxes are components we build and gray dashed boxes are outside systems. Arrows show data flow, a two-headed arrow is a request and its reply, and circled numbers give the order. Figure 2 shows steps, not stored data, so it has no keys or cardinality.

## 2. Data model, the D1 diagram

The Registry stores one record per agent run, found by its hidden run ID. It has four tables. A Harness is the software that runs one or more agents together on one task, and it records which project the task belongs to. A Session is one stretch of work inside a harness, and agents in the same session are teammates. 'AgentRun' is one agent working in one session, and holds the run's hidden run ID, its agent ID, its session, and whether it has been revoked. 'CodewordChunk' is one of the three 16-bit pieces of the codeword the watermark hides in the text, and each row holds the run it belongs to, its position from 0 to 2, and its value.

![Figure 1](D1_Figure1_Data_Model.png)

**Figure 1.** Registry data model.

| Decision | Choice | Why |
|---|---|---|
| Entity or attribute | AgentRun and CodewordChunk are tables. Agent, project, and revoked are plain fields. | Each run needs its own hidden ID and revoke flag (US2, US4). Storing the three chunks as rows lets one index search all three positions. |
| One-to-many or many-to-many | Every link is one-to-many | Each session has one harness, each run one session, and each chunk one run. A shared chunk value is not a link. |
| Indexes | hidden_run_id, and chunk_pos with chunk_value | Lookup and revoke find runs by hidden ID (I8, I12), and the search finds them by chunk value. |

We chose SQLite over a JSON file. It is one local file, as D0 requires, and it enforces unique IDs and valid links and makes each revoke all or nothing (US4). With a JSON file we would have to write those checks and the crash handling ourselves.

## 3. Core algorithms

### Find the agent run (Verifier)

This is the computation that breaks the product if it is slow or wrong.

**1. What it does.** The Verifier finds which agent run wrote each part of an incoming text. Every incoming text goes to the Context Gate, which passes it to the Verifier before the reading agent sees it (I5). The Verifier gets the private key from the Key Manager (I6) and uses it to read the hidden run ID out of the text. It looks that ID up in the Registry (I8) and sends the result to the Trust Policy Engine (I9). It accepts a match only if the chance it is wrong is at most one in a billion (DL5).

**2. Inputs and outputs.**

Inputs:

- text_tokens, a list of integers (I7)
- private_key, bytes, from the Key Manager (I6)
- the Registry's CodewordChunk index
- token_probabilities, a list of floats from the scoring model, when it is available (I7)

Output, one entry per span of the text, following D0's I9 record:

- start and end, integer token positions
- hidden_run_id, an integer or null
- nonce, an integer from 0 to 255 or null
- false_match_bound, a float or null, the chance the match is wrong
- confusion_bound, a float or null, the chance it is another of the owner's runs
- accepted, a boolean

**How it works.**

1. Hash the previous two tokens with the key to find the positions that carry the private signal, about half the text, skipping prompt tokens and repeated contexts.
2. At each of those positions, score every possible 16-bit chunk value and add it to a table for that chunk.
3. Search the tables from the top score down for the run and nonce whose three chunks score best, and stop once nothing left can beat it, or return no match if nothing can pass.
4. Use a Gamma test to get the chance the best score happened by luck, corrected for how many runs and nonces were searched, and the chance of confusing it with a run that shares its chunks.
5. Accept the match only if those chances are at most 10⁻⁹ and 10⁻⁶, then mark the watermarked spans with window tests and a two-state hidden Markov model (DL4).

**3. Complexity.** Scoring depends only on message length, so it costs the same however many runs are stored. The search is what grows. Done directly, it takes about 77 million lookups per message at our 100,000 runs and 7.7 billion at 100 times that, which is too slow, so this is where the system breaks first. At that size we need the threshold search in step 3, which stops early on watermarked text. We will check it against the direct version and measure real times before tuning.

**4. Why we chose it.**

- A readable run ID in the text would let outsiders read it (US3).
- Scoring every run over the full text without the chunk tables would take billions of hashes per message.
- A learned classifier gives no provable bound on wrong matches (DL5).
- The scoring model raises exact-run identification from 76% to 97% at 200 tokens (DL2), so we use it and keep the text-only test as a fallback.

**5. Edge cases.**

- Empty text, or text with no private positions, gets no match and is labeled Unknown (US5).
- Copied text is not counted twice, because repeated contexts are scored once.
- Near-ties between two runs fail the confusion test and return no match.
- Human writing never comes close to passing, so the search ends early.
- In mixed text, only the watermarked spans get a match.
- If the scoring model is down, the Verifier uses the text-only test and adds a SCORER_UNAVAILABLE warning (I7).
- If the Registry is down, no part can get a label above Same Organization (I8).

![Figure 2](D1_Figure2_Reading_Flow.png)

**Figure 2.** How incoming text gets a trust label. Source file: D1_Call_Sequence.html.

## 4. Build-versus-reuse decisions

| Piece | Build or reuse | Library | License | Why |
|---|---|---|---|---|
| Model serving and decoding | Reuse | vLLM | Apache-2.0 | Already supports the Gumbel-max decoding our watermark builds on. |
| Registry storage | Reuse | SQLite | Public domain | Indexed lookups and safe writes in one local file. |
| Token probabilities for the scoring model | Reuse | PyTorch, Transformers | BSD-3, Apache-2.0 | Our prototype already uses them. |
| Hashing | Reuse | Python hashlib | PSF | We do not write our own cryptography. |
| Probability math | Reuse | SciPy | BSD-3 | Computes very small Gamma probabilities accurately. |
| Decoder search | Build | None | Ours | Depends on our own codeword layout. |
| Trust rules | Build | None | Ours | Specific to our project. |

## 5. API contract

The Registry's three methods are Python calls inside one process, as in D0. A failed call raises one of the error codes below. Types follow D0's I3, I8, and I12, and no field has units because every value is an ID or a flag.

| Method | Inputs | Output | Errors |
|---|---|---|---|
| Registry.register_run (I3) | agent_id, project_id, harness_id, session_id, all required non-empty strings | hidden_run_id, a 32-bit integer | INVALID_ARGUMENT, REGISTRY_UNAVAILABLE |
| Registry.lookup (I8) | hidden_run_id, a required 32-bit integer | {agent_id, project_id, harness_id, session_id: string, revoked: boolean} | INVALID_ARGUMENT, NOT_FOUND, REGISTRY_UNAVAILABLE |
| Registry.revoke (I12) | hidden_run_id, a required 32-bit integer | {revoked: boolean} | INVALID_ARGUMENT, NOT_FOUND, REGISTRY_UNAVAILABLE |

**Errors.** INVALID_ARGUMENT means an input is missing or has the wrong type, and the caller must fix it. NOT_FOUND means no run has that ID, so nothing changes and the Verifier treats the span as unmatched. REGISTRY_UNAVAILABLE means the database file is locked or missing. Then registration leaves out the private signal as in D0, lookup cannot give Current Harness, Historical Agent, or Revoked, and the administrator retries a failed revoke. Revoking twice is safe and returns the same confirmation.

**Example.** With D0's I9 run, the Sampler calls register_run for planner-2 in session-88, harness-17, project senior-design, and gets a new hidden run ID. Later the Verifier finds that ID in a message and calls lookup, which returns the four IDs with revoked false. Once the administrator revokes the run, lookups return revoked true and the text is labeled Revoked.

```
Request:   Registry.lookup(hidden_run_id=1067580433)
Response:  {"agent_id": "planner-2", "project_id": "senior-design",
            "harness_id": "harness-17", "session_id": "session-88",
            "revoked": false}
```

**Versioning.** The Registry file stores a schema version. Adding an optional field is a minor change that older callers can ignore, and removing, renaming, or retyping a field is a breaking major change. The hidden run ID stays 32 bits in every version because existing text carries it.

## 6. Technology choices with justification

### Backend language (Python 3.11)

The AI libraries we need, like PyTorch, Transformers, vLLM, NumPy, and SciPy, are written for Python, and the team has used it in earlier AI projects, including this prototype. Python is free under the PSF license, and these libraries are open source with large communities. Pure Python is slow per token, so the heavy math runs in NumPy and PyTorch on compiled code and the GPU. We passed over Rust because although it is faster, it is too complex to build with for this project and would cut us off from the Python model libraries.

### Model serving (vLLM)

vLLM is an inference engine that enables fast and efficient LLM inference, and it already supports the Gumbel-max decoding our sampler builds on, so we do not write our own model server. It is free under Apache-2.0, has a large open-source community and compatible with several LLMs ranging from various families and sizes. We passed over plain Hugging Face Transformers because it batches requests much slower and would slow down with many agents at once.

### Database (SQLite)

The Registry only stores and looks up run records on one machine, so SQLite fits. The team has prior experience with SQL, and SQLite needs no setup. It is public domain, widely used, and comes with Python. Indexed lookups stay fast as runs grow, and writes only happen on register or revoke. It is one local file, so there is no server to host or pay for and private records stay on the machine. We passed over PostgreSQL because it needs a running server, which D0 ruled out, and we do not need many writers at once.

### Frontend (plain-text trust markers and a command-line tool)

Agents read text, so trust labels are markers around each part of the text. The one human action, revoking a run (I12), is a single command. We already write command-line tools with Python's argparse, which is well documented and part of the standard library under the PSF license. Adding markers is one pass over the text, and both run locally with nothing to host or pay for. We passed over a React dashboard because it is more than what is needed for the current scope and utility.

### Hosting and hardware (Cincy NLP lab GPUs)

Every component runs on one machine with GPU compute from the Cincy NLP lab and calls the others as plain Python functions. The team already has PyTorch and vLLM set up there, and both have large open-source communities. The GPUs are free for us, so hosting costs nothing and needs no license. Local inference keeps the sampler fast, since it runs once per token and a network call each time would add delay.
