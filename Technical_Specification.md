# Technical Specification Document

Project: Agent-to-Agent Authentication via Private Provenance Watermarking  
Team: Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh  
Advisor: Dr. Tianyu Jiang  
Version: 1.2, Dec 2, 2026, tracing to Requirements Document version 1.2

## 1. Version and change log

| Version | Date | Change | Author |
|---|---|---|---|
| 1.0 | Nov 4, 2026 | First version, tracing to Requirements Document 1.0. It collects D0's interfaces with D2's revisions, D1's data model and API, and our technology stack. Three things changed since the Week 7 review of D2. D1 named Python 3.11, but the team repository's pyproject.toml pins Python 3.12, so the stack now says 3.12. D2 gives no name to the error when a run uses all 256 nonces, so we named it NONCES_USED_UP. The test case IDs in Section 6 are new, and our Week 10 test plan will use them. | Aniruddhan Ramesh |
| 1.1 | Nov 11, 2026 | Traces to Requirements Document 1.1. Section 7 now records our advisor meetings with Dr. Jiang and the changes they produced. | Vishesh Anand |
| 1.2 | Dec 2, 2026 | Traces to Requirements Document 1.2. No interface, method, error code, requirement or test case ID changed. The Section 6 matrix now names each design element that belongs to one component by its D2 component (Watermarking Sampler, Key Manager, Provenance Registry, Verifier, Trust Policy Engine, Context Gate, Configuration, Logging), so for example "ContextGate.receive step 5" is now "Context Gate receive step 5" and "rule 5" is now "Trust Policy Engine rule 5". The REQ-05, NFR-01, NFR-02 and NFR-03 rows now list the D2 elements that D2's rows US5, NFR1 and NFR3 gave and our 1.0 matrix left out, which are the Context Gate trust marker and E3 for REQ-05, Logging and E10 for NFR-01, the Context Gate time limit and E7 for NFR-02, and E1 for NFR-03. Section 6 now states the test case numbering rule the way the IDs are actually built, and it says where each requirement's source story is. Section 2 notes that D0's figures show interfaces from before D2, Section 3 says how the class names match the D2 component names, and the schema notes D1's entity names. Section 7 is unchanged, and Requirements Document Q10 and Q16 track its two open items. | Aniruddhan Ramesh |

## 2. Architecture summary

The system has six components that we build, plus Configuration and Logging, which all of them use. They sit in two layers below the agents, as in D0 ([Figure 1](Design_Diagrams/D0_Block_Diagram.png)). The provenance layer is the Watermarking Sampler, Key Manager, Provenance Registry and Verifier, and it is the only layer that holds keys and run records. The policy layer is the Trust Policy Engine and Context Gate, and it decides how much the reading agent should trust each part of a text. Agents reach our system only through the Sampler when they write and the Context Gate when they read.

Everything is deployed on one machine with Cincy NLP lab GPUs. The components are Python modules in one process that call each other as plain functions. vLLM serves the writing model and the Verifier runs the scoring model with PyTorch and Transformers on the same machine (D1), the Registry is one SQLite file, and the keys sit in one key file readable only by its owner. There is no server and no network call (NFR-08, CON-01).

Data moves in two flows. In the writing flow ([D0 Figure 2](Design_Diagrams/D0_Data_Flow_Flow_A_Writing.png), [D2 Figure 1](Design_Diagrams/D2_Figure1_Run_Lifecycle.png)), the harness calls start_run, and the Sampler registers the run with the Registry, gets back a hidden run ID, gets the run's codeword pieces from the Key Manager and stores them in the Registry. After that, the Sampler picks every token with choose. In the reading flow ([D0 Figure 3](Design_Diagrams/D0_Data_Flow_Flow_B_Reading.png), [D2 Figure 2](Design_Diagrams/D2_Figure2_Reading_Errors.png)), the harness hands each incoming text to the Context Gate. The gate removes fake markers and sends the text to the Verifier, which uses the keys, the scoring model and the Registry to find which run wrote each part. The gate then gives that result to the Trust Policy Engine and wraps each part in a trust marker. An administrator revokes a run with the revoke command, which changes one flag in the Registry. The Registry's tables are in [D1 Figure 1](Design_Diagrams/D1_Figure1_Data_Model.png).

We use D2's component names, and in running text the Sampler is the Watermarking Sampler and the Registry is the Provenance Registry, as D2 writes them. We added this note on Dec 2, 2026. D0 Figures 1 to 3 show the interfaces from before D2 revised I1, I3, I5, I9 and I10 (D2 Section 2), so Section 3 of this document is the current version of every interface. D0 Figure 3's length budget (80 percent at 150 tokens and 97 percent at 200) is not what D2 measured on Qwen2.5-7B, which is 53 percent at 200 tokens and 89 percent at 300 (REQ-01). D0 Figure 2 says the prototype adds about 11 percent to writing time, while D2 says writing time is not measured yet, and Requirements Document Q15 asks which is right.

## 3. Interfaces and data formats

### Component boundaries

Interface IDs are D0's, with D2's revisions. Every call is an in-process Python function call unless the row says otherwise.

| ID | Boundary | Inputs | Outputs | Format | Protocol | Error behavior |
|---|---|---|---|---|---|---|
| I1 | Writing harness to Watermarking Sampler | Run details once (agent_id, project_id, harness_id, session_id), then next_token_probabilities for each token | carries_private_part once, then chosen_token for each token | Python strings, list of floats, integer | start_run once per run, choose once per token | Missing run details return INVALID_ARGUMENT and the run does not start. Bad probabilities return SAMPLER_PLAIN_FALLBACK, and the token is picked the normal way and logged. If no token can be picked, SAMPLING_FAILED goes to the harness. |
| I2 | Key Manager to Sampler | Component name "sampler" | Key ring with the general key and, when present, the organization and private keys | bytes | keys_for at run start | KEY_MISSING means the run writes without the private part and logs it (REQ-10). |
| I3 | Sampler to Registry and Key Manager | Run details, then the hidden run ID and its three codeword pieces | hidden_run_id, a 32-bit integer, and three 16-bit integers | SQLite rows | register_run, codeword_pieces and add_chunks, once per run | REGISTRY_UNAVAILABLE or KEY_MISSING means the run writes without the private part and logs why (REQ-10). |
| I4 | Reading harness to Context Gate | incoming_text | labeled_text (I11) | UTF-8 string | receive for every incoming text | Empty or unreadable text is passed on labeled Unknown. |
| I5 | Context Gate to Verifier | The text with fake markers removed | Verification result (below) | Python dict in the JSON shape below | verify, which the gate waits on up to the time limit (Q1) | A timeout or any raised error is logged as VERIFY_TIMEOUT or GATE_FAIL_CLOSED, and the whole text is labeled Unknown (REQ-07). |
| I6 | Key Manager to Verifier | Component name "verifier" | Key ring | bytes | keys_for at start | A missing key means the Verifier skips that check and adds KEY_MISSING to its warnings. |
| I7 | Verifier to scoring model | text_tokens, a list of integers | token_probabilities, a list of floats | Number lists | Local model call on the same machine | SCORER_UNAVAILABLE means the Verifier uses the text-only test and keeps going (REQ-11). |
| I8 | Verifier to Registry | Nothing for chunk_table, hidden_run_id for lookup | Every run's codeword pieces, and one run record | SQLite rows returned as dicts | Local database read | REGISTRY_UNAVAILABLE means no part gets a run record, so no label goes above Same Organization. NOT_FOUND means that part is unmatched. |
| I9, I10 | Context Gate to Trust Policy Engine | Verification result and reader_harness_id | Labeled parts, each with start, end and trust_label | Python dict and list | label | A missing reader_harness_id returns INVALID_ARGUMENT, and the gate labels the whole text Unknown. A broken part is logged as SPAN_MALFORMED and labeled Unknown. |
| I11 | Context Gate to reading agent | Labeled text | None | Plain text with trust markers | The harness's normal input to the agent | The agent never gets unlabeled text, and on any failure the whole text is wrapped as Unknown. |
| I12 | Administrator to Registry | hidden_run_id on the command line | Printed confirmation {"revoked": true} | Command line in, JSON out | Local revoke command, which calls Registry.revoke | An unknown ID prints NOT_FOUND and nothing changes. REGISTRY_UNAVAILABLE prints the error, and the administrator runs it again. Revoking twice is safe. |
| None | Every component to Logging | component, code, hidden_run_id or none | One line in the log file | Text line | log_event | log_event never raises. If the log cannot be written, the program prints one warning and keeps going. |
| None | Startup to Configuration | Config file path or none, and command-line values | The settings below | Key-value settings | load_config once at start | CONFIG_INVALID stops the program before anything runs. |

### Method table

Our API is a set of Python methods, so this table lists every method the way an endpoint table would. Each class is a D2 component written without spaces, so WatermarkingSampler is the Watermarking Sampler, KeyManager the Key Manager, Registry the Provenance Registry, TrustPolicyEngine the Trust Policy Engine and ContextGate the Context Gate. load_config belongs to Configuration and log_event to Logging.

| Method | Inputs | Output | Errors |
|---|---|---|---|
| WatermarkingSampler.start_run | agent_id, project_id, harness_id, session_id, all non-empty strings | carries_private_part, boolean | INVALID_ARGUMENT, REGISTRY_UNAVAILABLE, KEY_MISSING |
| WatermarkingSampler.choose | next_token_probabilities, list of floats | chosen_token, integer | SAMPLING_FAILED, SAMPLER_PLAIN_FALLBACK, NONCES_USED_UP |
| KeyManager.load | key_file, a path | None | KEY_FILE_INVALID, CONFIG_INVALID |
| KeyManager.keys_for | component, "sampler" or "verifier" | Key ring | KEY_REQUEST_REFUSED |
| KeyManager.codeword_pieces | hidden_run_id, 32-bit integer | Three 16-bit integers | INVALID_ARGUMENT, KEY_MISSING |
| Registry.register_run | agent_id, project_id, harness_id, session_id, all non-empty strings | hidden_run_id, a random unused 32-bit integer | INVALID_ARGUMENT, REGISTRY_UNAVAILABLE |
| Registry.add_chunks | hidden_run_id and three 16-bit pieces | None | INVALID_ARGUMENT, REGISTRY_UNAVAILABLE |
| Registry.lookup | hidden_run_id | {agent_id, project_id, harness_id, session_id, revoked} | INVALID_ARGUMENT, NOT_FOUND, REGISTRY_UNAVAILABLE |
| Registry.revoke | hidden_run_id | {revoked: true} | INVALID_ARGUMENT, NOT_FOUND, REGISTRY_UNAVAILABLE |
| Registry.chunk_table | None | Every run's ID and three pieces | REGISTRY_UNAVAILABLE |
| Verifier.verify | text, a string | Verification result | Returns SCORER_UNAVAILABLE, KEY_MISSING and REGISTRY_UNAVAILABLE as warnings in the result. Any other error goes to the Context Gate, which labels the whole text Unknown. |
| TrustPolicyEngine.label | Verification result, reader_harness_id | Labeled parts | INVALID_ARGUMENT |
| ContextGate.receive | incoming_text, a string | labeled_text | Never raises. Logs VERIFY_TIMEOUT or GATE_FAIL_CLOSED. |
| load_config | config_file or none, command-line values | Settings | CONFIG_INVALID |
| log_event | component, code, hidden_run_id or none | None | Never raises |

D2 says a run that has used every nonce stops with an error (E4) but gives the error no name, so NONCES_USED_UP is the name we use for it.

### Registry database schema

This is D1's data model as SQLite tables, where D1's AgentRun and CodewordChunk are the agent_run and codeword_chunk tables. The file stores its schema version in `user_version`. Adding an optional field is a minor change, and removing, renaming or retyping a field is a breaking change. The hidden run ID stays 32 bits in every version, because text already written carries it (D1).

```sql
CREATE TABLE harness (
  harness_id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL);
CREATE TABLE session (
  session_id TEXT PRIMARY KEY,
  harness_id TEXT NOT NULL REFERENCES harness(harness_id));
CREATE TABLE agent_run (
  hidden_run_id INTEGER PRIMARY KEY CHECK (hidden_run_id BETWEEN 0 AND 4294967295),
  session_id TEXT NOT NULL REFERENCES session(session_id),
  agent_id TEXT NOT NULL,
  revoked INTEGER NOT NULL DEFAULT 0 CHECK (revoked IN (0, 1)));
CREATE TABLE codeword_chunk (
  hidden_run_id INTEGER NOT NULL REFERENCES agent_run(hidden_run_id),
  chunk_pos INTEGER NOT NULL CHECK (chunk_pos IN (0, 1, 2)),
  chunk_value INTEGER NOT NULL CHECK (chunk_value BETWEEN 0 AND 65535),
  PRIMARY KEY (hidden_run_id, chunk_pos));
CREATE INDEX chunk_lookup ON codeword_chunk (chunk_pos, chunk_value);
PRAGMA user_version = 1;
```

### Verification result (I5, I9)

The Verifier returns one entry for each part of the text, plus a list of warnings. This example is D0's 172-token text, where tokens 0 to 148 come from planner-2's run in harness-17 and tokens 149 to 171 were added by someone else. Until Q7 is settled, start and end are given in D0's token positions.

```json
{
  "warnings": [],
  "spans": [
    {"start": 0, "end": 137, "general_signal": true, "organization_signal": true,
     "hidden_run_id": 1067580433,
     "run_record": {"agent_id": "planner-2", "project_id": "senior-design",
                    "harness_id": "harness-17", "session_id": "session-88",
                    "revoked": false},
     "false_match_bound": 2.0e-11, "confusion_bound": 1.0e-7, "accepted": true},
    {"start": 137, "end": 172, "general_signal": false, "organization_signal": false,
     "hidden_run_id": null, "run_record": null,
     "false_match_bound": null, "confusion_bound": null, "accepted": false}
  ]
}
```

start and end are integers and the end is not included. The two signals and accepted are booleans. hidden_run_id is a 32-bit integer or null, run_record is the Registry record or null, and false_match_bound and confusion_bound are floats or null. warnings is a list of error codes. The first part ends at 137 because the Verifier trims 12 tokens at the edge between the two parts (REQ-06). D0's example comes from before D1 added the confusion chance, so the 1.0e-7 here only shows the shape of the field.

### Trust markers (I11)

The Context Gate wraps each part in a marker that shows only the label (REQ-12). The label is one of CURRENT_HARNESS, HISTORICAL_AGENT, SAME_ORGANIZATION, REVOKED or UNKNOWN.

```
<trust label="CURRENT_HARNESS">[text of tokens 0 to 136]</trust>
<trust label="UNKNOWN">[text of tokens 137 to 171]</trust>
```

### Key file, configuration and log

The key file holds the general key, the organization key and the private key, where the last two can be missing, along with how positions are split between the three parts. The Key Manager refuses to load it unless only the owner's account can read it (NFR-04). The configuration is read once at start, and each run saves the values it used next to its output.

| Setting | Default | Used by |
|---|---|---|
| Share of positions for the private part | 80 percent (D2 rationale 5) | Sampler, Verifier |
| Wrong-match limit | One in a billion | Verifier |
| Confusion limit | One in a million | Verifier |
| Number of stored runs the search is sized for | 100,000 | Verifier |
| Use the scoring model | Yes | Verifier |
| Verifier time limit | Set from T13's measurement (Q1) | Context Gate |
| Reader's harness ID, key file, Registry file, log folder | None, all required | Context Gate, Key Manager, Registry, Logging |

Each log line has the time, the component, the code and the hidden run ID when there is one. Keys never go in the log (NFR-03).

### Error codes

| Code | Raised by | What happens |
|---|---|---|
| INVALID_ARGUMENT | Sampler, Key Manager, Registry, Trust Policy Engine | A missing or wrongly typed input, so nothing is stored or the run does not start. |
| REGISTRY_UNAVAILABLE | Registry | The file is locked or missing. Writers lose the private part, and readers get Same Organization at most. |
| NOT_FOUND | Registry | No run has that ID, so the part is unmatched or the revoke changes nothing. |
| KEY_MISSING | Key Manager | No private or organization key, so that part of the signal is skipped. |
| KEY_FILE_INVALID, CONFIG_INVALID | Key Manager, Configuration | The program stops at start. |
| KEY_REQUEST_REFUSED | Key Manager | A component other than the Sampler or Verifier asked for keys. |
| SAMPLER_PLAIN_FALLBACK, SAMPLING_FAILED, NONCES_USED_UP | Sampler | The token is picked normally and logged, or the harness gets the error. |
| SCORER_UNAVAILABLE | Verifier | The text-only test is used instead. |
| SPAN_MALFORMED | Trust Policy Engine | That part is labeled Unknown. |
| VERIFY_TIMEOUT, GATE_FAIL_CLOSED | Context Gate | The whole text is labeled Unknown. |
| RUN_REVOKED | Revoke command | Logged when a run is revoked. |

## 4. Technology stack

| Layer | Choice | Justification |
|---|---|---|
| Language | Python 3.12, pinned in pyproject.toml | PyTorch, Transformers, vLLM, NumPy and SciPy are Python libraries, and our prototype is in Python (D1). Every component is a local module (NFR-08). |
| Environment | uv with uv.lock | Everyone installs the same versions on the lab GPU nodes (CON-03). |
| Model serving | vLLM 0.30.0 | It already supports the Gumbel-max decoding the Sampler builds on, and it batches requests from many agents quickly (D2 rationale 1, NFR-01). It needs Linux and NVIDIA GPUs, which our lab machines have (CON-03). |
| Model math | PyTorch 2.13.0 built for CUDA 12.9, and Transformers 5 | They give the scoring model's token probabilities (REQ-01, REQ-11). |
| Models | Qwen2.5-7B as the main test model, and small open models from 0.5 to 4 billion parameters | They are free and open (CON-02), and D2's measured rates for REQ-01, REQ-05 and REQ-06 come from Qwen2.5-7B. |
| Registry storage | SQLite through Python's sqlite3 | One local file with no server (CON-01). It enforces unique IDs and makes each revoke all or nothing (NFR-05, REQ-04). |
| Hashing | Python hashlib, as a keyed hash | We don't write our own cryptography, and the Registry stores only hashed codeword pieces (NFR-03). |
| Probability math | SciPy and NumPy | They compute the very small Gamma probabilities behind the one-in-a-billion limit (REQ-05). |
| Command line | argparse | The revoke command is one command with one argument (NFR-06). |
| Logging | loguru, already in pyproject.toml, writing one local file | One line per event with fixed fields, so a key can never be logged (NFR-03). |
| Testing | pytest, pytest-mock and ruff | Already in the repository's dev dependencies, and they run every Test row in Section 6. |
| Hardware | Cincy NLP lab GPUs | They are free for us (CON-02) and run both models on one machine (CON-03, NFR-08). |

## 5. Known constraints

| ID | Constraint | What it rules out or forces |
|---|---|---|
| CON-01 | Everything runs locally on one machine. | It rules out a central verification server, microservices and any network call in the writing loop, and it forces function calls in one process and a SQLite file. |
| CON-02 | Only free, open models and tools. | It rules out paid model APIs and forces us to run open-weight models ourselves with vLLM. |
| CON-03 | One machine that can run both models, the Cincy NLP lab GPUs. | It forces Linux with NVIDIA GPUs and limits us to models that fit next to the scoring model, and it rules out laptops without an NVIDIA GPU. |
| CON-04 | Private text, keys and records stay on the user's machine. | It rules out sending text or records to any outside service, and it forces markers that show only the label and keys that stay in the provenance layer (REQ-12, NFR-03). |
| CON-05 | Three people, Jan 11 to Apr 29, 2027, about four hours a week each. | It forces the 17-task plan in Assignment 8 with its protected weeks, and it puts the Won't items in the Requirements Document out of this release. |

## 6. Traceability matrix

Every requirement and constraint names a design element, so no row is ORPHANED. Must and Should requirements get three test cases each, and Could requirements and constraints get one. To build a test case ID we write the requirement's two-digit number followed by the case number, which gives a three-digit number, and add 200 to it for NFR IDs and 300 for CON IDs. So REQ-01's cases are TC-011 to TC-013, NFR-01's are TC-211 to TC-213 and CON-01's is TC-311. This works while REQ IDs stay below 20, and if we pass that we will move to four digits and log it. REQ-14 is Planned because the probe research (T10) has no design yet, and CON-05 traces to the Assignment 8 plan, while every other row is designed in D0, D1 or D2. Each requirement's source story is in Requirements Document Sections 5 and 6, and each design element that belongs to one D2 component starts with that component's name. NFR-08, CON-02, CON-03 and CON-05 trace to whole-system choices or to the plan rather than to one component.

| Req ID | Description | Design Component (D0/D1/D2) | Status | Test Case |
| ------ | ----------- | --------------------------- | ------ | --------- |
| REQ-01 | Teammate text labeled Current Harness, with the run found in at least 89 percent of 300-token texts | Watermarking Sampler message steps (D2), Verifier search (D1), Trust Policy Engine rule 3 (D2) | Designed | TC-011, TC-012, TC-013 |
| REQ-02 | Earlier runs labeled Historical Agent and never Current Harness | Provenance Registry add_chunks and lookup (D1, D2), Trust Policy Engine rule 4 (D2) | Designed | TC-021, TC-022, TC-023 |
| REQ-03 | Organization signal labeled Same Organization, and Unknown without the key | Key Manager organization key (D2), Verifier organization check (D2), Trust Policy Engine rule 5 (D2) | Designed | TC-031, TC-032, TC-033 |
| REQ-04 | Revoke by hidden run ID, then Revoked at the next read | Provenance Registry revoke and the revoke command (D1, D2), Trust Policy Engine rule 2, E9 (D2) | Designed | TC-041, TC-042, TC-043 |
| REQ-05 | Accept a match only within the one-in-a-billion and one-in-a-million limits, so human text stays Unknown | Verifier accept limits (D1), Trust Policy Engine rule 6 (D2), Context Gate trust marker (I11), E3 (D2), DL5 (D0) | Designed | TC-051, TC-052, TC-053 |
| REQ-06 | Each part labeled on its own with 12-token trimming, added text trusted in at most 28 percent of trials | Verifier edge trimming, Context Gate receive step 5, E8 (D2), DL4 (D0) | Designed | TC-061, TC-062, TC-063 |
| REQ-07 | Never pass unlabeled text, and a Verifier or labeling failure labels the whole text Unknown | Context Gate receive step 6, Figure 2 red paths, E3 and E7 (D2), I11 (D0) | Designed | TC-071, TC-072, TC-073 |
| REQ-08 | Fake trust markers removed before checking | Context Gate receive step 2, E8 (D2) | Designed | TC-081, TC-082, TC-083 |
| REQ-09 | A fresh nonce for every message, and an error after 256 | Watermarking Sampler message step 1, E4, rationale 4 (D2) | Designed | TC-091, TC-092, TC-093 |
| REQ-10 | Keep writing without the private part when the Registry or private key is missing | Watermarking Sampler start_run, E6 (D2), I3 (D0) | Designed | TC-101, TC-102, TC-103 |
| REQ-11 | Text-only test with a warning when the scoring model is down | Verifier fallback, E7 (D2), I7 (D0) | Designed | TC-111, TC-112, TC-113 |
| REQ-12 | Markers show only the label, never IDs, records or keys | Context Gate marker (D2), I11 (D0) | Designed | TC-121, TC-122, TC-123 |
| REQ-13 | General signal reported for auditing, never changing a label | Verifier general check, general_signal in the result, and the reverse check (D2) | Designed | TC-131 |
| REQ-14 | Linear probe flags risky Unknown text better than chance | Context Gate (D0), as the extension planned in Assignment 8 task T10 | Planned | TC-141 |
| NFR-01 | Writing slows down by at most 2 percent | Watermarking Sampler choose on the GPU (D2), Logging once per message, E10 (D2), D0 Figure 2 budget | Designed | TC-211, TC-212, TC-213 |
| NFR-02 | At most 40 ms per checked token with 100,000 stored runs | Verifier search, Provenance Registry chunk_lookup index on chunk_pos and chunk_value (D1), Context Gate receive time limit, E7 (D2), D0 Figure 3 budget | Designed | TC-221, TC-222, TC-223 |
| NFR-03 | Keys only reach the Sampler and Verifier, and never the Registry, log or markers | Key Manager keys_for, Provenance Registry add_chunks, E1, rationale 3 (D2), D0 layers | Designed | TC-231, TC-232, TC-233 |
| NFR-04 | Refuse to start on a missing, broken or shared key file | Key Manager load, E1 (D2) | Designed | TC-241, TC-242, TC-243 |
| NFR-05 | No duplicate IDs, all-or-nothing revoke, retry when locked | Provenance Registry SQLite schema and API (D1), E4 and E6 (D2) | Designed | TC-251, TC-252, TC-253 |
| NFR-06 | Revoke with one command, Revoked at the next read | Provenance Registry and the revoke command, with the Provenance Registry checked on every read (D2) | Designed | TC-261, TC-262, TC-263 |
| NFR-07 | Bad settings stop the program with an error naming the setting | Configuration load_config, E1 (D2) | Designed | TC-271 |
| NFR-08 | One machine, free open models, one SQLite file, no server | Layered and pipeline patterns (D0), Provenance Registry SQLite file (D1), all eight D2 components as function calls in one process (D2) | Designed | TC-281, TC-282, TC-283 |
| CON-01 | Local only, no server | Rejected microservices and client-server patterns (D0), Provenance Registry SQLite file (D1) | Designed | TC-311 |
| CON-02 | Free, open models and tools | Build-versus-reuse table (D1), D0 Constraints | Designed | TC-321 |
| CON-03 | One machine with Cincy NLP lab GPUs | Hosting and hardware choice (D1), rationale 1 (D2) | Designed | TC-331 |
| CON-04 | Private data stays on the machine | Provenance layer (D0), Context Gate marker shows only the label (D2) | Designed | TC-341 |
| CON-05 | Three people, Jan 11 to Apr 29, 2027 | Assignment 8 plan, Tables 1 and 2 | Designed | TC-351 |

## 7. Advisor review record

Our advisor, Dr. Tianyu Jiang, follows the project through regular Wednesday one-on-one meetings with Vishesh, where Vishesh updates him on progress and design decisions. These are the meetings that shaped this document and the Requirements Document.

| Date | Format | What we discussed | Changes it produced |
|---|---|---|---|
| Oct 14, 2026 | One-on-one | Whether a teammate should mean the same session or the same harness, and his concern that short messages carry little signal, so the writer is hard to identify | A teammate now means the same harness (D2), and Q4 in the Requirements Document is closed. D2 gave the private part 80 percent of positions, which raised exact-run recovery at 200 tokens from 14 to 53 percent, and REQ-01 is measured on 300-token texts. |
| Oct 21, 2026 | One-on-one | Whether the watermark does better than simpler options, such as signing messages or keeping a log of what our agents wrote | Added Q10 to the Requirements Document, and our prototype tests now compare the watermark against those options. |
| Nov 11, 2026 (scheduled) | Walkthrough of both documents and the traceability matrix | Planned: the Must list, the 28 percent limit in REQ-06 (Q5) and the reading time budget in NFR-02 | We will log the changes from this meeting as version 1.2 in both change logs. |
