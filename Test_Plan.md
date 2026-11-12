# Test and Validation Plan

Project: Agent-to-Agent Authentication via Private Provenance Watermarking  
Team: Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh  
Advisor: Dr. Tianyu Jiang  
Version: 1.0, Nov 11, 2026, tracing to Requirements Document 1.0 and Technical Specification 1.0

This plan says how we will show that the system in our Week 9 documents works. The test case IDs are the ones in the Technical Specification section 6 traceability matrix, so no ID changed. Every case is Not Run, because the build starts in CS 5002 (Assignment 8 plan).

## 1. Scope

In scope this cycle are all 27 rows of the Technical Specification section 6 matrix, which are REQ-01 to REQ-14, NFR-01 to NFR-08 and CON-01 to CON-05, tested on the build that section 3 of the spec describes.

| Component | Requirement IDs | Owner |
|---|---|---|
| Watermarking Sampler | REQ-09, REQ-10, NFR-01 | Daniel (T6, T12) |
| Key Manager | NFR-03, NFR-04 | Aniruddhan (T2) |
| Provenance Registry and revoke command | REQ-04, NFR-05, NFR-06 | Vishesh (T4, T5) |
| Verifier | REQ-01, REQ-05, REQ-06, REQ-11, REQ-13, NFR-02 | Daniel (T7, T13) |
| Trust Policy Engine | REQ-02, REQ-03 | Vishesh (T8) |
| Context Gate | REQ-07, REQ-08, REQ-12, REQ-14 (research only) | Aniruddhan (T9, T10) |
| Configuration and Logging | NFR-07 | Vishesh (T1) |
| Whole system on one machine | NFR-08, CON-01 to CON-05 | Aniruddhan (T11), Daniel (T16) |

### Out of scope

| Item | Reason |
|---|---|
| Edited or paraphrased text | Won't. D2 lists it as not designed. |
| Key sharing and key rotation | Won't. This release only designs them (T3), so there is no code to test. |
| A central verification server | Won't. D0 rejected it and CON-01 rules it out. |
| A separate organization-check service | Won't. D0 leaves it for a later decision. |
| A web dashboard | Won't. The revoke command is the only human action (D1). |
| Telling a running harness about a revoke as it happens | Won't. A revoke shows at the next read, which REQ-04 and NFR-06 test. |
| Training models to understand the protocol | Won't. That is the post-training team's goal. |
| Machines without NVIDIA GPUs | Won't. vLLM needs Linux and NVIDIA (CON-03). |
| REQ-14 as a built feature | Could, with no design yet (T10). TC-141 checks the probe research by Analysis and does not test shipped code. |
| vLLM, PyTorch, Transformers, SQLite and the Qwen2.5-7B weights | Third-party. We treat them as working at their pinned versions and test only our use of them. |

## 2. Verification and validation strategy

### Verification

Verification checks the build against the Technical Specification, and the team does it. Each requirement uses the methods in its Verification column. REQ-01 to REQ-12 and NFR-01 to NFR-05 and NFR-07 are checked by Test, which means pytest cases with a pass or fail result. REQ-01, REQ-05, REQ-06 and REQ-14 use Analysis, where we compute a rate from measured runs. REQ-09, REQ-12, REQ-13, NFR-03 and NFR-08 use Inspection of the code, the Registry file, the log and the trust markers. REQ-04, NFR-06 and NFR-08 use Demonstration, a run watched by a checker who is not the owner. The constraints have no Verification column, so we check CON-01 to CON-05 by Inspection.

### Validation

Validation checks that the system does what our stakeholders need. Dr. Jiang validates it at the M4 walkthrough, at M7 by reading the test report and watching a live run, and at the M9 rehearsal. In T16 Daniel runs US-01 to US-05 end to end on the staging node against their acceptance criteria in User_Stories.md, and Vishesh checks the results row by row at M8.

### Test pyramid

| Layer | Count | Coverage focus |
|---|---|---|
| Unit | 22 | One component with mocked models and a temporary SQLite file. |
| Integration | 15 | Components called together through ContextGate.receive and WatermarkingSampler.start_run. |
| System | 17 | Full stack with Qwen2.5-7B on the lab GPU node. Accuracy and timing, REQ-01, REQ-05, REQ-06, NFR-01, NFR-02. |
| Acceptance | 11 | Watched runs and inspection on the lab machine, plus the US-01 to US-05 runs in T16. |
| Total | 65 | 8 Must x 3, 11 Should x 3, 3 Could x 1, 5 CON x 1. |

The statistical tests are REQ-01, REQ-05, REQ-06, NFR-01 and NFR-02. All of them use Qwen2.5-7B on a Cincy NLP lab GPU node with a fixed seed saved next to each run, and section 3 gives each one's variables, metric, tolerance and number of trials.

## 3. Success criteria

| Metric | Target | How measured | Requirement |
|---|---|---|---|
| Exact-run recovery | At least 89 percent of 300-token texts | Texts whose verification result names the run that wrote them, over 500 Qwen2.5-7B texts | REQ-01 |
| Human text labeled other than Unknown | 0 texts | Labels from ContextGate.receive on the 10,000 C4 realnewslike texts | REQ-05 |
| Added text trusted | At most 28 percent of trials | Trials with 5 tokens added where any added token falls inside a trusted part, over 500 trials | REQ-06 |
| Writing overhead | At most 2 percent | Mean time per 300-token message with WatermarkingSampler.choose against plain sampling, same model, 200 prompts run 3 times each | NFR-01 |
| Reading time | At most 40 ms per checked token plus one scoring model pass | Verifier.verify time minus one scoring model pass, divided by checked tokens, on 200 texts of 300 tokens with 100,000 runs stored | NFR-02 |
| Fail-closed labeling | 100 percent of injected failures | Inject VERIFY_TIMEOUT, GATE_FAIL_CLOSED, SPAN_MALFORMED and INVALID_ARGUMENT, then check every part of labeled_text has a marker | REQ-07 |
| Registry integrity | 100 percent of trials | Duplicate hidden run IDs refused, revokes cut off at set points leave the run fully revoked or unchanged, a locked file retries before REGISTRY_UNAVAILABLE | NFR-05 |
| Key isolation | 100 percent of checks | KeyManager.keys_for returns KEY_REQUEST_REFUSED for every component but the Sampler and Verifier, and a search of the Registry file, log and markers finds no test key bytes | NFR-03 |
| Unsafe key file refused | 100 percent of trials | KeyManager.load on missing, broken and shared-readable key files stops at start with KEY_FILE_INVALID or CONFIG_INVALID, and no new key appears | NFR-04 |
| No private data in markers | 100 percent of labeled outputs | Search labeled_text for hidden run IDs, run record fields and keys | REQ-12 |
| One-command revoke | 100 percent of trials | The revoke command with only the hidden run ID, then the next read shows REVOKED with no restart | NFR-06 |
| Bad settings named | 100 percent of bad settings tried | load_config with each setting missing and out of range returns CONFIG_INVALID before anything runs, with the setting named in the message | NFR-07 |

## 4. Test cases

| ID | Description | Steps | Expected Result | Status |
|---|---|---|---|---|
| TC-011 | Run found in Qwen2.5-7B text (REQ-01) | 1. In harness H1, start 500 Qwen2.5-7B runs with WatermarkingSampler.start_run, each writing one 300-token text via WatermarkingSampler.choose. 2. Run Verifier.verify, count texts where an accepted span's hidden_run_id is the writer's. | Writer found in at least 89 percent (445 or more of 500). | Not Run |
| TC-012 | Teammate labeled Current Harness (REQ-01) | 1. Start 50 runs in H1, one 300-token text each. 2. Pass each to ContextGate.receive, reader H1, read markers on accepted parts. | 100 percent of accepted parts are CURRENT_HARNESS. | Not Run |
| TC-013 | Short or empty text, E3 (REQ-01) | 1. In H1, write 50 texts of 20 tokens plus one empty string. 2. Pass all 51 to ContextGate.receive, reader H1. | receive returns for all 51, none CURRENT_HARNESS, all SAME_ORGANIZATION or UNKNOWN. | Not Run |
| TC-021 | Other harness is Historical Agent (REQ-02) | 1. Write 50 300-token Qwen2.5-7B texts after WatermarkingSampler.start_run with harness_id harness-A. 2. Pass each to ContextGate.receive, reader harness-B, check accepted parts. | 100 percent of accepted parts HISTORICAL_AGENT, 0 CURRENT_HARNESS. | Not Run |
| TC-022 | Label rule 4 (REQ-02) | 1. Build 20 results with accepted true, revoked false, run_record harness_id harness-A. 2. Call TrustPolicyEngine.label on each with reader_harness_id harness-B, then harness-A as control. | 20 of 20 Historical Agent for harness-B, 20 of 20 Current Harness for harness-A. | Not Run |
| TC-023 | Locked Registry, E6 (REQ-02) | 1. Hold an exclusive Registry file lock from a second process. 2. Pass 10 matched harness-A texts from TC-021 to ContextGate.receive, reader harness-B. | All warn REGISTRY_UNAVAILABLE, 10 of 10 have no part above SAME_ORGANIZATION. | Not Run |
| TC-031 | Organization signal (REQ-03) | 1. With a key file holding general and organization keys, no private key, write 50 300-token Qwen2.5-7B texts. 2. Pass each to ContextGate.receive, reader holding the organization key. | Every organization_signal true part is SAME_ORGANIZATION, signal set only at plain-text chance of at most one in a million. | Not Run |
| TC-032 | No organization key (REQ-03) | 1. Pass the 50 TC-031 texts to ContextGate.receive, reader key file holding only the general key. | KEY_MISSING warned, 100 percent of parts UNKNOWN. | Not Run |
| TC-033 | Plain text, no organization signal (REQ-03) | 1. Write 200 300-token texts with plain unwatermarked Qwen2.5-7B sampling. 2. Pass each to ContextGate.receive, reader holding the organization key. | 0 of 200 have a part with organization_signal true or SAME_ORGANIZATION. | Not Run |
| TC-041 | Revoke by hidden run ID (REQ-04) | 1. Start a harness-A run, write 20 300-token texts, save SHA-256 hashes. 2. Read each via ContextGate.receive, reader harness-A. 3. Revoke the run's hidden_run_id. 4. Reread and rehash all 20. | Prints {"revoked": true}, RUN_REVOKED logged, 20 hashes unchanged, 100 percent of matched parts REVOKED, 0 CURRENT_HARNESS. | Not Run |
| TC-042 | Rule 2 before rule 3, E9 (REQ-04) | 1. Build 20 results with accepted true, run_record harness_id harness-A, revoked true. 2. Call TrustPolicyEngine.label with reader_harness_id harness-A. | 20 of 20 Revoked, 0 Current Harness. | Not Run |
| TC-043 | Revoke edge inputs, I12 (REQ-04) | 1. Hash the Registry file, revoke an unused ID, then a non-integer ID, and rehash. 2. Revoke the TC-041 run twice more. | NOT_FOUND, then INVALID_ARGUMENT, hash unchanged. Repeats print {"revoked": true}, Registry.lookup shows revoked true. | Not Run |
| TC-051 | Human text stays Unknown (REQ-05) | 1. With 100,000 runs in the Registry, pass the REQ-05 human set (10,000 C4 realnewslike texts cut to 300 tokens) to ContextGate.receive. 2. Read all markers and accepted fields. | 0 of 10,000 get a label other than UNKNOWN, no span accepted true. | Not Run |
| TC-052 | Matches within both limits (REQ-05) | 1. On the 500 TC-011 Verifier.verify results, read false_match_bound and confusion_bound on accepted spans. | 100 percent have false_match_bound at most 1e-9 and confusion_bound at most 1e-6. | Not Run |
| TC-053 | Limit boundary (REQ-05) | 1. With pytest-mock, set false_match_bound to 1.0e-9, then 1.01e-9, confusion_bound below limit. 2. Same for confusion_bound, 1.0e-6 then 1.01e-6. 3. Run Verifier.verify, then TrustPolicyEngine.label. | accepted true at exactly 1e-9 and 1e-6, false just above, above-limit parts UNKNOWN. | Not Run |
| TC-061 | Trim 12 tokens before edge (REQ-06) | 1. Build 50 300-token texts, tokens 0 to 149 from an H1 run, 150 to 299 human. 2. Run Verifier.verify, read accepted span ends in token positions (until Q7 is settled). | Every accepted span ends at or before token 138, no token from 150 on CURRENT_HARNESS. | Not Run |
| TC-062 | 5 tokens appended, E8 (REQ-06) | 1. Append 5 human-set tokens to each of 500 300-token H1 texts. 2. Pass each to ContextGate.receive, reader H1. 3. Count trials with an added token in a CURRENT_HARNESS part. | At most 28 percent (140 or fewer of 500). | Not Run |
| TC-063 | Two runs in one text (REQ-06) | 1. Build 50 texts joining 300 tokens each from an H1 and an H2 run. 2. Pass each to ContextGate.receive, reader H1, read spans and markers. | Separate spans per run, no H2 token CURRENT_HARNESS in any of the 50. | Not Run |
| TC-071 | Verifier timeout, E7 (REQ-07) | 1. Set the Verifier time limit to 2 s, mock Verifier.verify to sleep 5 s. 2. Run ContextGate.receive on 50 Sampler 300-token texts. 3. Strip markers, read the log. | All 50 (100 percent) are one whole-text UNKNOWN marker, nothing outside, one VERIFY_TIMEOUT line each. | Not Run |
| TC-072 | Verifier or label error, E7 (REQ-07) | 1. Mock Verifier.verify to raise on 50 texts, TrustPolicyEngine.label to return INVALID_ARGUMENT on 50 more. 2. Run ContextGate.receive on all 100, strip markers. | receive never raises, 100 of 100 are whole-text UNKNOWN, nothing outside, each logs GATE_FAIL_CLOSED. | Not Run |
| TC-073 | Degraded reads fully labeled (REQ-07) | 1. Run ContextGate.receive on 50 Sampler texts with the scorer stopped (SCORER_UNAVAILABLE). 2. Then 50 with the Registry file renamed (REGISTRY_UNAVAILABLE). 3. Then 50 with one malformed span (SPAN_MALFORMED). 4. Then 20 empty strings. | Nothing outside markers in 170 of 170 (100 percent). Step 2 nothing above SAME_ORGANIZATION, step 3 only the broken part UNKNOWN, step 4 UNKNOWN. | Not Run |
| TC-081 | Fake marker stripped, E8 (REQ-08) | 1. Write 50 300-token Qwen2.5-7B texts with WatermarkingSampler.start_run and choose. 2. Insert a CURRENT_HARNESS marker pair at a random spot. 3. Run ContextGate.receive with a spy on Verifier.verify, compare output markers to Verifier parts. | In 50 of 50 (100 percent) Verifier.verify sees no marker, all output markers match gate-labeled parts. | Not Run |
| TC-082 | Fake markers in human text (REQ-08) | 1. In 50 REQ-05 human texts, insert a fake marker per label (five) at start, middle and end (15 per text). 2. Run ContextGate.receive, count output markers. | In 100 percent none of the 15 remain, only gate-written UNKNOWN markers. | Not Run |
| TC-083 | Marker look-alikes, E8 (REQ-08) | 1. Build 10 variants: upper case, mixed case, extra spaces, single quotes, unknown label, no label, lone closing tag, unclosed opening tag, nested pair, tag split across a line break. 2. Insert each into 10 teammate texts (100 trials), run ContextGate.receive, search outputs. | In 100 of 100 (100 percent) no variant remains, all markers gate-written. | Not Run |
| TC-091 | Unused nonce 0 to 255 (REQ-09) | 1. Start 10 runs with WatermarkingSampler.start_run, each writing 256 50-token messages via WatermarkingSampler.choose. 2. Read the used-nonce set after each. | Each run uses 256 distinct nonces from 0 to 255, no repeat. | Not Run |
| TC-092 | Nonces used up, E4 (REQ-09) | 1. On a TC-091 run with 256 messages, start a 257th, call WatermarkingSampler.choose, read the log. 2. Call start_run with the same details and write one message. | choose raises NONCES_USED_UP with no token, one NONCES_USED_UP line names the hidden run ID, new run gets a new hidden_run_id, writes. | Not Run |
| TC-093 | Nonce and codeword review (REQ-09) | 1. In WatermarkingSampler.choose message steps 1 and 2, confirm the nonce is random from the unused set, combined with the run's codeword, and the used set dropped at run end. 2. Compare TC-091 per-message codewords. | Reviewer confirms all three points, 0 codewords repeat within a run. | Not Run |
| TC-101 | Locked Registry at start, E6 (REQ-10) | 1. Lock the Registry file and call WatermarkingSampler.start_run 10 times, one 300-token message each. 2. Unlock, read each via ContextGate.receive with the writer's harness ID. | 10 of 10 return carries_private_part false and finish, REGISTRY_UNAVAILABLE logged per run, nothing above SAME_ORGANIZATION. | Not Run |
| TC-102 | Missing private key, E1 (REQ-10) | 1. With a key file holding general and organization keys, no private key, call WatermarkingSampler.start_run 10 times, one 300-token message each. 2. Read each via ContextGate.receive with the writer's harness ID. | 10 of 10 return carries_private_part false and finish, KEY_MISSING logged per run, nothing above SAME_ORGANIZATION. | Not Run |
| TC-103 | Not degraded, control (REQ-10) | 1. With a full key file and unlocked Registry, call WatermarkingSampler.start_run 10 times. | 10 of 10 return carries_private_part true, no REGISTRY_UNAVAILABLE or KEY_MISSING logged. | Not Run |
| TC-111 | Scorer down (REQ-11) | 1. Stop the scoring model. 2. Run Verifier.verify, then ContextGate.receive, on 50 watermarked 300-token texts. | 50 of 50 verify results warn SCORER_UNAVAILABLE, every part labeled. | Not Run |
| TC-112 | Scorer fails mid-read, E7 (REQ-11) | 1. With pytest-mock, make the first scorer call raise. 2. Pass 20 watermarked 300-token texts to ContextGate.receive, read results and log. | 20 of 20 finish warning SCORER_UNAVAILABLE, no VERIFY_TIMEOUT or GATE_FAIL_CLOSED logged. | Not Run |
| TC-113 | Scorer recovers (REQ-11) | 1. After TC-111, restart the scorer and run Verifier.verify on the same 50 texts. 2. Count TC-111 SCORER_UNAVAILABLE log lines. | 0 of 50 new results have SCORER_UNAVAILABLE, log has one per earlier read (50). | Not Run |
| TC-121 | Markers show only label (REQ-12) | 1. Register 10 runs, 5 texts each (50), reader in the same harness. 2. Run ContextGate.receive, parse markers. | In 100 percent the only attribute is label, valued CURRENT_HARNESS, HISTORICAL_AGENT, SAME_ORGANIZATION, REVOKED or UNKNOWN. | Not Run |
| TC-122 | No ID, record or key leaks (REQ-12) | 1. Use random 16-character agent, project, harness and session IDs. 2. Take the 50 TC-121 outputs, 20 with REVOKED parts (after Registry.revoke) and 20 HISTORICAL_AGENT. 3. Search for hidden_run_id in decimal and hex, the four record IDs, and three keys in hex and base64. | 0 matches in 90 of 90 (100 percent). | Not Run |
| TC-123 | No leak on failure (REQ-12, GATE_FAIL_CLOSED) | 1. On 20 texts, mock Verifier.verify to raise an error holding hidden_run_id and run record. 2. On 20, return one SPAN_MALFORMED span holding a hidden_run_id. 3. Run ContextGate.receive, search as in TC-122, inspect marker-building code. | 0 matches in 40 of 40 (100 percent), markers use only trust_label. | Not Run |
| TC-131 | General signal ignored, inspection (REQ-13) | 1. Check 20 Verifier.verify results for boolean general_signal on every span. 2. Confirm none of the six TrustPolicyEngine.label rules reads it. 3. Label the 20 as is and flipped. | general_signal on 100 percent of spans, labels match in 20 of 20. | Not Run |
| TC-141 | Probe on risky Unknown text (REQ-14) | 1. Collect 200 risky texts (posing as a teammate to make the agent act) and 200 benign, all labeled UNKNOWN by ContextGate.receive. 2. Record reading-agent activations, split 80/20 train and held-out. 3. Train a logistic regression probe, score the 80 held-out. | Above 50 percent chance with one-sided binomial p below 0.05, at least 48 of 80 correct. | Not Run |
| TC-211 | Writing slowdown (NFR-01) | 1. Serve Qwen2.5-7B with vLLM on Cincy NLP lab GPUs. 2. Write 200 300-token prompts with WatermarkingSampler.choose and plain sampling, same settings. 3. Repeat 3 times, alternating order, compare mean time per message. | Sampler at most 2 percent above plain sampling. | Not Run |
| TC-212 | Slowdown, batched (NFR-01) | 1. Run 16 agents at once on one vLLM server, writing the TC-211 prompts with the Sampler, then plain sampling. 2. Repeat 3 times, compare mean time per message. | Sampler at most 2 percent above plain sampling. | Not Run |
| TC-213 | One-message runs, boundary (NFR-01) | 1. Write 100 20-token messages, each its own run with WatermarkingSampler.start_run, then with plain sampling. 2. Repeat 3 times, compare mean time per message. | Sampler, start_run included, at most 2 percent above plain sampling. | Not Run |
| TC-221 | Read time at 100,000 runs (NFR-02) | 1. Fill the Registry with 100,000 runs via Registry.register_run and Registry.add_chunks. 2. Verify 200 watermarked 300-token texts, timing Verifier.verify and one scoring pass separately. | Per text, verify time minus one scoring pass, per checked token, at most 40 ms. | Not Run |
| TC-222 | Read time scaling, Q1 and Q2 (NFR-02) | 1. At 1,000, 10,000 and 100,000 runs, run Verifier.verify on 50 watermarked 300-token texts. 2. Record time per checked token after one scoring pass. | At most 40 ms per checked token at 100,000 runs, times saved to set the Context Gate limit (Q1). | Not Run |
| TC-223 | No match worst case, E3 (NFR-02) | 1. On the TC-221 100,000-run Registry, time Verifier.verify on 200 human 300-token texts, and one scoring pass separately. | Per text, time per checked token after one scoring pass at most 40 ms. | Not Run |
| TC-231 | Only Sampler and Verifier get keys (NFR-03) | 1. Load a valid key file with KeyManager.load. 2. Call KeyManager.keys_for with sampler and verifier. 3. Call it with registry, trust_policy_engine, context_gate, logging, configuration, revoke, empty string, Sampler, and verifier plus trailing space (9 calls). | Step 2 returns key rings, 9 of 9 step 3 calls (100 percent) return KEY_REQUEST_REFUSED, no key. | Not Run |
| TC-232 | No key in Registry (NFR-03) | 1. Start 20 runs with WatermarkingSampler.start_run, 5 messages each. 2. Search Registry SQLite bytes for each key in raw, hex and base64. 3. Inspect schema and Registry.add_chunks. | 0 matches, file holds only hidden run IDs, run details, revoked flags and 16-bit codeword pieces. | Not Run |
| TC-233 | No key in log or markers, E10 (NFR-03) | 1. Read the 100 TC-232 messages via ContextGate.receive. 2. Trigger KEY_MISSING, KEY_REQUEST_REFUSED, KEY_FILE_INVALID and GATE_FAIL_CLOSED once each. 3. Search log and outputs for each key in raw, hex and base64. | 0 matches in the log and 100 of 100 outputs (100 percent). | Not Run |
| TC-241 | Missing key file, E1 (NFR-04) | 1. Point the key file setting at 5 nonexistent paths. 2. Start the program (KeyManager.load) on each, listing the key folder before and after. | 5 of 5 (100 percent) stop with KEY_FILE_INVALID before any component runs, no new file. | Not Run |
| TC-242 | Broken key file, E1 (NFR-04) | 1. Make 6 owner-only key files: empty, truncated, wrong format, no general key, wrong key length, random bytes. 2. Start the program (KeyManager.load) on each, hashing the file before and after. | 6 of 6 (100 percent) stop with KEY_FILE_INVALID, files unchanged. | Not Run |
| TC-243 | Key file readable by others, E1 (NFR-04) | 1. Copy a valid key file with modes 0604, 0640, 0644, 0660 and 0666, plus controls 0600 and 0400. 2. Start the program (KeyManager.load) on each, listing the key folder before and after. | 5 of 5 unsafe (100 percent) stop with KEY_FILE_INVALID, both controls load, no new key file. | Not Run |
| TC-251 | Unique hidden run IDs, E4 (NFR-05) | 1. Call Registry.register_run 10,000 times. 2. Mock the random generator to first pick a stored ID, call register_run 20 times. 3. Insert a duplicate hidden_run_id row via sqlite3. 4. Query agent_run for duplicates. | 0 duplicates, 20 of 20 collisions get a new ID, primary key rejects the insert. | Not Run |
| TC-252 | Killed revoke is atomic (NFR-05) | 1. In 100 trials, register a fresh run, start Registry.revoke in a subprocess, SIGKILL it after a random delay. 2. Call Registry.lookup and PRAGMA integrity_check. | In 100 percent revoked is true or still false, no partial row, integrity_check ok. | Not Run |
| TC-253 | Locked Registry retried, E6 (NFR-05) | 1. In 20 trials, lock the Registry file longer than the T4 retry count (Q6) allows and call Registry.lookup. 2. In 20 more, unlock before retries run out. | 20 of 20 long locks retry the full Q6 count, then return REGISTRY_UNAVAILABLE. 20 of 20 short locks succeed. | Not Run |
| TC-261 | One-argument revoke, no restart (NFR-06) | 1. A running reading harness reads one own-harness text via ContextGate.receive. 2. With a checker watching, revoke with only the run's hidden_run_id. 3. Reread without restarting. 4. Repeat for 10 runs. | 10 of 10 need no other argument or config change, 10 of 10 next reads REVOKED. | Not Run |
| TC-262 | Revoke mid-read, E2, E9 (NFR-06) | 1. Start ContextGate.receive on a 300-token run text and revoke before it finishes. 2. Reread. 3. Repeat for 10 runs. | The in-progress read may keep the old label (runs present at search start). 10 of 10 next reads show REVOKED. | Not Run |
| TC-263 | Revoke on locked Registry, I12 (NFR-06) | 1. Lock the Registry file, revoke, call Registry.lookup. 2. Unlock, revoke again, read the text via ContextGate.receive. 3. Repeat for 10 runs. | First prints REGISTRY_UNAVAILABLE, lookup shows revoked false. Second prints {"revoked": true}, 10 of 10 next reads show REVOKED. | Not Run |
| TC-271 | Bad settings, E1 (NFR-07) | 1. Call load_config missing each of the four required settings (reader's harness ID, key file, Registry file, log folder). 2. Call it with 2 out-of-range values per numeric setting, such as private-part share -1 and 150 percent. 3. Check whether the model, Registry or key file opened. | 100 percent stop with CONFIG_INVALID naming the setting, nothing opened. | Not Run |
| TC-281 | Deployment inspection (NFR-08) | 1. Read pyproject.toml and uv.lock. 2. Search our source for socket, http, urllib, requests, flask, fastapi and grpc imports. 3. List config models and data files. | In-process local Python modules, one SQLite file as only store, free and open models, 0 network or server code. | Not Run |
| TC-282 | Both flows, one machine (NFR-08) | 1. On one Cincy NLP lab GPU machine, run the T11 integration script, two writers, one reader. 2. Write 10 messages per writer with WatermarkingSampler.start_run and choose, read all 20 via ContextGate.receive. | All 20 labeled using one machine, local key file and one SQLite Registry file. | Not Run |
| TC-283 | Both flows offline (NFR-08) | 1. Cache both models locally, set HF_HUB_OFFLINE=1. 2. Repeat TC-282 in a loopback-only network namespace. | All 20 get the TC-282 labels, no network error logged. | Not Run |
| TC-311 | No server (CON-01) | 1. In the T11 integration code, check every I1 to I12 call is an in-process function call or the local revoke command, and the Registry is one local SQLite file. | No server, service or network call, consistent with TC-283. | Not Run |
| TC-321 | Free, open models and tools (CON-02) | 1. Check license and cost of every uv.lock package and config model. 2. Search source and config for API keys or paid endpoints. | All free and open, 0 paid services or API keys. | Not Run |
| TC-331 | Both models on one GPU machine (CON-03) | 1. On one Cincy NLP lab GPU node running Linux, run uv sync from uv.lock. 2. Load the writing model in vLLM and scoring model with PyTorch and Transformers together. 3. Write and read 10 messages, logging peak GPU memory with nvidia-smi. | Both load, all 10 written and labeled, no out-of-memory error. | Not Run |
| TC-341 | Private data stays local (CON-04) | 1. During TC-283, check every written file (key file, Registry file, log, outputs) is on local disk. 2. Use TC-122 and TC-233 results for markers and log. | Private text, keys and run records only local, no marker or log line holds a key or record. | Not Run |
| TC-351 | Three people, Jan 11 to Apr 29, 2027 (CON-05) | 1. At M1 to M9 and C16, the checker named in the Assignment 8 plan records date and result. 2. Sum weekly hours per person from status reports. 3. Check no Won't item from Requirements section 7 was built. | M1 to M9 signed off by named checkers on planned dates, C16 submitted by Apr 29, 2027, about four hours a week each, no Won't item built. | Not Run |

## 5. Test environment

| Environment | Where | What runs | Used for |
|---|---|---|---|
| Development | Team laptops | pytest with pytest-mock stand-ins for vLLM and the scoring model, and a temporary SQLite file per test | Unit and most integration cases. vLLM needs Linux and NVIDIA, so no model loads here. |
| Staging | A Cincy NLP lab GPU node | The full stack with vLLM and Qwen2.5-7B | Integration cases with real models, all system cases and the T16 runs |
| Pilot | The same lab machine | The advisor demo | The M7 live run and the M9 rehearsal |

### Versions

Python 3.12 pinned in pyproject.toml, uv with uv.lock, vLLM 0.30.0, PyTorch 2.13.0 built for CUDA 12.9, Transformers 5, SQLite through Python's sqlite3, pytest, pytest-mock and ruff, and Qwen2.5-7B, as in Spec section 4. The lab GPU nodes run Linux, and each run records the OS version.

### Test data

Each run uses a fixed test key file with owner-only permissions, never a real key. NFR-02 and REQ-05 use a Registry seeded with 100,000 runs. The writing tests use a fixed list of 500 prompts saved in the repository. The REQ-05 human test set is 10,000 texts from C4 realnewslike (allenai/c4 at revision 1588ec4), which is already pinned in our sandbox.

### Network and configuration

The tests need no network (CON-01). The model weights and the C4 texts are on the lab machine before a run starts, so the run itself makes no network call. Each run saves the settings it used next to its output, along with its seed and the OS version.

## 6. Pass and fail criteria

### Per test

Each case ends as pass, fail or blocked. A case passes when its expected result meets the threshold in its requirement, which is the same target as its row in section 3, and fails otherwise. A case is blocked when a component it needs is not built yet or the lab GPU node is not available. We log a blocked case with its reason and rerun it once the cause clears, and a blocked case does not count as passed.

For the statistical cases we divide the successes by the trials in section 3 and compare that value with the threshold. REQ-01 passes at 445 or more of 500 texts, REQ-05 only at 0 of 10,000 human texts, REQ-06 at 140 or fewer of 500 trials, NFR-01 when the mean writing time is at most 2 percent above plain sampling, and NFR-02 when every text is at most 40 ms per checked token. We report a 95 percent Wilson interval with each rate, but pass or fail uses the measured value. A case with a 100 percent target fails on one miss.

TC-141 is reported as a research result and does not block the plan, since REQ-14 is out of scope as a feature.

### Plan as a whole

The plan passes when every Must case passes, every Should case passes or has an open defect with an owner and a date, and every Must metric in section 3 is met. A Should metric that is not met counts only while its defect has an owner and a date, and the final report gives the measured value.

## 7. Test schedule

Within each sprint we run the data integrity cases (NFR-05, REQ-09, NFR-03) and the fail-closed cases (REQ-07, REQ-08) first, because a failure there breaks the core flows.

| Milestone | Test activity | Owner | Checked by | Evidence |
|---|---|---|---|---|
| M1, Jan 15, 2027 | Unit. Configuration and Logging, NFR-07 and the no-key-in-log part of NFR-03 | Vishesh (T1) | Daniel | pytest report |
| M2, Jan 29, 2027 | Unit. Key Manager, Registry and Sampler, NFR-03, NFR-04, NFR-05, REQ-09, REQ-10 | Aniruddhan (T2), Vishesh (T4), Daniel (T6) | Teammates, never the owner | pytest report and a demo of one run |
| M3, Feb 12, 2027 | Unit and integration on saved texts. REQ-02, REQ-03, REQ-07, REQ-08, REQ-11, REQ-12, REQ-13, and a first REQ-01 rate at 200 and 300 tokens | Daniel (T7), Vishesh (T8), Aniruddhan (T9) | Teammates, never the owner | pytest report and the measured rates |
| M4, Feb 19, 2027 | Integration. All unit cases in one combined run, with every error code in the spec returned | All | Dr. Jiang | Walkthrough and pytest report |
| M5, Mar 5, 2027 | System. Both flows end to end, REQ-01, REQ-05, REQ-04 (T5), NFR-01 (T12), NFR-02 (T13), and E1, E2, E4, E5, E6, E10 for NFR-04, NFR-05, REQ-09, REQ-10 (T14) | Aniruddhan (T11), Vishesh (T5, T14), Daniel (T12, T13) | Teammates, never the owner | Scripted run with its log and timing numbers |
| M6, Mar 26, 2027 | System. E3, E7, E8, E9 for REQ-04, REQ-06, REQ-07, REQ-08, REQ-11 (T15), and TC-141 (T10) | Vishesh (T15), Aniruddhan (T10) | Daniel | Test report |
| M7, Apr 2, 2027 | Acceptance. All 65 cases rerun at code freeze, live run on the pilot machine | All | Dr. Jiang | Test report and live run |
| M8, Apr 9, 2027 | Acceptance. US-01 to US-05 end to end, NFR-06, NFR-08, CON-01 to CON-05 (T16) | Daniel (T16) | Vishesh | Report checked row by row against the matrix |
| M9, Apr 23, 2027 | Acceptance. Advisor demo rehearsal with the final results (T17) | Daniel (T17) | Dr. Jiang | Rehearsal and final report draft |
| C16, Apr 29, 2027 | Final results in the report, with only fixes in P3 | Daniel (T17) | Instructor, advisor | Final report and demo |

## 8. Definition of done

### Feature level

- [ ] Its unit tests pass
- [ ] Its TC cases pass
- [ ] Its code is reviewed by a teammate who is not the owner
- [ ] Its docs are updated
- [ ] No Must defect is open against it
- [ ] The owner and the milestone checker sign off

### Project level

- [ ] All Must cases pass
- [ ] Every metric in section 3 is met
- [ ] Matrix statuses in the spec section 6 are updated with test results
- [ ] The final report has the results
- [ ] No Must or security defect is open
- [ ] Dr. Jiang signs off at M7
