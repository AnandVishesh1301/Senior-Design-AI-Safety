# Test and Validation Plan

Project: Agent-to-Agent Authentication via Private Provenance Watermarking  
Team: Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh  
Advisor: Dr. Tianyu Jiang  
Version: 1.1, Dec 2, 2026, tracing to Requirements Document 1.2 and Technical Specification 1.2

This plan says how we will show that the system in our Week 9 documents works. The test case IDs come from the traceability matrix in Technical Specification section 6, and every case is Not Run because we start building in CS 5002 (Assignment 8 plan).

Version 1.0 (Nov 11, 2026) traced to Requirements Document 1.0 and Technical Specification 1.0. Version 1.1 (Dec 2, 2026, Aniruddhan Ramesh) checks every case against Requirements Document 1.2 and Technical Specification 1.2. Their change logs list what changed since 1.0, and none of those changes touches a requirement or test case ID, so all 65 test cases are the same as in 1.0. In this version the section 1 table uses D2's component names, with Configuration and Logging as two rows, and it says how it relates to the Spec matrix. E1 to E10 in the test cases are D2's edge cases, not the UC-01 exception flows in User_Stories.md, and the labels are written as in code, for example CURRENT_HARNESS for Current Harness.

## 1. Scope

This cycle tests all 27 rows of the Spec section 6 matrix, which are REQ-01 to REQ-14, NFR-01 to NFR-08 and CON-01 to CON-05, against the design in Spec section 3. Each component's owner runs its cases. Each requirement sits in one row below, under the component whose owner runs its cases, and the Spec section 6 matrix lists every component a requirement touches. For example REQ-01 is run by the Verifier's owner, and the matrix also lists the Watermarking Sampler and the Trust Policy Engine for it.

| Component | Requirement IDs whose cases it runs | Owner |
|---|---|---|
| Watermarking Sampler | REQ-09, REQ-10, NFR-01 | Daniel (T6, T12) |
| Key Manager | NFR-03, NFR-04 | Aniruddhan (T2) |
| Provenance Registry and the revoke command | REQ-04, NFR-05, NFR-06 | Vishesh (T4, T5) |
| Verifier | REQ-01, REQ-05, REQ-06, REQ-11, REQ-13, NFR-02 | Daniel (T7, T13) |
| Trust Policy Engine | REQ-02, REQ-03 | Vishesh (T8) |
| Context Gate | REQ-07, REQ-08, REQ-12, REQ-14 (research only) | Aniruddhan (T9, T10) |
| Configuration | NFR-07 | Vishesh (T1) |
| Logging | None of its own. TC-233 checks that no key reaches the log (NFR-03). | Vishesh (T1) |
| Whole system, all eight components on one machine | NFR-08, CON-01 to CON-05 | Aniruddhan (T11), Daniel (T16) |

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

We verify the build against the Technical Specification ourselves, using the method in each requirement's Verification column. Most cases are pytest tests with a pass or fail result. REQ-01, REQ-05, REQ-06 and REQ-14 also need Analysis of measured rates, and the constraints, REQ-13 and NFR-08 are checked by Inspection or a watched Demonstration.

### Validation

Validation asks whether the system does what our stakeholders need, and Dr. Jiang judges that at the M4 walkthrough, at M7 by reading the test report and watching a live run, and at the M9 rehearsal. In T16 Daniel runs US-01 to US-05 end to end on the staging node against their acceptance criteria in User_Stories.md, and Vishesh checks the results row by row at M8.

### Test pyramid

| Layer | Count | Coverage focus |
|---|---|---|
| Unit | 22 | One component with mocked models and a temporary SQLite file. |
| Integration | 15 | Components called together through ContextGate.receive and WatermarkingSampler.start_run. |
| System | 17 | Full stack with Qwen2.5-7B on the lab GPU node. Accuracy and timing, REQ-01, REQ-05, REQ-06, NFR-01, NFR-02. |
| Acceptance | 11 | Watched runs and inspection on the lab machine, and the US-01 to US-05 runs in T16. |
| Total | 65 | 8 Must x 3, 11 Should x 3, 3 Could x 1, 5 CON x 1. |

REQ-01, REQ-05, REQ-06, NFR-01 and NFR-02 are statistical tests. They all use Qwen2.5-7B on a Cincy NLP lab GPU node with a fixed seed saved next to each run, and section 3 gives each one's variables, metric, tolerance and number of trials.

## 3. Success criteria

| Metric | Target | How measured | Requirement |
|---|---|---|---|
| Exact-run recovery | At least 89 percent | 500 Qwen2.5-7B texts of 300 tokens | REQ-01 |
| Human text labeled other than Unknown | 0 texts | 10,000 C4 realnewslike texts | REQ-05 |
| Added text trusted | At most 28 percent | 500 trials with 5 tokens added | REQ-06 |
| Writing overhead | At most 2 percent | 200 prompts, watermarked against plain sampling | NFR-01 |
| Reading time | At most 40 ms per checked token | 200 texts with 100,000 runs stored | NFR-02 |
| Fail-closed labeling | 100 percent of injected failures | Every part of the output has a marker | REQ-07 |
| Registry integrity | 100 percent of trials | No duplicate IDs, no half-done revokes | NFR-05 |
| Key isolation | 100 percent of checks | Only the Sampler and Verifier get keys, no key in files or markers | NFR-03 |
| Unsafe key file refused | 100 percent of trials | Missing, broken or shared key files stop the program | NFR-04 |
| No private data in markers | 100 percent of outputs | Markers show only the label | REQ-12 |
| One-command revoke | 100 percent of trials | Next read shows REVOKED with no restart | NFR-06 |
| Bad settings named | 100 percent of bad settings | Program stops and names the setting | NFR-07 |

## 4. Test cases

| ID | Description | Steps | Expected Result | Status |
|---|---|---|---|---|
| TC-011 | Run found (REQ-01) | 1. Write 500 300-token texts in H1 with WatermarkingSampler.start_run. 2. Run Verifier.verify. | Writer found in at least 89 percent (445 of 500). | Not Run |
| TC-012 | Teammate labeled (REQ-01) | 1. Write 50 texts in H1. 2. Run ContextGate.receive with reader H1. | 100 percent of accepted parts CURRENT_HARNESS. | Not Run |
| TC-013 | Short or empty text, E3 (REQ-01) | 1. Pass 50 20-token H1 texts and one empty string to ContextGate.receive. | All return, none CURRENT_HARNESS. | Not Run |
| TC-021 | Other harness (REQ-02) | 1. Write 50 texts in harness-A. 2. Run ContextGate.receive with reader harness-B. | 100 percent of accepted parts HISTORICAL_AGENT. | Not Run |
| TC-022 | Label rule 4 (REQ-02) | 1. Call TrustPolicyEngine.label on 20 harness-A results with reader harness-B. | 100 percent Historical Agent. | Not Run |
| TC-023 | Locked Registry, E6 (REQ-02) | 1. Lock the Registry file. 2. Run ContextGate.receive on 10 TC-021 texts. | REGISTRY_UNAVAILABLE, nothing above SAME_ORGANIZATION. | Not Run |
| TC-031 | Organization signal (REQ-03) | 1. Write 50 texts without the private key. 2. Run ContextGate.receive with the organization key. | Parts SAME_ORGANIZATION, false signal at most one in a million. | Not Run |
| TC-032 | No organization key (REQ-03) | 1. Run ContextGate.receive on TC-031 texts with only the general key. | KEY_MISSING, 100 percent UNKNOWN. | Not Run |
| TC-033 | Plain text (REQ-03) | 1. Pass 200 plain-sampled texts to ContextGate.receive with the organization key. | 0 of 200 SAME_ORGANIZATION. | Not Run |
| TC-041 | Revoke run (REQ-04) | 1. Write 20 texts in one run and revoke its hidden_run_id. 2. Reread with ContextGate.receive. | 100 percent of matched parts REVOKED. | Not Run |
| TC-042 | Revoked before same harness, E9 (REQ-04) | 1. Call TrustPolicyEngine.label on 20 revoked same-harness results. | 100 percent Revoked. | Not Run |
| TC-043 | Revoke edge inputs, I12 (REQ-04) | 1. Revoke an unused ID, then a non-integer ID. | NOT_FOUND, then INVALID_ARGUMENT. | Not Run |
| TC-051 | Human text (REQ-05) | 1. Fill the Registry with 100,000 runs. 2. Pass 10,000 human texts to ContextGate.receive. | 0 of 10,000 labeled other than UNKNOWN. | Not Run |
| TC-052 | Match limits (REQ-05) | 1. Read both bounds on the TC-011 Verifier.verify accepted spans. | 100 percent within one in a billion and one in a million. | Not Run |
| TC-053 | Limit boundary (REQ-05) | 1. Mock each bound at its limit, then just above. 2. Run Verifier.verify. | Accepted at the limit, UNKNOWN above. | Not Run |
| TC-061 | Edge trim (REQ-06) | 1. Join 150 H1 tokens with 150 human tokens, 50 times. 2. Run Verifier.verify. | Spans end 12 tokens before the edge. | Not Run |
| TC-062 | Appended tokens, E8 (REQ-06) | 1. Append 5 human tokens to 500 H1 texts. 2. Run ContextGate.receive. | Added tokens CURRENT_HARNESS in at most 28 percent (140 of 500). | Not Run |
| TC-063 | Two runs in one text (REQ-06) | 1. Join H1 and H2 texts, 50 times. 2. Run ContextGate.receive with reader H1. | 0 H2 tokens CURRENT_HARNESS. | Not Run |
| TC-071 | Verifier timeout, E7 (REQ-07) | 1. Mock Verifier.verify past the time limit. 2. Run ContextGate.receive on 50 texts. | 100 percent whole-text UNKNOWN, VERIFY_TIMEOUT. | Not Run |
| TC-072 | Verifier error, E7 (REQ-07) | 1. Mock Verifier.verify to raise. 2. Run ContextGate.receive on 50 texts. | 100 percent whole-text UNKNOWN, GATE_FAIL_CLOSED. | Not Run |
| TC-073 | Degraded reads (REQ-07) | 1. Run ContextGate.receive with the scorer stopped or the Registry missing. | 100 percent of text inside markers. | Not Run |
| TC-081 | Fake marker, E8 (REQ-08) | 1. Insert a fake CURRENT_HARNESS marker in 50 texts. 2. Run ContextGate.receive. | 100 percent of fakes removed. | Not Run |
| TC-082 | Fake markers in human text (REQ-08) | 1. Insert fake markers in 50 human texts. 2. Run ContextGate.receive. | 100 percent removed, only UNKNOWN markers. | Not Run |
| TC-083 | Marker look-alikes, E8 (REQ-08) | 1. Insert 10 look-alike markers in 10 texts. 2. Run ContextGate.receive. | 100 percent removed. | Not Run |
| TC-091 | Unused nonces (REQ-09) | 1. Write 256 messages per run with WatermarkingSampler.choose, 10 runs. | Each run uses all 256 nonces once. | Not Run |
| TC-092 | Nonces used up, E4 (REQ-09) | 1. Call WatermarkingSampler.choose for a 257th message. | NONCES_USED_UP raised. | Not Run |
| TC-093 | Nonce review (REQ-09) | 1. Review nonce choice in WatermarkingSampler.choose. 2. Compare TC-091 codewords. | Random unused nonce, 0 repeated codewords. | Not Run |
| TC-101 | Locked Registry at start, E6 (REQ-10) | 1. Lock the Registry. 2. Call WatermarkingSampler.start_run 10 times. | 10 of 10 finish, REGISTRY_UNAVAILABLE logged. | Not Run |
| TC-102 | Missing private key, E1 (REQ-10) | 1. Remove the private key. 2. Call WatermarkingSampler.start_run 10 times. | 10 of 10 finish, KEY_MISSING logged. | Not Run |
| TC-103 | Normal start (REQ-10) | 1. Call WatermarkingSampler.start_run 10 times with full keys. | 10 of 10 carry the private part. | Not Run |
| TC-111 | Scorer down (REQ-11) | 1. Stop the scorer. 2. Run ContextGate.receive on 50 texts. | 100 percent SCORER_UNAVAILABLE, all labeled. | Not Run |
| TC-112 | Scorer fails mid-read, E7 (REQ-11) | 1. Mock the scorer to fail. 2. Run ContextGate.receive on 20 texts. | 20 of 20 finish with SCORER_UNAVAILABLE. | Not Run |
| TC-113 | Scorer recovers (REQ-11) | 1. Restart the scorer. 2. Rerun Verifier.verify on the TC-111 texts. | 0 of 50 SCORER_UNAVAILABLE. | Not Run |
| TC-121 | Label-only markers (REQ-12) | 1. Run ContextGate.receive on 50 texts and parse markers. | 100 percent carry only the label. | Not Run |
| TC-122 | No leaks (REQ-12) | 1. Search 90 ContextGate.receive outputs for run IDs, record IDs and keys. | 0 matches. | Not Run |
| TC-123 | No leak on failure (REQ-12) | 1. Mock Verifier.verify to fail with run details. 2. Search 40 outputs. | 0 matches, GATE_FAIL_CLOSED. | Not Run |
| TC-131 | General signal ignored (REQ-13) | 1. Flip general_signal on 20 results. 2. Run TrustPolicyEngine.label. | 100 percent of labels unchanged. | Not Run |
| TC-141 | Risk probe (REQ-14) | 1. Train a probe on activations from 400 UNKNOWN texts. 2. Test on 80. | Above chance, p below 0.05. | Not Run |
| TC-211 | Writing slowdown (NFR-01) | 1. Time 200 messages with WatermarkingSampler.choose and plain sampling. | Sampler at most 2 percent slower. | Not Run |
| TC-212 | Batched slowdown (NFR-01) | 1. Time 16 parallel agents with the Sampler and plain sampling. | Sampler at most 2 percent slower. | Not Run |
| TC-213 | One-message runs (NFR-01) | 1. Time 100 one-message WatermarkingSampler.start_run runs and plain sampling. | Sampler at most 2 percent slower. | Not Run |
| TC-221 | Read time (NFR-02) | 1. Fill the Registry with 100,000 runs. 2. Time Verifier.verify on 200 texts. | At most 40 ms per checked token. | Not Run |
| TC-222 | Read time scaling (NFR-02) | 1. Time Verifier.verify at 1,000, 10,000 and 100,000 runs. | At most 40 ms per token at 100,000 runs. | Not Run |
| TC-223 | No match, E3 (NFR-02) | 1. Time Verifier.verify on 200 human texts at 100,000 runs. | At most 40 ms per checked token. | Not Run |
| TC-231 | Key access (NFR-03) | 1. Call KeyManager.keys_for with every component name. | Only sampler and verifier get keys, others KEY_REQUEST_REFUSED. | Not Run |
| TC-232 | No key in Registry (NFR-03) | 1. Start 20 runs. 2. Search the Registry file for keys. | 0 matches. | Not Run |
| TC-233 | No key in log, E10 (NFR-03) | 1. Trigger each key error. 2. Search the log and outputs for keys. | 0 matches. | Not Run |
| TC-241 | Missing key file, E1 (NFR-04) | 1. Run KeyManager.load on 5 missing paths. | 100 percent KEY_FILE_INVALID. | Not Run |
| TC-242 | Broken key file, E1 (NFR-04) | 1. Run KeyManager.load on 6 broken key files. | 100 percent KEY_FILE_INVALID. | Not Run |
| TC-243 | Unsafe key file, E1 (NFR-04) | 1. Run KeyManager.load on 5 group or world readable key files. | 100 percent KEY_FILE_INVALID. | Not Run |
| TC-251 | Unique run IDs, E4 (NFR-05) | 1. Call Registry.register_run 10,000 times. | 0 duplicate IDs. | Not Run |
| TC-252 | Atomic revoke (NFR-05) | 1. Kill Registry.revoke midway, 100 times. 2. Call Registry.lookup. | 100 percent fully revoked or unchanged. | Not Run |
| TC-253 | Lock retry, E6 (NFR-05) | 1. Lock the Registry past the retry limit. 2. Call Registry.lookup 20 times. | REGISTRY_UNAVAILABLE after retries. | Not Run |
| TC-261 | Revoke without restart (NFR-06) | 1. Revoke a run by hidden_run_id. 2. Reread without restarting, 10 runs. | 100 percent REVOKED. | Not Run |
| TC-262 | Revoke mid-read, E2, E9 (NFR-06) | 1. Revoke during ContextGate.receive. 2. Reread, 10 runs. | 100 percent of next reads REVOKED. | Not Run |
| TC-263 | Revoke while locked, I12 (NFR-06) | 1. Lock the Registry and revoke. | REGISTRY_UNAVAILABLE, run not revoked. | Not Run |
| TC-271 | Bad settings, E1 (NFR-07) | 1. Call load_config with missing or out-of-range settings. | 100 percent CONFIG_INVALID. | Not Run |
| TC-281 | Local deployment (NFR-08) | 1. Search pyproject.toml, uv.lock and source for network code. | 0 network or server code. | Not Run |
| TC-282 | One machine (NFR-08) | 1. Run the T11 integration script with two writers and one reader. | All 20 messages labeled on one machine. | Not Run |
| TC-283 | Offline (NFR-08) | 1. Set HF_HUB_OFFLINE=1. 2. Repeat TC-282 with no network. | Same labels, no network error. | Not Run |
| TC-311 | No server (CON-01) | 1. Check every I1 to I12 call is in-process. | 0 server or network calls. | Not Run |
| TC-321 | Free tools (CON-02) | 1. Check every uv.lock package and model license. | 100 percent free and open. | Not Run |
| TC-331 | One GPU machine (CON-03) | 1. Load both models on one GPU node. 2. Write and read 10 messages. | No out-of-memory error. | Not Run |
| TC-341 | Data stays local (CON-04) | 1. During TC-283, check every written file is local. | Keys and records stay local. | Not Run |
| TC-351 | Schedule (CON-05) | 1. Check M1 to M9 sign-offs against the Assignment 8 plan. | C16 submitted by Apr 29, 2027. | Not Run |

## 5. Test environment

| Environment | Where | What runs | Used for |
|---|---|---|---|
| Development | Team laptops | pytest with pytest-mock stand-ins for vLLM and the scoring model, and a temporary SQLite file per test | Unit and most integration cases. vLLM needs Linux and NVIDIA, so no model loads here. |
| Staging | A Cincy NLP lab GPU node | The full stack with vLLM and Qwen2.5-7B | Integration cases with real models, all system cases and the T16 runs |
| Pilot | The same lab machine | The advisor demo | The M7 live run and the M9 rehearsal |

### Versions

Python 3.12 pinned in pyproject.toml, uv with uv.lock, vLLM 0.30.0, PyTorch 2.13.0 built for CUDA 12.9, Transformers 5, SQLite through Python's sqlite3, pytest, pytest-mock and ruff, and Qwen2.5-7B, as in Spec section 4. The lab GPU nodes run Linux, and each run records the OS version.

### Test data

Each run uses a fixed test key file with owner-only permissions, never a real key. NFR-02 and REQ-05 use a Registry seeded with 100,000 runs. The writing tests use a fixed list of 500 prompts saved in the repository. The REQ-05 human test set is 10,000 texts from C4 realnewslike (allenai/c4 at revision 1588ec4), which our sandbox experiments already pin.

### Network and configuration

The tests need no network (CON-01). We download the model weights and the C4 texts to the lab machine before a run starts, so the run itself makes no network call. Each run saves the settings it used next to its output, along with its seed and the OS version.

## 6. Pass and fail criteria

### Per test

A case passes when its expected result meets the threshold in its requirement, which is the same target as its row in section 3, and fails otherwise. If a component it needs is not built yet or the lab GPU node is not available, the case is Blocked. We log the reason and rerun it once the cause clears, and until then it does not count as passed.

For the statistical cases, REQ-01 passes at 445 or more of 500 texts, REQ-05 only at 0 of 10,000 human texts, REQ-06 at 140 or fewer of 500 trials, NFR-01 at 2 percent or less extra writing time and NFR-02 at 40 ms or less per checked token. A case with a 100 percent target fails on a single miss.

Since REQ-14 is out of scope as a feature, TC-141 is reported as a research result and cannot fail the plan.

### Plan as a whole

The plan passes when every Must case passes, every Should case passes or has an open defect with an owner and a date, and every Must metric in section 3 is met. A Should metric that is not met counts only while its defect has an owner and a date, and the final report gives the measured value.

## 7. Test schedule

Within each sprint we run the data integrity cases (NFR-05, REQ-09, NFR-03) and the fail-closed cases (REQ-07, REQ-08) first, because a bug there breaks both flows.

| Milestone | Test activity | Owner | Checked by | Evidence |
|---|---|---|---|---|
| M1, Jan 15, 2027 | Unit tests for Configuration and Logging | Vishesh | Daniel | pytest report |
| M2, Jan 29, 2027 | Unit tests for the Key Manager, Registry and Sampler | Aniruddhan, Vishesh, Daniel | A teammate who is not the owner | pytest report and one demo run |
| M3, Feb 12, 2027 | Unit and integration tests for the Verifier, Trust Policy Engine and Context Gate | Daniel, Vishesh, Aniruddhan | A teammate who is not the owner | pytest report and first REQ-01 rate |
| M4, Feb 19, 2027 | All unit tests in one combined run | All | Dr. Jiang | Walkthrough |
| M5, Mar 5, 2027 | System tests of both flows, timing (NFR-01, NFR-02) and setup edge cases | Aniruddhan, Vishesh, Daniel | A teammate who is not the owner | Scripted run with log and timings |
| M6, Mar 26, 2027 | Attack and failure edge cases (E3, E7, E8, E9) and the probe result | Vishesh, Aniruddhan | Daniel | Test report |
| M7, Apr 2, 2027 | All 65 cases rerun at code freeze, live run | All | Dr. Jiang | Test report and live run |
| M8, Apr 9, 2027 | Acceptance, US-01 to US-05 end to end and the constraints | Daniel | Vishesh | Report checked row by row |
| M9, Apr 23, 2027 | Demo rehearsal with final results | Daniel | Dr. Jiang | Rehearsal |
| C16, Apr 29, 2027 | Final results in the report | Daniel | Instructor, advisor | Final report and demo |

## 8. Definition of done

### Feature level

- [ ] Its unit tests pass
- [ ] Its test cases pass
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
