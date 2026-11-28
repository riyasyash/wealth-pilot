# Wealth Pilot — Capstone Evidence Tracker

**Assessment snapshot:** 2026-11-28  
**Branch:** `main`  
**Assessment basis:** `Capstone-Evaluation-Criteria.txt`, PS3 WealthPilot in `Problem-statements.txt`  
**Purpose:** Working evidence index and gap tracker. This is not an evaluator score or a claim that documentation alone satisfies a criterion.

## Scoring rules

- Each criterion is met or not met; there are no partial marks.
- `R` = evaluator-run behaviour, `O` = committed output, `S` = static code inspection. README claims alone (`C`) do not count.
- Behavioural criteria marked ► need a run or committed output.
- Level 3 requires every core criterion. Level 4 requires every core criterion plus at least two advanced criteria.
- Total is out of 32. Proficient requires at least 22 and every milestone at least 2. Distinction requires at least 28 and every milestone at least 3.

## Current milestone assessment

| Milestone | Core evidence snapshot | Provisional level | Confidence / open issue |
|---|---|---:|---|
| M1 — Provider-agnostic client + intake | Adapter/config, Pydantic extraction and validation, downstream typed-object use; two committed 5-record provider runs in `reports/m1/` | 3 | Core coverage appears strong. Provider runs are not a latency/token/cost comparison: do not count M1.A2. Verify cross-field validators and advanced items before awarding Level 4. |
| M2 — Tool-enabled agent | Typed financial tools, bounded tool loop, structured results/errors and safe argument validation. `request_human_review` is allowlisted and integrated with the Analyst. | 2–3 | **M2.C1 is the main uncertainty:** the live tool-use report `reports/underwriting-live-evaluation.json` records the five financial tools but not `request_human_review`. PR #4 tests cover agent tool selection and graph hand-off. A live-run command is now available as `python -m scripts.run_human_handoff_tool_evaluation`; run it with configured provider credentials, inspect the generated `reports/underwriting-human-handoff-tool-run.json`, and commit that output. The script uses a synthetic incomplete-evidence fixture and records tool metadata/results without prompts or completions. Graph interrupt/resume remains separately covered by graph tests; this script does not claim to exercise reviewer resume. |
| M3 — Persistent memory + semantic index | Working, episodic, semantic and procedural memory; SQLite persistence and owner/entity isolation tests; Qdrant semantic index | 3 | Behavioural tests cover recall after restart and isolation. Level 4 depends on confirming at least two advanced items from test/code evidence; privacy deletion path is not implemented. |
| M4 — Production RAG + evaluation | Ingestion, hybrid retrieval/reranking, grounded citations/abstention, 20-question policy QA set, baseline and same-set document-aware improvement | 3–4 | Strong committed before/after evidence in `docs/evaluation-results.md` and `reports/`. The deterministic score improved 12/20 to 14/20 while LLM judge scores declined; trade-off is disclosed. Verify advanced-item evidence before scoring 4. |
| M5 — LangGraph workflow + checkpointing | Typed StateGraph, deterministic conditional routing, bounded loops, SQLite checkpointing, interrupt/resume, approve/reject, audit and tool/memory integration | 3–4 | Restart, reviewer authorization and resume behaviour are covered by tests. Confirm the exact standard restart transcript/artifact is committed; CI test execution supports reproducibility but is not a substitute for checking the specified scenario. |
| M6 — Multi-agent team + MCP | Analyst/Risk Reviewer/Compliance Reviewer/Critic topology, scoped agent capabilities, bounded revision/critic loop, MCP tools and policy resource consumed by client | 3 | Team-level pause/resume and MCP tool/resource behaviour have integration tests. Confirm evaluator-facing committed output for a real MCP client tool call and resource read if tests are not rerun by the evaluator. |
| M7 — Observability + reliability | Live nested Langfuse trace, generation model/token/cost, IDs, KPI evidence, retries/backoff/breaker and fault-injection report | 2–3 | **M7.C5 is the likely core gap:** the fault report explicitly says LLM provider fallback is not implemented. Credit-bureau fallback exists, but the rubric asks for LLM and domain API hardening with a flagged fallback path. Decide whether the criterion is met only after inspecting both wrappers against the exact wording. |
| M8 — Evaluation, guardrails + deployment | 32-case end-to-end set with 6 matched pairs; component eval and LLM judge; code-enforced input/retrieved-content/schema/fair-lending controls; FastAPI and health; architecture doc | 2–3 | **M8.C5 remains unverified:** clean-clone README execution has not been recorded in this tracker. CI tests and Docker build are positive evidence, but the rubric explicitly asks for a fresh environment following README steps. |

## High-value evidence index

### M1
- `app/core/llm.py`, `app/core/config.py`
- `reports/m1/run_gemini_0_5.json`
- `reports/m1/run_reflection_0_5.json`

### M2
- `app/tools/registry.py`
- `app/agents/underwriting.py` (Analyst tool selection / hand-off integration)
- `tests/` — hand-off tool schema, selection, fail-closed validation and graph interrupt tests
- `reports/underwriting-live-evaluation.json` — five financial tool calls recorded; hand-off evidence is generated separately by `scripts/run_human_handoff_tool_evaluation.py`

### M3
- `app/services/underwriting_session.py`
- `tests/test_underwriting_session.py`
- Qdrant indexing implementation under `app/`

### M4
- `docs/evaluation-results.md`
- `reports/retrieval-baseline-rebuilt.json`
- `reports/policy-qa-baseline-rebuilt.json`
- `reports/policy-qa-document-aware-context.json`
- `reports/policy-qa-query-expansion.json`

### M5
- `app/graphs/underwriting.py`
- `docs/m5-architecture.md`
- `tests/` — checkpoint restart, interrupt/resume, reviewer authorization and side-effect ordering

### M6
- `app/graphs/committee.py`
- `app/mcp/wealthpilot_server.py`
- `app/mcp/client.py`
- `app/services/mcp_gateway.py`
- `docs/m6-architecture.md`
- `tests/test_mcp_wealthpilot_server.py`, `tests/test_mcp_gateway.py`

### M7
- `reports/m7/langfuse-verification.json`
- `reports/m7/langfuse-trace-evidence.json`
- `reports/m7/fault-injection-production.json`
- `app/core/llm.py`, domain API wrappers, `app/observability/thresholds.py`

### M8
- `evals/underwriting/cases/golden_cases.json`
- `reports/underwriting-evaluation.json`
- `reports/underwriting-live-evaluation.json`
- `evals/underwriting/guardrail_calibration.py`
- `evals/underwriting/cases/fair_lending_guardrail_cases.json`
- `reports/fair-lending-guardrail-calibration.json`
- `app/core/guardrails.py`, `app/services/financial_document_rag.py`, `app/api/main.py`
- `docs/m8-architecture.md`, `Dockerfile`, `.github/workflows/ci.yml`, `.env.example`

## Priority gaps to close

1. **M2.C1 — Commit a hand-off tool-selection run.** Produce a deterministic or live run artifact in which the Analyst selects `request_human_review`, records its structured result, and the graph pauses at the human-review interrupt. Include the selected tool name/arguments/result and the resulting interrupt/thread identifier; redact applicant data.
2. **M7.C5 — Resolve the LLM fallback requirement.** Either implement a configured secondary LiteLLM provider/model fallback with a `used_fallback` flag and tests, or document why the existing primary-only LLM wrapper cannot satisfy the rubric. Do not label retries/circuit breaking as fallback.
3. **M8.C5 — Perform a clean-clone verification.** In a fresh directory/environment, follow the README from clone through dependency install, configuration, tests, indexing/evaluation and API startup/health. Commit a concise transcript/report with commands, Python version, outcome and any external-service caveats.
4. Re-check all advanced criteria against code and committed outputs before claiming any Level 4. Do not add optional features until these three core risks are resolved.

## Provisional score interpretation

The current evidence supports a **working estimate around 21–24/32**, not a guaranteed grade. The strict conservative floor is 21 if M2.C1, M7.C5 and M8.C5 are all marked not met and no advanced upgrades are awarded. A Proficient band requires 22+ with every milestone at least Level 2. Distinction is not currently defensible while M2, M7 and M8 have unresolved Level-3 core evidence.

Update this tracker only after new committed outputs, successful runs or code inspection. A status of "likely" is not the same as evaluator-confirmed.
