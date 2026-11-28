# Wealth Pilot — Capstone Evidence Tracker

**Assessment snapshot:** 2026-11-28  
**Branch:** `evidence/m2-human-handoff-live-run`  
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
| M2 — Tool-enabled agent | Typed financial tools, bounded tool loop, structured results/errors and safe argument validation. Live synthetic run `reports/m2/human-handoff-tool-run-20261128.json` records the Analyst selecting and executing `request_human_review`; evaluation status is passed. Latest CI also runs the full Python suite. | 3 likely | The previous hand-off gap is closed by committed live evidence. This run proves tool selection/execution, not the graph's pause/resume; M5/M6 restart behaviour remains a separate check. |
| M3 — Persistent memory + semantic index | Working, episodic, semantic and procedural memory; SQLite persistence and owner/entity isolation tests; Qdrant semantic index | 3 | Behavioural tests cover recall after restart and isolation. Level 4 depends on confirming at least two advanced items from test/code evidence; privacy deletion path is not implemented. |
| M4 — Production RAG + evaluation | Ingestion, hybrid retrieval/reranking, grounded citations/abstention, 20-question policy QA set, baseline and same-set document-aware improvement | 3–4 | Strong committed before/after evidence in `docs/evaluation-results.md` and `reports/`. The deterministic score improved 12/20 to 14/20 while LLM judge scores declined; trade-off is disclosed. Verify advanced-item evidence before scoring 4. |
| M5 — LangGraph workflow + checkpointing | Typed StateGraph, deterministic conditional routing, bounded loops, SQLite checkpointing, interrupt/resume, approve/reject, audit and tool/memory integration | 3–4 | Restart, reviewer authorization and resume behaviour are covered by tests. Confirm the exact standard restart transcript/artifact is committed; CI test execution supports reproducibility but is not a substitute for checking the specified scenario. |
| M6 — Multi-agent team + MCP | Analyst/Risk Reviewer/Compliance Reviewer/Critic topology, scoped agent capabilities, bounded revision/critic loop, MCP tools and policy resource consumed by client | 3 | Team-level pause/resume and MCP tool/resource behaviour have integration tests. Confirm evaluator-facing committed output for a real MCP client tool call and resource read if tests are not rerun by the evaluator. |
| M7 — Observability + reliability | Live nested Langfuse trace, generation model/token/cost, IDs, KPI evidence, retries/backoff/breaker and fault-injection report | 2–3 | **M7.C5 is the likely core gap:** the fault report explicitly says LLM provider fallback is not implemented. Credit-bureau fallback exists, but the rubric asks for LLM and domain API hardening with a flagged fallback path. Decide whether the criterion is met only after inspecting both wrappers against the exact wording. |
| M8 — Evaluation, guardrails + deployment | 32-case end-to-end set with 6 matched pairs; component eval and LLM judge; code-enforced input/retrieved-content/schema/fair-lending controls; FastAPI and health; architecture doc; user-confirmed clean-clone dependency install, full `pytest -q`, and Docker image build | 2–3 | Clean-clone tests and Docker build are now confirmed by the user. Full README path, including API health and any external-service-dependent indexing/evaluation steps, is not separately evidenced; do not overstate M8.C5. |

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

1. **M7.C5 — LLM fallback remains the clearest code-level gap.** The current fault report explicitly records that provider fallback is not implemented. Do not claim retries/circuit breaking are fallback. If time permits, add a configured secondary model and a `used_fallback` test; otherwise preserve an honest Level-2 target for M7 rather than destabilising the working client at submission time.
2. **M8.C5 — Clean-clone verification partially completed.** User confirmed a fresh clone, dependency installation, full `pytest -q`, and Docker image build all passed. The full README path (especially API health and any external-service-dependent indexing/evaluation steps) has not been separately confirmed; avoid claiming those steps passed.
3. **M5/M6 — Preserve the full-suite CI evidence and, if time permits, run the pause–kill–restart–resume test** for approve and reject. Do not spend remaining time on advanced items until these core risks are resolved.

## Provisional score interpretation

The latest branch has a passing GitHub Actions run (full Python test suite and Docker image build both succeeded), committed live M2 hand-off evidence, and user-confirmed clean-clone test-suite and Docker-build success. The earlier working estimate was 21–24/32 before that M2 evidence. A cautious current target is **Proficient**, subject to M7 and M8 each retaining at least Level 2 under evaluator inspection. Distinction is not defensible until every core item in all eight milestones is evidenced. Do not present this estimate as an evaluator score.

Update this tracker only after new committed outputs, successful runs or code inspection. A status of "likely" is not the same as evaluator-confirmed.
