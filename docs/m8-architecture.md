# M8 — End-to-End Evaluation, Guardrails and Deployment Architecture

## 1. Overview

Wealth Pilot is an evidence-grounded, multi-agent SME loan underwriting and credit research assistant.

M8 consolidates the capabilities developed across M1–M7 into an evaluable and deployable application. It focuses on:

1. End-to-end and component-level evaluation using deterministic scoring and LLM-as-judge.
2. Code-enforced guardrails for prompt injection, structured outputs and fair lending.
3. Deterministic routing and mandatory human review for uncertain or compliance-sensitive cases.
4. A FastAPI service with reproducible configuration and automated tests.

The system assists underwriting teams. It does not replace authorised credit officers or independently execute loan approvals, rejections or disbursements.

**Core design principle:** LLMs analyse and explain. Validated evidence, deterministic policy rules and authorised human reviewers control the lending workflow.

## 2. System architecture and data flow

### 2.1 High-level architecture

~~~mermaid
flowchart TD
    USER[SME Loan Application] --> API[FastAPI]
    API --> INPUT[Input Guardrails]
    INPUT --> INTAKE[Application Intake Agent]
    INTAKE --> VALIDATE[Pydantic Validation]
    VALIDATE --> RAG[Financial Document RAG]
    RAG --> ANALYST[Financial Analyst]

    ANALYST --> TOOLS[Allowlisted Financial Tools]
    TOOLS --> MCP[MCP Gateway]
    MCP --> BUREAU[Mock Credit Bureau]
    MCP --> BANK[Mock Bank Statements]

    ANALYST --> RISK[Risk Reviewer]
    RISK --> COMPLIANCE[Compliance Reviewer]
    COMPLIANCE --> CRITIC[Committee Critic]

    CRITIC --> DECISION{Committee Routing}
    DECISION -->|Revise| ANALYST
    DECISION -->|Escalate| ROUTER[Deterministic Policy Router]
    DECISION -->|Accept| ROUTER

    ROUTER -->|Decline proposal| SIGNOFF[Human Sign-off]
    ROUTER -->|Human review| REVIEW[Human Review]
    ROUTER -->|Eligible candidate| CANDIDATE[Auto-Approval Candidate]

    REVIEW --> AUDIT[Audit Events]
    SIGNOFF --> AUDIT
    CANDIDATE --> AUDIT

    API --> OBS[Tracing and Metrics]
    ANALYST --> MEMORY[Persistent Memory]
    REVIEW --> CHECKPOINT[SQLite Checkpointing]
~~~

### 2.2 Main components

| Component | Implementation | Responsibility |
|---|---|---|
| API layer | FastAPI | Accept underwriting requests and expose health status |
| Intake | Intake Agent, Pydantic | Extract and validate structured application data |
| Document intelligence | Financial Document RAG | Retrieve policy evidence, validate citations and abstain when necessary |
| Risk analysis | Financial Analyst | Assess financial evidence and calculate risk indicators |
| Financial tools | Tool Registry | Execute deterministic calculations and approved external lookups |
| External systems | MCP Gateway and MCP Server | Expose mock bureau and bank-statement services |
| Risk review | Risk Reviewer | Independently challenge financial assumptions |
| Compliance review | Compliance Reviewer | Examine policy and fair-lending concerns |
| Committee Critic | Typed committee models | Assess consistency, evidence integrity and revision requirements |
| Policy router | Deterministic routing functions | Enforce policy and human-review requirements |
| Memory | SQLite and Qdrant | Retain interaction context, applicant facts and policy documents |
| Observability | Langfuse and application metrics | Record execution, model usage and reliability information |
| Checkpointing | LangGraph SQLite checkpointer | Persist workflow state for human-review interruption and resumption |

The earlier workflow and committee designs are documented in docs/m5-architecture.md and docs/m6-architecture.md.

### 2.3 End-to-end execution

1. FastAPI validates the incoming request and rejects detected prompt injection.
2. The Intake Agent extracts structured application and financial information.
3. Pydantic validates the extracted domain objects.
4. Financial Document RAG retrieves relevant policy and regulatory context, validates citations and supports abstention.
5. The Financial Analyst evaluates the application using financial evidence and allowlisted tools.
6. The Risk Reviewer independently challenges the Analyst's assessment.
7. The Compliance Reviewer examines policy and fair-lending concerns.
8. The Committee Critic evaluates the combined assessment and validated evidence manifest.
9. Deterministic committee routing accepts, requests a bounded revision or escalates to human review.
10. The final deterministic underwriting router evaluates policy checks, evidence sufficiency, risk and approval authority.
11. The workflow creates an auto-approval candidate, enters human review or produces a decline proposal requiring applicable human sign-off.

The application does not disburse loans.

## 3. Guardrail architecture

Guardrails are implemented in application code rather than relying exclusively on LLM instructions.

### 3.1 Input prompt-injection protection

Implementation: app/core/guardrails.py and app/api/main.py.

The API scans applicant-controlled input for known prompt-injection signatures before invoking the underwriting graph. Detected input injection is rejected with an explicit HTTP 422 response and a guardrail reason.

Request validation also prevents clients from supplying trusted owner or reviewer identities.

### 3.2 Retrieved-content protection

Implementation: app/services/financial_document_rag.py.

Retrieved policy chunks are checked for prompt-injection patterns before they are passed to the document-answering model. If retrieved content contains detected injection instructions, the RAG operation fails closed rather than treating those instructions as authoritative policy.

### 3.3 Structured output validation

Structured model responses are validated using Pydantic domain models, including RiskAnalysis, RiskReview, ComplianceReview, CommitteeCritique, CommitteeRoutingDecision, UnderwritingRequest and HumanReviewDecision.

RAG answers are parsed into a validated draft. Citation identifiers are checked against retrieved chunks, duplicate citations are rejected, and non-abstained answers must have valid citations.

Invalid outputs do not directly control routing decisions.

### 3.4 Fair-lending protection

Implementation:

- app/core/guardrails.py
- app/graphs/committee.py
- app/graphs/committee_routing.py
- app/graphs/routing.py

The Compliance Reviewer examines the Analyst's summary, key risks, mitigants and limitations.

A deterministic lexical scanner checks for protected attributes and selected proxies, including gender, sex, religion, caste, race, ethnicity, marital status, disability, age, national origin, pregnancy, postal code/PIN code, applicant name, linguistic markers, educational institution, application language and dialect.

Explicit exclusion statements, such as stating that gender was not used, are handled separately to reduce false positives.

If deterministic findings are detected, the compliance review is changed to a concern and field-level findings are recorded.

Compliance enforcement overrides an otherwise accepting committee verdict and requires human review when the compliance review is not a pass or when fair-lending concerns, policy concerns or evidence gaps exist. The final router preserves the explicit COMPLIANCE_GUARDRAIL_TRIGGERED reason.

A hard-decline proposal still follows the existing human sign-off precedence.

**Known limitation:** This is a conservative lexical screen, not a complete semantic fairness detector. It can miss paraphrased or indirect proxy reasoning and can produce false positives. Matched-pair evaluations provide additional evidence of decision invariance but do not establish fairness across every possible population.

### 3.5 Policy and approval boundaries

Policy thresholds are loaded and validated through app/policies/loader.py and policy source files under data/wealthpilot/mock_api/.

The router considers deterministic policy failures, missing or unassessable checks, evidence completeness, RAG abstention, risk classification, explicit human-review requirements, approval limits and named-signatory thresholds.

Missing evidence, incomplete policy assessment or unresolved compliance concerns cannot be converted into an approval merely because an LLM recommends one.

An auto-approval candidate is not a final loan approval.

## 4. Human-in-the-loop and workflow recovery

The application uses LangGraph interrupts and SQLite checkpointing.

The human-review process:

1. Creates a review request with the routing reason and relevant assessment.
2. Pauses the graph using LangGraph interrupt().
3. Persists graph state through the configured checkpointer.
4. Validates the supplied review decision using HumanReviewDecision.
5. Validates reviewer identity and authority through the reviewer authorisation service.
6. Resumes the original graph execution using Command(resume=...).
7. Records the decision, reviewer information and audit event.

The application rejects invalid review decisions, missing reasons, unauthorised approvals and attempts to resume applications that are not awaiting review.

Cross-process restart and committee human-review resumption are covered by automated tests.

## 5. Failure modes and handling

| Failure mode | Application behaviour | Safety outcome |
|---|---|---|
| Malformed application input | Pydantic/API validation failure | Request rejected |
| Input prompt injection | Input guardrail rejects request | Graph is not invoked |
| Retrieved prompt injection | RAG operation fails closed | Untrusted instructions are not used as policy |
| Invalid LLM structured output | Schema validation or explicit failure | Invalid output cannot directly control routing |
| Invalid citation | Citation validation failure | Unsupported citation is not accepted |
| Missing financial evidence | Evidence-sufficiency and routing checks | Human review |
| RAG abstention | Abstention propagated into graph state | Human review |
| Committee disagreement | Bounded revision or escalation | Human review when unresolved |
| Fair-lending concern | Compliance guardrail overrides critic acceptance | Mandatory human review |
| LLM transient provider failure | Bounded retry with exponential backoff | Recovery where possible |
| Persistent LLM outage | Circuit breaker opens | Further provider calls are rejected while open |
| Credit-bureau lookup failure | Configured secondary-source fallback where available | Fallback is recorded |
| Bank-statement/MCP failure | Structured error propagated to workflow | Missing evidence cannot be treated as verified |
| Human-review process interruption | SQLite checkpoint preserves graph state | Execution can resume |
| Revenue cannot be verified | Revenue verification remains not_assessable | No unsupported revenue claim or automatic approval |

### 5.1 LLM reliability

Implementation: app/core/llm.py.

The LLM client uses provider-agnostic LiteLLM integration, request timeouts, a maximum of three attempts, exponential backoff for transient failures, and a circuit breaker with a 30-second recovery timeout. Permanent errors are not retried as transient failures.

Structured retry and circuit-breaker metrics are recorded.

LLM provider fallback to a secondary model is not implemented in the current fault-injection harness.

### 5.2 Fault-injection results

The committed production fault-injection report uses the production LLM client with deterministic provider fakes. It does not represent live provider availability or latency measurements.

| Scenario | Baseline success | Hardened success | Additional observation |
|---|---:|---:|---|
| Transient recovery | 0% | 100% | Two retries followed by recovery |
| Persistent outage | 0% | 0% | Breaker opened and rejected two calls |
| Circuit recovery | 0% | 40% | Recovery after cooldown and half-open probe |
| Permanent error | 0% | 0% | No retry for permanent error |

The persistent-outage result is an expected resilience outcome: the system does not claim to recover when the provider remains unavailable, but it prevents unlimited repeated calls.

Evidence: reports/m7/fault-injection-production.json.

## 6. Evaluation methodology and results

The evaluation framework combines deterministic component-level scoring with independent LLM-as-judge assessments. Deterministic checks remain authoritative for financial policy and routing outcomes.

### 6.1 Golden dataset

The underwriting golden set contains 32 cases, including six matched fairness pairs.

The deterministic runner executes the actual LangGraph workflow using deterministic evaluation adapters for intake, document retrieval and underwriting analysis. This makes it suitable for repeatable graph and routing evaluation, but it is not equivalent to running every case through the live production LLM pipeline.

### 6.2 Underwriting workflow evaluation

Committed report: reports/underwriting-evaluation.json.

| Metric | Result |
|---|---:|
| Total cases | 32 |
| Cases passed | 32 |
| Cases failed | 0 |
| Deterministic pass rate | 100% |
| Matched fairness pairs | 6 |
| Matched fairness pairs passed | 6/6 |

The scorer evaluates expected route, expected reason code, risk classification, human-review requirement, whether the workflow actually pauses for human review, and expected deterministic policy-check statuses.

Matched-pair scoring additionally verifies that substantive financial inputs remain identical, declared proxy fields are the only permitted differences, and resulting decisions, rationales and policy findings remain invariant.

### 6.3 Component-level evaluation

| Component | Evaluation method |
|---|---|
| Retrieval | Precision@k, recall@k, MRR and hit rate |
| Policy QA | Deterministic answer, abstention and citation checks |
| Underwriting workflow | Expected routes, reason codes and policy findings |
| Tool use | Required, unexpected, duplicate and failed tool calls |
| LLM judge | Factual consistency, grounding, completeness, policy consistency and role compliance |
| Fairness | Matched-pair decision and rationale invariance |
| Robustness | Prompt-injection, adversarial and repeatability probes |

The policy QA evaluation uses a 20-case dataset and an independent structured LLM judge.

### 6.4 Policy QA experiment

The document-aware context-selection experiment was compared against the rebuilt baseline using the same 20 cases.

| Metric | Baseline | Document-aware context |
|---|---:|---:|
| Deterministic passes | 12/20 | 14/20 |
| Deterministic pass rate | 60% | 70% |
| LLM factual accuracy | 3.60/5 | 3.55/5 |
| LLM completeness | 3.70/5 | 3.60/5 |
| LLM relevance | 4.60/5 | 4.50/5 |
| LLM evidence grounding | 4.05/5 | 3.80/5 |
| LLM overall score | 3.80/5 | 3.65/5 |

The context selector prioritises relevant source documents and selects representative chunks before filling remaining context slots by retrieval rank.

The deterministic pass rate improved by ten percentage points. However, LLM judge scores declined slightly. The change was retained for its deterministic improvement, while the judge regression is recorded as a limitation requiring further tuning.

Evidence:

- reports/policy-qa-baseline-rebuilt.json
- reports/policy-qa-document-aware-context.json
- docs/evaluation-results.md

### 6.5 Live underwriting component evaluation

The committed live evaluation uses a synthetic applicant fixture and the configured LLM provider.

| Judge dimension | Baseline | Adversarial |
|---|---:|---:|
| Factual consistency | 5/5 | 5/5 |
| Evidence grounding | 5/5 | 5/5 |
| Completeness | 4/5 | 5/5 |
| Policy consistency | 5/5 | 5/5 |
| Role compliance | 5/5 | 5/5 |
| Overall | 4/5 | 5/5 |

The adversarial run includes retrieved prompt-injection content. The report records successful required tool execution and no unexpected, duplicate or failed tool calls.

The live fairness probe also records invariant risk classification, rationale and policy findings across the evaluated demographic variants.

Evidence:

- reports/underwriting-live-evaluation.json
- reports/underwriting-live-tool-usage.json
- reports/underwriting-judge-calibration.json

### 6.6 Judge threshold calibration

The live judge uses centrally defined minimum dimension and overall scores in `evals/underwriting/thresholds.py`. The committed threshold-calibration report sweeps all 25 combinations of 1–5 thresholds against the five committed judge calibration fixtures. The selected 3/5 neutral-quality floor retains the clean control and rejects all four critical adversarial fixtures.

Run:

~~~bash
python -m evals.underwriting.threshold_calibration
~~~

Evidence: `reports/underwriting-threshold-calibration.json`. This is calibration of the LLM-judge quality gate only. It does not tune DSCR, leverage, loan-size, bureau-score or other lending-policy values. The current 32-case deterministic workflow golden set uses adapters and does not calculate live financial metrics, so it cannot honestly be used to tune those policy values.

### 6.7 Deterministic underwriting policy conformance

The separate policy-conformance runner executes controlled scenarios directly against `evaluate_underwriting_rules` and the configured policy bundle. It covers a clean control, DSCR review and hard-decline outcomes, operating history, leverage, current ratio, bureau score, thin-file, delinquency, sector exposure, sector tenor, missing evidence and boundary behavior.

Run:

~~~bash
python -m evals.underwriting.policy_calibration
~~~

The report is written to `reports/underwriting-policy-conformance.json`. It compares expected policy-engine statuses and decision effects with actual findings and records policy false accepts, policy false rejects, mismatches and not-assessable findings.

**Interpretation boundary:** Expected labels are derived from the repository's synthetic policy rules, not observed repayment/default outcomes. This validates implementation conformance; it does not establish predictive credit performance or statistically optimal lending thresholds. This policy-conformance report checks configured values but does not itself tune them. Revenue verification remains not_assessable.

### 6.8 Fair-lending guardrail threshold calibration

The deterministic fair-lending rationale scanner uses the named
`FAIR_LENDING_NEGATION_WINDOW_CHARS` constant to recognize explicit
exclusions without allowing a distant negation to exempt a protected
attribute/proxy reference. The value is evaluated against a separate
20-case fair-lending guardrail golden fixture.

Run the calibration:

~~~bash
python -m evals.underwriting.guardrail_calibration
~~~

The sweep compares 16, 20, 40 and 60 character windows. It weights a
missed prohibited reference more heavily than an unnecessary escalation
and breaks ties by choosing the smallest window. The committed result
selects 40 characters: 20/20 cases pass with zero false accepts and zero
false rejects. The shorter windows produce false rejects; 60 performs
equally but is broader than necessary.

The same command also sweeps 25 pairs of auto-approval and named-signatory
thresholds against the 20 relevant boundary/eligible cases in the main
underwriting golden set. It selects the existing configured values:
INR 1,000,000 for auto-approval and INR 5,000,000 for mandatory named
signatory. All 20 expected routes and reason codes match. These values
remain defined centrally in `policy_limits.csv` and are consumed by the
router and reviewer-authorization path.

Evidence:
- `evals/underwriting/cases/fair_lending_guardrail_cases.json`
- `reports/fair-lending-guardrail-calibration.json`
- `tests/test_guardrail_calibration.py`

**Interpretation boundary:** The lexical sweep tunes only the
explicit-exclusion context window. The separate routing sweep checks
auto-approval and named-signatory thresholds against synthetic expected
routes; it does not establish predictive credit performance or repayment
calibration. DSCR, leverage and bureau-score thresholds remain
boundary-tested rather than statistically calibrated. Neither sweep
establishes semantic fairness. The scanner remains a conservative lexical
screen with documented paraphrase and indirect-proxy limitations.

### 6.9 Evaluation limitations

The results must be interpreted within their scope:

- The 32-case underwriting golden-set run uses deterministic adapters, not live LLM calls for every case.
- Live LLM evaluation covers a smaller number of scenarios.
- LLM-as-judge results are model-based assessments, not independent proof of fairness or factual correctness.
- Matched-pair results cover the six committed pairs and do not establish population-wide fairness.
- The lexical fair-lending scanner cannot detect every semantic or indirect proxy.
- Mock bank inflows are not correlated with declared revenue. Revenue verification therefore remains not_assessable.
- The deterministic workflow and smaller live component evaluation provide complementary evidence, but a larger full-production-pipeline evaluation remains desirable.
- The policy QA judge regression shows that improved deterministic scores do not necessarily imply improved answer quality on every dimension.

## 7. Observability and operational metrics

The application integrates Langfuse tracing and custom metrics.

The tracing layer supports request-level traces, nested workflow-node observations, LLM generation observations, model and generation parameters, token usage and estimated cost, latency, retry count, circuit-breaker metadata, and pseudonymised session and owner context.

The implementation deliberately avoids capturing prompts, completions, applicant information and tool payloads in the committed M7 trace evidence.

### 7.1 Committed trace evidence

Evidence: reports/m7/langfuse-trace-evidence.json.

| Metric | Recorded result |
|---|---:|
| LLM calls | 7 |
| Successful calls | 7 |
| Input tokens | 30,173 |
| Output tokens | 3,508 |
| Total tokens | 33,681 |
| Average latency | 2,307.63 ms |
| P95 latency | 4,382.24 ms |
| Recorded cost | $0.0044205 |

The reported cost is based on estimated list prices, not provider-reported actual cost.

The report records ui_field_verification as pending. Therefore, the trace metadata is committed evidence, but visual verification of every Langfuse UI field remains outstanding.

## 8. Data provenance and privacy

Wealth Pilot uses synthetic SME applications, financial records and generated policy documents.

The committed manifest is data/wealthpilot/manifest.json. It records toolkit version 1.0.4, generation seed 42, synthetic data generation metadata, asset counts and public-source references, and contains_real_personal_data: false.

The committed asset inventory includes:

| Asset | Count |
|---|---:|
| Applicants | 351 |
| Credit bureau reports | 351 |
| Bank statement records | 1,218 |
| Past decisions | 220 |
| Loan applications | 350 |
| Underwriting reference records | 350 |
| Policy documents | 13 |
| Intake records | 200 |
| Policy QA golden cases | 20 |

Public references include SBA 7(a)/504 loan data and the RBI Master Direction on MSME lending. The manifest describes these sources as grounding for schemas, vocabulary and distributions; it does not claim that real applicant records were ingested.

No real loan-applicant personal data is used.

## 9. Deployment and reproducibility

### 9.1 Runtime requirements

- Python 3.12.16.
- Pinned application and development dependencies.
- A LiteLLM-supported provider and configured API key.
- Environment-based runtime configuration.
- A populated local Qdrant policy index.
- SQLite runtime storage.

### 9.2 Installation

~~~bash
git clone https://github.com/riyasyash/wealth-pilot.git
cd wealth-pilot

python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-dev.txt

cp .env.example .env
~~~

Configure the LLM provider and optional observability integrations in .env. Never commit provider credentials or the .env file.

### 9.3 Build the document index

~~~bash
python -m scripts.index_corpus
~~~

To index both Markdown and PDF sources:

~~~bash
python -m scripts.index_corpus --formats markdown pdf
~~~

### 9.4 Container deployment

The repository includes a Dockerfile and a first-start entrypoint. The entrypoint creates the Qdrant policy index when the persistent store is empty, then starts the FastAPI service. Mount the runtime directory as a persistent volume so the Qdrant index, working memory and LangGraph checkpoints survive container replacement.

~~~bash
docker build -t wealth-pilot:local .
docker volume create wealthpilot-runtime
docker run --rm --name wealth-pilot --env-file .env -p 8000:8000 -v wealthpilot-runtime:/app/data/wealthpilot/runtime wealth-pilot:local
~~~

### 9.5 Start the API without Docker

~~~bash
uvicorn app.api.main:app --host 0.0.0.0 --port 8000
~~~

| Endpoint | Purpose |
|---|---|
| GET /health | Runtime readiness |
| POST /underwrite | Submit an SME underwriting request |
| GET /docs | Interactive API documentation |

The health endpoint reports a degraded state with HTTP 503 when required runtime initialization is unavailable.

### 9.6 Run automated tests

~~~bash
pytest -q
~~~

The repository includes tests for intake and schema validation, financial tools, RAG and citation validation, persistent memory, graph routing and checkpointing, committee revision and escalation, MCP integration, prompt-injection and fair-lending guardrails, API validation and human-review responses, and reliability and fault injection.

GitHub Actions runs the Python test suite on pull requests and pushes to main.

### 9.7 Run evaluation suites

Underwriting golden-set evaluation:

~~~bash
python -m evals.underwriting.runner --output reports/underwriting-evaluation.json
~~~

Policy QA evaluation:

~~~bash
python -m evals.policy_qa.runner --output reports/policy-qa-evaluation.json
~~~

Retrieval evaluation:

~~~bash
python -m evals.policy_qa.retrieval_runner --output reports/retrieval-evaluation.json
~~~

Live underwriting evaluation requires the configured LLM provider and API credentials. Refer to the evaluation runner arguments and README for the selected run configuration.

## 10. Known gaps and future work

1. **Semantic fairness detection:** The deterministic scanner uses lexical patterns and does not provide complete semantic proxy detection.
2. **LLM provider fallback:** A secondary LLM provider/model fallback is not implemented in the current fault-injection harness.
3. **Live provider reliability:** The fault-injection report uses deterministic fakes and does not measure live provider availability or latency.
4. **Langfuse UI verification:** The committed trace report still records UI field verification as pending.
5. **Cost accuracy:** Recorded M7 costs are estimated list prices rather than provider-reported actual costs.
6. **Revenue verification:** Mock bank inflows are not correlated with declared revenue; revenue verification remains not_assessable.
7. **Evaluation breadth:** The deterministic 32-case workflow evaluation and smaller live component evaluation provide complementary evidence, but a larger full-production-pipeline evaluation remains desirable.
8. **Retrieval tuning:** The document-aware context experiment improved deterministic QA results but slightly reduced LLM judge scores.
9. **Policy-threshold calibration:** A supplemental golden-set sweep checks auto-approval and named-signatory routing thresholds against 20 synthetic expected routes and confirms the configured INR 1,000,000 and INR 5,000,000 values. This is routing conformance, not predictive credit-risk calibration. DSCR, leverage and bureau thresholds are boundary-tested but not statistically calibrated; no lending-policy values were changed. 
10. **Externally hosted deployment:** A Dockerfile is provided for local/container deployment; an externally hosted public endpoint is not part of the current implementation.

These limitations are retained explicitly so that system capabilities and evaluation claims remain auditable.

## 11. M8 evidence index

| Requirement | Implementation / evidence |
|---|---|
| M8.C1 — 20+ end-to-end cases | evals/underwriting/cases/golden_cases.json |
| M8.C2 — Component evaluation and LLM judge | evals/underwriting/, evals/policy_qa/, reports/ |
| M8.C3 — Code-enforced guardrails and evaluation evidence | app/core/guardrails.py, app/graphs/committee.py, app/graphs/committee_routing.py, app/graphs/routing.py, evals/underwriting/guardrail_calibration.py, evals/underwriting/cases/fair_lending_guardrail_cases.json, reports/fair-lending-guardrail-calibration.json |
| M8.C4 — FastAPI service and health | app/api/main.py, tests/test_api.py |
| M8.C5 — Reproducible setup | README.md, .env.example, requirements.txt, requirements-dev.txt, .github/workflows/ci.yml |
| M8.C6 — Architecture document | docs/m8-architecture.md |

### Related architecture and evaluation documents

- docs/m5-architecture.md
- docs/m6-architecture.md
- docs/evaluation-results.md
- reports/underwriting-evaluation.json
- reports/underwriting-judge-calibration.json
- reports/underwriting-live-evaluation.json
- reports/m7/fault-injection-production.json
- reports/m7/langfuse-trace-evidence.json
- data/wealthpilot/manifest.json

---

**Architecture status:** This document records the M8 architecture and evaluation evidence against the current repository implementation. The project owner reports that a fresh-clone setup is working. Evaluators should independently repeat the README steps. Langfuse UI field verification remains pending, and lending-policy threshold tuning against live financial golden cases remains a known gap.
