# Wealth Pilot

**An evidence-grounded, multi-agent SME loan underwriting and credit research assistant.**

Wealth Pilot demonstrates how LLM-powered agents, deterministic financial policies, document retrieval, external financial data and human oversight can work together in a structured SME lending workflow.

The system analyses SME loan applications, gathers supporting financial evidence, evaluates risk, checks policy compliance and produces an auditable recommendation. It is designed to assist underwriting teams, not to replace authorised credit decision-makers.

---

## 1. Problem Statement

Small and medium enterprise (SME) lending involves reviewing information from multiple sources:

- Loan applications and financial statements.
- Bank transaction histories.
- Credit bureau reports.
- Internal lending policies and sector-specific requirements.
- Regulatory and fair-lending guidelines.

These sources are often fragmented, inconsistent or incomplete. Underwriters must manually reconcile financial information, calculate financial ratios, interpret policies and document their reasoning.

Wealth Pilot explores how an AI-assisted underwriting system can:

1. Extract structured information from unstructured loan applications.
2. Retrieve relevant financial and policy evidence.
3. Perform financial calculations using deterministic tools.
4. Assess credit risk and identify missing information.
5. Independently review financial and compliance findings.
6. Explain recommendations with traceable evidence.
7. Escalate uncertain or sensitive decisions to authorised human reviewers.

**Design principle:** LLMs provide analysis and explanations. Deterministic business rules and authorised human reviewers retain control over lending decisions.

---

## 2. Key Capabilities

### Application intake

- Extracts structured application and financial information from applicant narratives.
- Validates extracted fields using typed domain models.
- Identifies incomplete applications and missing financial information.
- Maintains an intake evaluation dataset with reviewed annotations.

### Financial analysis

- Calculates financial indicators such as DSCR and loan interest.
- Retrieves bank statement and credit bureau evidence.
- Evaluates financial information using structured tools.
- Distinguishes verified evidence from applicant-declared information.
- Tracks missing or insufficient evidence instead of fabricating values.

### Policy and document intelligence

- Ingests financial and lending-policy documents.
- Supports PDF and Markdown document ingestion.
- Uses semantic retrieval and context selection to provide relevant evidence.
- Produces document-grounded responses with citations.
- Supports abstention when sufficient evidence is unavailable.

### Multi-agent underwriting committee

The underwriting workflow uses specialised agents:

| Agent | Responsibility |
|---|---|
| Financial Analyst | Produces the initial evidence-backed financial assessment |
| Risk Reviewer | Independently challenges financial assumptions and risk findings |
| Compliance Reviewer | Reviews policy compliance and fair-lending concerns |
| Committee Critic | Evaluates evidence integrity and consistency across committee findings |

A deterministic LangGraph workflow coordinates the agents and controls execution.

### Human-in-the-loop review

- The Analyst can invoke the typed `request_human_review` tool when the assessment is borderline, evidence is insufficient or a compliance concern prevents a safe conclusion.
- The tool returns a structured hand-off request only; the existing LangGraph interrupt performs the pause and the reviewer-authorization service controls resumption.
- Uses LangGraph interrupts to pause underwriting workflows.
- Persists workflow state through SQLite checkpointing.
- Validates reviewer authorisation before accepting review decisions.
- Records reviewer decisions and associated audit information.
- Routes uncertain or incomplete assessments for human review.

### Memory and observability

- Persistent working memory.
- Episodic, semantic and procedural memory components.
- SQLite-backed workflow checkpointing.
- LLM token, cost, latency and reliability instrumentation.
- Langfuse tracing integration.
- Operational metrics and fault-injection evaluation.

### MCP integration

Wealth Pilot exposes financial-system capabilities through a Model Context Protocol (MCP) server.

The MCP integration provides access to mock financial systems and policy resources, including:

- Credit bureau reports.
- Bank statement analysis.
- Fair-lending policy resources.
- Underwriting committee review guidance.

---

## 3. Architecture

Wealth Pilot uses a workflow-oriented architecture rather than allowing a single autonomous agent to control the entire lending process.

```mermaid
flowchart TD
    USER[Loan Application] --> API[FastAPI Service]
    API --> INTAKE[Intake Agent]

    INTAKE --> VALIDATION[Typed Domain Validation]
    VALIDATION --> RAG[Financial Document RAG]

    RAG --> ANALYST[Financial Analyst]

    ANALYST --> TOOLS[Financial Tools]
    TOOLS --> MCP[MCP Gateway]
    MCP --> DATA[Mock Financial Systems]

    ANALYST --> RISK[Risk Reviewer]
    RISK --> COMPLIANCE[Compliance Reviewer]
    COMPLIANCE --> CRITIC[Committee Critic]

    CRITIC --> ROUTER[Deterministic Policy Router]

    ROUTER -->|Decline| DECLINE[Decline]
    ROUTER -->|Human Review| HUMAN[Human Review]
    ROUTER -->|Eligible| CANDIDATE[Auto-Approval Candidate]

    HUMAN --> AUDIT[Audit Trail]
    DECLINE --> AUDIT
    CANDIDATE --> AUDIT

    RAG --> MEMORY[Persistent Memory]
    ANALYST --> MEMORY
    API --> OBS[Observability and Tracing]
```

### Architectural components

| Component | Implementation |
|---|---|
| API | FastAPI |
| Workflow orchestration | LangGraph |
| Agent communication | LLM client and structured domain models |
| LLM integration | LiteLLM |
| Document retrieval | Qdrant and FastEmbed |
| Keyword retrieval | BM25 |
| Document processing | PyPDF and custom Markdown loaders |
| Persistent memory | SQLite and Qdrant |
| Workflow checkpointing | LangGraph SQLite checkpointer |
| External tool integration | MCP |
| Observability | Langfuse and custom metrics |
| Validation | Pydantic |
| Testing | Pytest and pytest-cov |

### Underwriting decision boundaries

The workflow separates analysis from decision authority.

- LLM-generated assessments do not override deterministic policy checks.
- Missing or insufficient evidence can result in human review.
- An auto-approval candidate is not equivalent to an executed loan approval.
- Loan disbursement is outside the scope of this project.

For additional implementation details, see:

- [M5 — LangGraph Underwriting Architecture](docs/m5-architecture.md)
- [M6 — Multi-Agent Underwriting Committee and MCP Architecture](docs/m6-architecture.md)
- [M8 — Evaluation, Guardrails and Deployment Architecture](docs/m8-architecture.md)

---

## 4. Repository Structure

```text
wealth-pilot/
├── app/
│   ├── agents/          # Specialised underwriting agents
│   ├── api/             # FastAPI service and runtime composition
│   ├── core/            # LLM client, configuration and reliability
│   ├── domain/          # Typed domain and financial models
│   ├── graphs/          # LangGraph workflows and routing
│   ├── mcp/              # MCP client and financial-system server
│   ├── observability/   # Metrics and tracing
│   ├── policies/        # Policy loading and validation
│   ├── prompts/         # Agent prompt definitions
│   ├── services/        # RAG, memory and business services
│   └── tools/           # Financial and external-data tools
│
├── data/
│   └── wealthpilot/
│       ├── corpus/      # Financial and policy documents
│       ├── eval/        # Policy QA evaluation dataset
│       ├── intake/      # Synthetic intake dataset and annotations
│       └── mock_api/    # Mock financial-system datasets
│
├── docs/
│   ├── evaluation-results.md
│   ├── m5-architecture.md
│   ├── m6-architecture.md
│   └── m8-architecture.md
│
├── evals/
│   ├── policy_qa/       # Retrieval and policy QA evaluation
│   └── underwriting/   # Underwriting golden cases and evaluation
│
├── reports/
│   ├── evaluation/      # Retrieval and experiment reports
│   ├── m1/              # Intake evaluation reports
│   ├── m7/              # Fault-injection reports
│   └── underwriting-threshold-calibration.json
│
├── scripts/             # Indexing, demos and evaluation utilities
│   └── docker_entrypoint.py
├── tests/               # Automated test suite
├── .env.example
├── Dockerfile
├── .dockerignore
├── requirements.in
├── requirements.txt
├── requirements-dev.in
└── requirements-dev.txt
```

---

## 5. Data Sources and Synthetic Data

Wealth Pilot uses synthetic SME applicants, financial records and policy documents for development and evaluation.

The committed data manifest is:

`data/wealthpilot/manifest.json`

It records the generated dataset version, seed, assets and public sources used for schema and distribution grounding.

### Synthetic dataset

The committed manifest describes:

| Dataset | Records |
|---|---:|
| Applicants | 351 |
| Credit bureau reports | 351 |
| Bank statements | 1,218 |
| Past decisions | 220 |
| Loan applications | 350 |
| Underwriting reference records | 350 |
| Intake records | 200 |
| Policy QA golden cases | 20 |

The mock financial system also includes policy limits, risk grades, approval authorities, sector policies, reason codes, reference rates and signatories.

The document corpus contains 13 synthetic policy and sector-specific documents, with Markdown and PDF representations.

### Public sources referenced

The dataset manifest references the following sources:

- [SBA 7(a) and 504 Loan Data Reports](https://catalog.data.gov/dataset/sba-7a-and-504-loan-data-reports)
- [RBI Master Direction on MSME lending](https://rbi.org.in/commonman/English/scripts/notification.aspx?id=2327)
- [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)
- [Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)

These sources are referenced for schema, vocabulary, distribution or adversarial-testing context as described in the manifest. They are not presented as the underlying real applicant records used by the application.

Check the relevant source's licensing terms before redistributing derived material.

**Data privacy:** The committed Wealth Pilot dataset is synthetic and the manifest declares that it contains no real personal data.

---

## 6. Prerequisites

- Python 3.12.16
- pip
- An LLM provider supported by the configured LiteLLM client
- An API key or provider configuration, where required

The dependency versions are pinned in the committed requirements files.

---

## 7. Installation and Configuration

### Clone the repository

```bash
git clone https://github.com/riyasyash/wealth-pilot.git
cd wealth-pilot
```

### Create a virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

For application execution:

```bash
pip install -r requirements.txt
```

For development and testing:

```bash
pip install -r requirements-dev.txt
```

### Configure environment variables

```bash
cp .env.example .env
```

Configure the LLM provider in `.env`. The default is Vercel AI Gateway:

```dotenv
LLM_MODE=direct
LLM_MODEL=google/gemini-2.5-flash-lite
LLM_API_BASE=https://ai-gateway.vercel.sh/v1
LLM_API_KEY=your-vercel-ai-gateway-key

LLM_TEMPERATURE=0
LLM_MAX_TOKENS=2048
LLM_TIMEOUT=60
LLM_TLS_COMPAT_MODE=false
```

The application uses the LiteLLM Python SDK for both modes. Both endpoints are
accessed through LiteLLM's OpenAI-compatible adapter; the application does not
import or call the OpenAI Python SDK directly.

- `LLM_MODE=direct`: call Vercel AI Gateway. Keep the Vercel endpoint and key,
  and set `LLM_MODEL` to a Vercel model ID such as
  `google/gemini-2.5-flash-lite`.
- `LLM_MODE=gateway`: call your LiteLLM Proxy using LiteLLM SDK's
  `use_litellm_proxy` routing. Set `LLM_API_BASE` to the proxy root URL
  (for example, `http://localhost:4000`, without `/v1`), `LLM_API_KEY` to
  its proxy key, and `LLM_MODEL` to a model alias configured on that proxy.

Switching modes changes the endpoint and credentials, not the application
adapter or agent code.

For Langfuse tracing, configure:

```dotenv
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_BASE_URL=https://cloud.langfuse.com
LANGFUSE_TRACING_ENVIRONMENT=development
```

Runtime storage configuration:

```dotenv
WEALTHPILOT_RUNTIME_DIR=data/wealthpilot/runtime
WEALTHPILOT_QDRANT_PATH=data/wealthpilot/runtime/qdrant
WEALTHPILOT_API_OWNER_ID=wealthpilot-api
```

`LLM_MODEL` defaults to `google/gemini-2.5-flash-lite` in direct mode and is required in gateway mode. `LLM_API_KEY` must contain the credential for the selected endpoint. The remaining LLM and observability settings depend on the selected provider and integrations.

Set `LLM_TLS_COMPAT_MODE=true` only when a TLS-inspecting network causes the default HTTPS transport to fail. This opts LiteLLM into the operating-system trust store and a shared HTTPX client with certificate verification enabled, TLS 1.2 or newer, and HTTP/1.1. Its timeout follows `LLM_TIMEOUT`. The default is `false`.

Never commit `.env` or provider credentials.

---

## 8. Build the Policy Document Index

The API runtime expects an indexed policy corpus.

Build the index from the repository root:

```bash
python -m scripts.index_corpus
```

By default, the script indexes Markdown documents from:

`data/wealthpilot/corpus/markdown/`

The default Qdrant storage path is:

`data/wealthpilot/runtime/qdrant/`

To index both Markdown and PDF documents:

```bash
python -m scripts.index_corpus --formats markdown pdf
```

The indexing script reports the number of discovered documents, indexed chunks and stored Qdrant points.

The API will report an unavailable runtime if the policy index is empty.

---

## 9. Running the Application

### Run with Docker

Build the image from the repository root:

```bash
docker build -t wealth-pilot:local .
```

Create a persistent volume for the Qdrant index and SQLite runtime state, then start the API:

```bash
docker volume create wealthpilot-runtime

docker run --rm \
  --name wealth-pilot \
  --env-file .env \
  -p 8000:8000 \
  -v wealthpilot-runtime:/app/data/wealthpilot/runtime \
  wealth-pilot:local
```

On first startup, the container builds the policy index if the persistent Qdrant store is empty. Subsequent starts reuse the indexed data. The volume also preserves working memory and LangGraph checkpoints. Keep `WEALTHPILOT_RUNTIME_DIR` and `WEALTHPILOT_QDRANT_PATH` aligned with the container paths shown above when overriding the defaults.

Check readiness:

```bash
curl http://localhost:8000/health
```

Supply credentials through `.env` using `--env-file`; never bake secrets into the image.

### Run without Docker

### Start the API server

```bash
uvicorn app.api.main:app --host 0.0.0.0 --port 8000
```

The API is available at:

- API base URL: `http://localhost:8000`
- Swagger documentation: `http://localhost:8000/docs`
- Health endpoint: `http://localhost:8000/health`

### Health check

```bash
curl http://localhost:8000/health
```

A ready service returns:

```json
{
  "status": "ok",
  "service": "wealth-pilot",
  "runtime": "ready",
  "error": null
}
```

If runtime initialization fails, the health endpoint reports a degraded state and returns HTTP 503.

### Submit an underwriting request

The underwriting endpoint is:

`POST /underwrite`

Example:

```bash
curl -X POST http://localhost:8000/underwrite \
  -H "Content-Type: application/json" \
  -d '{
    "application_id": "ASH-DEMO-001",
    "applicant_id": "ASH-A-00001",
    "application_text": "Business: Example Auto Components Pvt Ltd. Sector: Auto Components. Location: Pune, Maharashtra. The business requests a term loan of INR 20000000 for a tenor of 48 months. Purpose: Purchase machinery and expand production capacity. Annual revenue is INR 85000000. EBITDA is INR 16713441. Existing debt is INR 34114701.",
    "statement_start_month": "2025-02",
    "statement_end_month": "2026-07",
    "channel": "api",
    "document_rag_query": "What are the financial eligibility and documentation requirements?"
  }'
```

The applicant identifier must correspond to a record in the mock financial system.

The application text is untrusted input and is subject to validation and prompt-injection checks.

### Response

The response includes fields such as:

- `application_id`
- `thread_id`
- `status`
- `route`
- `reason_code`
- `risk_level`
- `risk_summary`
- `human_review_required`
- `review_request`
- `policy_checks`
- `citations`

Possible outcomes include a completed assessment or a pending human-review state.

The API also returns explicit error responses for invalid input, rejected requests and unavailable dependencies.

### Interactive API documentation

FastAPI exposes the generated OpenAPI interface at:

`http://localhost:8000/docs`

---

## 10. Running Demonstrations

### Financial underwriting demonstration

```bash
python -m scripts.demo_underwriting
```

This demonstration runs the financial underwriting agent against a synthetic applicant and records:

- LLM interactions.
- Financial tool executions.
- Credit bureau lookup.
- Evidence references.
- Risk analysis.
- Tool execution validation.

The transcript is written to:

`artifacts/underwriting_demo.json`

### Multi-agent underwriting committee demonstration

```bash
python -m scripts.demo_underwriting_committee
```

This demonstration exercises the multi-agent committee workflow, including risk review, compliance review, committee critique, routing and observability.

The committee transcript and per-agent observability metrics are written to:

`reports/m7/committee-observability.json`

When Langfuse credentials are configured, the demonstration flushes its traces
before exiting. Verify the run contains nested workflow-node spans, tool spans,
and LLM generations with token usage and cost.

Both demonstrations require a configured LLM provider and the indexed policy corpus.

---

## 11. Evaluation Framework

Wealth Pilot uses component-level and workflow-level evaluation.

The evaluation framework combines deterministic scoring with LLM-as-a-judge assessments.

### Policy QA evaluation

The policy QA evaluation measures:

- Answer correctness.
- Evidence grounding.
- Citation quality.
- Completeness.
- Relevance.
- Abstention behaviour.

Run:

```bash
python -m evals.policy_qa.runner \
  --output reports/policy-qa-evaluation.json
```

The default runner uses the committed 20-case policy QA dataset and the existing Qdrant index.

It enables the LLM judge by default.

To run deterministic checks without the judge:

```bash
python -m evals.policy_qa.runner \
  --skip-judge \
  --output reports/policy-qa-deterministic.json
```

To evaluate query expansion:

```bash
python -m evals.policy_qa.runner \
  --enable-query-expansion \
  --output reports/policy-qa-query-expansion.json
```

### Deterministic underwriting evaluation

The underwriting golden dataset contains 32 cases, including six matched fairness pairs.

The deterministic evaluation checks:

- Expected underwriting route.
- Reason codes.
- Risk classifications.
- Human-review requirements.
- Actual workflow interruptions.
- Expected policy-check statuses.
- Matched-pair fairness invariance.

Run:

```bash
python -m evals.underwriting.runner \
  --output reports/underwriting-evaluation.json

Fair-lending guardrail threshold calibration:

```bash
python -m evals.underwriting.guardrail_calibration
```

The run writes `reports/fair-lending-guardrail-calibration.json`. It
compares the lexical explicit-exclusion context window against 20
synthetic protected-attribute/proxy probes, and sweeps 25 pairs of
auto-approval/named-signatory thresholds against 20 relevant cases from
the underwriting golden set. The selected INR 1,000,000 and INR 5,000,000
values match the central policy configuration. This is synthetic routing
conformance, not predictive credit-risk validation or semantic fairness.
```

### Live underwriting evaluation

The live evaluation exercises the configured LLM and underwriting tools.

It includes:

- Baseline underwriting assessment.
- Adversarial underwriting assessment.
- Tool-use validation.
- Fairness matched-pair probe.
- Rationale repeatability.
- Retrieved-context injection resistance.
- LLM judge assessment.

Run:

```bash
python -m evals.underwriting.live_runner
```

The default output path is:

`reports/underwriting-live-evaluation.json`

This evaluation requires a working LLM provider configuration and may incur provider usage costs.

Calibrate the live judge acceptance thresholds against the committed clean and adversarial calibration fixtures:

```bash
python -m evals.underwriting.threshold_calibration
```

The sweep report is written to `reports/underwriting-threshold-calibration.json`. It calibrates the LLM-judge quality gate; it does not change lending-policy values.

### Live Analyst human hand-off tool evidence

The Analyst can select the typed `request_human_review` tool when evidence is
insufficient, the case is borderline, policy interpretation is uncertain, or
a compliance concern prevents a safe conclusion. Run the dedicated live
evaluation with a configured LLM provider:

```bash
python -m scripts.run_human_handoff_tool_evaluation
```

The script uses a synthetic incomplete-evidence fixture and records the
model-selected tool name, structured arguments, tool execution result and
application-generated hand-off metadata. It deliberately does not persist
prompts, completions or applicant payloads. The command exits non-zero unless
the model selects and successfully executes the hand-off tool.

The report is written to
`reports/underwriting-human-handoff-tool-run.json`. Review the output,
confirm that it contains no sensitive data, and commit it as evaluation
evidence. This live run proves Analyst tool selection and execution; the
LangGraph interrupt, reviewer authorization and resume path are covered
separately by the underwriting graph human-review tests.

This evaluation requires a working LLM provider configuration and may incur
provider usage costs. A failed run must not be replaced with a fabricated
success report.

### Deterministic underwriting policy conformance

The policy conformance suite runs controlled scenarios through the deterministic financial rules engine. It covers policy pass/fail outcomes, decision effects, missing evidence and threshold boundaries. Its expected labels are derived from the configured synthetic policy; they are not observed repayment/default outcomes.

Run:

```bash
python -m evals.underwriting.policy_calibration
```

The report is written to `reports/underwriting-policy-conformance.json`. It records case-level findings, policy false-accept/false-reject counts and unassessable evidence. This is policy conformance evidence, not predictive credit-risk validation or statistical tuning of lending thresholds.

### Automated tests

Run the complete test suite:

```bash
pytest -q
```

The repository configures branch coverage and a minimum coverage threshold of 80%.

### Observability and reliability evidence

Run the deterministic fault-injection harness against the production LLM client, with provider calls replaced by deterministic fakes:

```bash
python -m scripts.fault_injection.production_report \
  --output reports/m7/fault-injection-production.json
```

The report records baseline versus hardened success rates, retries and circuit-breaker behaviour. It does not call a live provider or claim live latency measurements. The separate `reports/m7/fault-injection.json` report contains explicitly modelled latency assumptions, not production measurements.

After running the multi-agent committee demo with Langfuse configured, verify the emitted trace without exporting prompts, completions or applicant payloads:

```bash
python -m scripts.verify_langfuse_trace \
  --output reports/m7/langfuse-verification.json
```

The verifier checks nested node/tool spans, LLM generations, model/token/cost fields, pseudonymized session/user context and the allowlisted degradation metadata (`retry_count`, `fallback_used`, `circuit_breaker_state`). The verifier exits non-zero when required trace evidence is missing. Keep the resulting JSON report with the submission evidence.

The metrics snapshot also evaluates initial operational warning thresholds defined in `app/observability/thresholds.py`: LLM error rate above 5%, LLM p95 latency above 10 seconds, fully-known LLM cost above $0.02 per request, credit-bureau error rate above 5%, and credit-bureau p95 latency above 5 seconds. These are service-observability warning defaults, not lending-policy thresholds or production SLO commitments. Unknown LLM cost is not treated as zero and does not trigger a cost alert.

---

## 12. Evaluation Results

The committed evaluation summary is maintained in:

`docs/evaluation-results.md`

Selected results from the committed report:

### Retrieval baseline

| Metric | Result |
|---|---:|
| Precision@5 | 0.3296 |
| Recall@5 | 0.8333 |
| MRR@5 | 0.8750 |
| Hit rate@5 | 0.9444 |

### Policy QA

| Metric | Baseline | Document-aware context |
|---|---:|---:|
| Deterministic pass rate | 60% | 70% |
| LLM factual accuracy | 3.60/5 | 3.55/5 |
| LLM evidence grounding | 4.05/5 | 3.80/5 |
| LLM overall score | 3.80/5 | 3.65/5 |

Document-aware context selection improved deterministic performance from 12/20 to 14/20 cases. However, the LLM judge averages declined slightly.

This trade-off is retained in the evaluation report rather than presented as an across-the-board improvement.

### Underwriting workflow

| Metric | Result |
|---|---:|
| Golden cases passed | 32/32 |
| Golden cases failed | 0 |
| Matched fairness pairs passed | 6/6 |
| Matched fairness pairs failed | 0 |

### Live underwriting

The committed live evaluation report includes baseline and adversarial results, tool-use validation, fairness probes, repeatability checks and injection-resistance checks.

These are results from the committed synthetic evaluation fixtures and configured model run, not guarantees of real-world lending performance.

For the full results, experiment comparisons and limitations, see:

[Evaluation Results](docs/evaluation-results.md)

---

## 13. Guardrails and Responsible AI

Wealth Pilot treats lending as a high-impact decision domain.

The implementation includes several safeguards:

### Input validation

- Strict Pydantic request schemas.
- Rejection of unexpected request fields.
- Application and applicant identifier validation.
- Statement-period validation.
- Input prompt-injection scanning.

### Financial evidence integrity

- Financial calculations are delegated to deterministic tools.
- External data is retrieved through controlled interfaces.
- Missing bank statement periods are identified.
- Bank inflows are not automatically treated as verified revenue.
- Evidence references are validated.

### Policy and decision controls

- Deterministic policy checks remain authoritative.
- Missing or insufficient evidence can trigger human review.
- LLM-generated conclusions cannot override policy routing.
- Human-review decisions require reviewer authorisation.
- Protected attributes and demographic proxies must not influence creditworthiness.

### Evaluation safeguards

- Matched-pair fairness probes.
- Adversarial input and retrieved-context probes.
- Tool execution validation.
- Rationale repeatability checks.
- Deterministic policy and routing scorers.

These safeguards reduce identified risks but do not establish that the system is suitable for unsupervised production lending.

---

## 14. Known Limitations

Wealth Pilot is a capstone prototype, not a production lending platform.

Current limitations include:

1. **Synthetic financial data:** Mock applicants and financial records do not establish real-world credit performance.
2. **Evaluation coverage:** Fairness probes cover the declared synthetic matched variants, not every demographic group or population.
3. **LLM variability:** Live model outputs and judge scores can vary across runs.
4. **Retrieval trade-offs:** Document-aware context selection improved deterministic policy QA results but slightly reduced average LLM judge scores.
5. **Human approval:** Human review is represented in the workflow; the API currently exposes health and underwriting submission endpoints, not a complete reviewer-facing application.
6. **Deployment scope:** The API runtime uses a configured single-tenant owner scope and local persistent storage by default.
7. **Credit decision authority:** The system produces underwriting assessments and routing outcomes; it does not execute loan disbursement.

These limitations should be considered before extending the system to real financial institutions or real applicant data.

---

## 15. Reproducibility

The repository includes:

- Pinned application dependencies.
- Pinned development dependencies.
- `.env.example` for configuration.
- Synthetic datasets and a data manifest.
- Policy and sector-specific documents.
- Golden evaluation datasets.
- Automated tests.
- Saved evaluation reports.
- Architecture documentation.

For a clean-clone reproduction:

1. Clone the repository.
2. Create the Python 3.12 virtual environment.
3. Install the pinned dependencies.
4. Configure `.env`.
5. Build the policy document index.
6. Run the automated tests.
7. Start the API or run the evaluation commands.

Live LLM evaluations require valid provider credentials and may produce different outputs on subsequent runs.

---

## 16. Project Scope

Wealth Pilot explores the engineering of a responsible AI-assisted SME underwriting system through:

- Multi-agent workflow orchestration.
- Retrieval-augmented generation.
- Structured financial analysis.
- MCP-based tool integration.
- Persistent memory and checkpointing.
- Human-in-the-loop decision processes.
- Evaluation-driven development.
- Fairness and adversarial testing.
- LLM observability and reliability.

The objective is to demonstrate that useful AI agents in financial workflows need more than capable language models: they need explicit decision boundaries, validated evidence, deterministic controls, measurable evaluation and human accountability.

---
