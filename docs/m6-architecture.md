
# M6 — Multi-Agent Underwriting Committee and MCP Architecture

## 1. Overview

Wealth Pilot uses a supervisor-controlled multi-agent architecture to support SME loan underwriting.

The committee separates financial analysis, independent risk review, compliance review and evidence-integrity checking into specialised responsibilities. A deterministic LangGraph workflow coordinates these responsibilities, controls revision attempts and decides when an application must enter human review.

The agents provide analysis and challenge findings. They do not have authority to approve, reject or disburse loans. Deterministic underwriting policies and the authorised human-review process remain authoritative.

The implementation reuses the existing M1–M5 capabilities:
- M1: typed application intake and financial snapshot.
- M2: financial tools, external financial evidence and underwriting analysis.
- M3: memory-aware underwriting session.
- M4: retrieved financial and policy-document context.
- M5: LangGraph orchestration, durable checkpointing and human review.

## 2. Why multiple specialised agents?

A single general-purpose agent would combine several responsibilities with different objectives:

- Producing an evidence-backed financial assessment.
- Independently challenging the assessment and its assumptions.
- Reviewing compliance and fair-lending concerns.
- Checking whether the committee's conclusions are supported by validated evidence.

Combining these responsibilities would make it harder to distinguish analysis from independent review. It would also make tool access and responsibility boundaries less explicit.

The committee therefore uses four specialised roles:

| Agent | Responsibility | Tool access |
|---|---|---|
| Financial Analyst | Analyse the SME application, retrieve financial evidence and produce a typed risk assessment | Allowlisted underwriting tools |
| Risk Reviewer | Independently challenge financial assumptions, calculations and risk findings | No tools |
| Compliance Reviewer | Review policy context, fair-lending concerns and compliance findings | No tools |
| Committee Critic | Assess the consistency and evidence integrity of the committee's findings, then accept, request revision or escalate | No tools |

The separation is intentional:
- The Analyst gathers evidence and produces the initial assessment.
- The Risk Reviewer challenges the financial reasoning rather than repeating the Analyst's work.
- The Compliance Reviewer focuses on policy and fair-lending requirements.
- The Critic checks whether the combined assessment is sufficiently supported and identifies issues requiring correction or human attention.

The deterministic application workflow, rather than an autonomous LLM supervisor, controls execution and routing.

## 3. LangGraph topology

The committee is implemented as part of the existing underwriting `StateGraph`.

```mermaid
flowchart TD
    START([START]) --> INTAKE[Intake]
    INTAKE --> DOC[Document Evidence / RAG]
    DOC --> ANALYST[Financial Analyst]

    ANALYST --> ENTRY{Committee eligible?}
    ENTRY -->|No| ROUTE[Deterministic Policy Router]
    ENTRY -->|Yes| RISK[Risk Reviewer]

    RISK --> COMPLIANCE[Compliance Reviewer]
    COMPLIANCE --> CRITIC[Committee Critic]

    CRITIC -->|Accept| ROUTE
    CRITIC -->|Revise Analyst| REVISION[Analyst Revision]
    REVISION --> RISK
    CRITIC -->|Escalate / Revision limit| ESCALATE[Committee Escalation]
    ESCALATE --> ROUTE

    ROUTE -->|Decline| DECLINED[Declined]
    ROUTE -->|Human review| HITL[Human Review / interrupt]
    ROUTE -->|Auto-approval eligible| CANDIDATE[Auto-approval Candidate]

    DECLINED --> END([END])
    HITL --> END
    CANDIDATE --> END
```

### Execution sequence

1. Intake validates the application and extracts a typed financial snapshot.
2. Document Evidence retrieves relevant financial and policy context.
3. The Financial Analyst performs underwriting analysis using the existing underwriting session and tool registry.
4. The committee-entry function checks whether the application has a valid underwriting assessment and application-generated evidence-sufficiency result.
5. The Risk Reviewer independently challenges the financial assessment.
6. The Compliance Reviewer checks the assessment against retrieved policy context and the fair-lending standard.
7. The Committee Critic reviews the Analyst assessment, independent reviews and validated evidence manifest.
8. A deterministic routing function resolves the Critic's validated verdict into one of three legal routes:
   - Continue to deterministic underwriting routing.
   - Request a bounded Analyst revision and repeat the review cycle.
   - Escalate to the existing human-review route.
9. The existing policy router determines the application's terminal path.

Incomplete financial snapshots or assessments without the required evidence-sufficiency result bypass the committee and follow the existing human-review safeguards.

## 4. Agent boundaries and state ownership

Agent responsibilities are enforced through dependency injection, scoped method inputs and the allowlisted tool registry.

### Financial Analyst

The Analyst is the only committee agent with access to underwriting tools.

Its tool registry exposes an explicit set of capabilities:
- DSCR calculation.
- Loan interest and EMI calculation.
- Reference currency conversion.
- Credit-bureau report retrieval.
- Bank-statement analysis.

The tool registry validates arguments against typed input models and resolves tool names through an allowlist. It does not execute model-generated code or dynamically resolve arbitrary functions.

In the production committee composition, credit-bureau and bank-statement retrieval are routed through the MCP gateway. The deterministic financial calculation tools remain application-owned tools.

The Analyst produces the typed `RiskAnalysis` and associated evidence.

### Risk Reviewer

The Risk Reviewer receives:
- The validated financial snapshot.
- The Analyst's `RiskAnalysis`, including its deterministic policy findings and evidence.

It has no tool registry and cannot retrieve additional financial data or change deterministic policy results.

It produces a typed `RiskReview`.

### Compliance Reviewer

The Compliance Reviewer receives:
- The Analyst's `RiskAnalysis`.
- Retrieved policy context, when available.
- The fair-lending standard loaded from the MCP resource during application composition.

It has no financial-system tools and cannot modify the Analyst's deterministic policy results.

It produces a typed `ComplianceReview`.

### Committee Critic

The Critic receives:
- The Analyst's `RiskAnalysis`.
- The `RiskReview`.
- The `ComplianceReview`.
- The validated evidence manifest.

It has no tools and cannot independently retrieve or modify source evidence.

Its response is parsed into the typed `CommitteeCritique`. Application code then performs deterministic evidence-integrity checks and resolves the verdict through the committee routing policy.

### State ownership

Graph nodes return partial state updates rather than mutating shared state.

The principal ownership boundaries are:

| Node | Principal state outputs |
|---|---|
| Financial Analyst / Analyst Revision | `risk_analysis`, `committee_evidence_manifest`, underwriting risk and policy fields |
| Risk Reviewer | `risk_review` |
| Compliance Reviewer | `compliance_review` |
| Committee Critic | `committee_critique`, `committee_routing_decision`, `committee_assessment`, revision configuration |
| Human Review | `human_review_decision`, `terminal_status` |

The graph state is typed through `UnderwritingGraphState`. Audit events accumulate, while control and decision fields use overwrite semantics so downstream nodes read the latest result.

## 5. Supervisor control and bounded revisions

The committee uses deterministic supervisor control.

The Critic's response is validated as a `CommitteeCritique` before the application resolves its route. Raw model output does not directly control a graph edge.

The routing policy is implemented in `app/graphs/committee_routing.py`.

Legal routes:

| Critic verdict | Application route |
|---|---|
| `accept` | `continue` |
| `revise_analyst` | `revise_analyst`, if revision budget remains |
| `revise_analyst` | `human_review`, if the revision limit is reached |
| `escalate` | `human_review` |

The revision counter is maintained in graph state. A revision triggers a fresh Analyst execution, followed by a complete Risk Reviewer, Compliance Reviewer and Critic cycle.

The revised Analyst output replaces the previous evidence manifest. Evidence from the previous execution is not silently merged with the new execution.

The maximum revision count is configurable when composing the graph. The production committee composition currently defaults to one revision. The graph also uses an explicit recursion limit as an execution safety boundary.

Agent failures do not silently continue to underwriting routing. Reviewer, Critic or Analyst-revision failures fail the workflow rather than treating missing review as approval.

## 6. MCP integration

Wealth Pilot exposes its financial-system capabilities through a dedicated MCP server:

`app/mcp/wealthpilot_server.py`

The server exposes two typed tools:

| MCP tool | Purpose |
|---|---|
| `get_credit_bureau_report` | Retrieve mock credit-bureau evidence for an applicant |
| `get_bank_statement_analysis` | Retrieve bank-statement records and statement coverage information |

Both tools validate their inputs and return structured success or error responses. They retrieve evidence only; neither tool makes a lending decision.

### MCP client flow

The production application composition in `app/bootstrap.py` creates an `MCPClient`, wraps it in `MCPGateway`, and injects the gateway-backed `ToolRegistry` into the Financial Analyst.

The runtime flow is:

```mermaid
flowchart LR
    ANALYST[Financial Analyst]
    REGISTRY[Tool Registry]
    GATEWAY[MCP Gateway]
    CLIENT[MCP Client]
    SERVER[Wealth Pilot MCP Server]
    DATA[Financial Evidence Tools]

    ANALYST --> REGISTRY
    REGISTRY --> GATEWAY
    GATEWAY --> CLIENT
    CLIENT -->|stdio JSON-RPC| SERVER
    SERVER --> DATA
```

The MCP client maintains the server session for the lifetime of the composed graph. The Analyst's bureau and bank-statement calls therefore use the MCP client/server boundary during an actual underwriting run, rather than importing those domain functions directly in the production committee composition.

### MCP resource

The server exposes:

`wealthpilot://policies/fair-lending`

This read-only resource provides the Fair Lending and Non-Discrimination Standard.

The application reads the resource through `MCPClient.read_resource`, via `MCPGateway.get_fair_lending_policy`, during committee graph composition. The resulting policy content is injected into the Compliance Reviewer.

### MCP prompt

The server also exposes the `committee_review_prompt` prompt template.

The application retrieves it through the MCP client and gateway during graph composition, then injects it into the Committee Critic.

This keeps committee review guidance available through the MCP interface rather than embedding the only copy in the Critic's application code.

## 7. Human review and durable execution

The committee reuses the existing M5 human-review mechanism.

When the Critic escalates or the revision budget is exhausted, the committee escalation node sets the human-review requirement and sends execution through the existing deterministic policy router.

The human-review node uses LangGraph `interrupt()` to pause execution. The reviewer decision is resumed using the existing `Command(resume=...)` path.

The resume flow validates:
- The original thread identifier.
- The human decision and its reason.
- The authenticated reviewer.
- The reviewer's authority for the requested decision.

The production committee graph uses SQLite checkpointing through `SqliteSaver`. The checkpoint is associated with the workflow's `thread_id`, allowing the graph to retain its state while waiting for human review.

Human approval remains an explicit, authorised workflow action. Neither the Analyst nor any committee reviewer can substitute its own verdict for that action.

## 8. Evidence integrity and failure handling

The committee Critic is not the sole enforcement mechanism for evidence integrity.

Application code compares cited evidence against the validated evidence manifest produced by the Analyst's tool executions. Evidence references that do not match the validated manifest are treated as integrity issues.

The Critic's review is also checked against deterministic conditions, including compliance and risk-review outcomes.

The intended behaviour is:
- Fabricated or altered evidence references must not be accepted as validated evidence.
- An unsupported or incorrect financial figure must be returned for correction when it can be compared with authoritative evidence.
- An unresolved compliance or risk concern must not be treated as an accepted committee assessment.
- An unavailable reviewer or failed revision must not silently advance to a successful underwriting outcome.
- Escalation must use the existing human-review workflow.

The LLM contributes interpretation and review. Deterministic application code enforces evidence validation, route legality, revision limits and approval authority.

## 9. Verification and test evidence

The implementation is covered by focused tests:

| Test area | Test coverage |
|---|---|
| Committee acceptance | Acceptance continues to deterministic underwriting routing |
| Analyst revision | A revision invokes the Analyst and repeats the full committee cycle |
| Revision limit | The workflow escalates without an extra Analyst call |
| Critic escalation | Escalation enters the existing human-review interrupt |
| Human resume | Committee escalation resumes without re-running upstream nodes |
| Agent failures | Risk Reviewer, Compliance Reviewer and Critic failures fail closed |
| MCP server | Tools, resource and prompt are discoverable and callable through an MCP session |
| MCP gateway | MCP responses are converted into typed domain results and failures are surfaced |
| Checkpointing | Existing underwriting workflow tests exercise SQLite persistence and cross-process human-review resume |

The committee graph tests exercise both in-process pause/resume and SQLite-backed cross-process pause/resume. The cross-process test restarts the Python process, reconstructs the committee graph with fresh dependencies, resumes the persisted execution and verifies that completed upstream and committee nodes are not re-executed.

## 10. Limitations and authority boundaries

- Financial evidence sources in this capstone are mock systems, not live credit-bureau or banking integrations.
- Applicant-provided financial documents are not automatically authenticated merely because they are processed by the workflow.
- The committee produces underwriting analysis and review findings, not a legally binding lending decision.
- The deterministic policy router and authorised human-review process remain authoritative.
- The system must not use protected attributes or demographic proxies to determine creditworthiness.
- The auto-approval route represents an eligibility candidate; it does not perform loan disbursement or claim that funds have been issued.
