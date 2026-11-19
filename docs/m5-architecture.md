
# M5 — LangGraph Underwriting Architecture

## 1. Graph topology

The underwriting workflow is implemented as a LangGraph StateGraph.

```mermaid
flowchart TD
    START([START]) --> INTAKE[Intake]
    INTAKE --> DOC[Document Evidence / RAG]
    DOC --> RISK[Risk Scoring]
    RISK --> ROUTE[Deterministic Routing]

    ROUTE -->|decline| DECLINE[Declined]
    ROUTE -->|human_review| REVIEW[Human Review / interrupt]
    ROUTE -->|auto_approve| CANDIDATE[Auto Approval Candidate]

    DECLINE --> END1([END])
    REVIEW --> END2([END])
    CANDIDATE --> END3([END])
```

## 2. State management

`UnderwritingGraphState` is the typed state contract shared by graph nodes.

Reducers are selected according to the semantics of each field:

- `audit_events` uses `operator.add` to preserve events across nodes.
- Control and decision fields use overwrite semantics so downstream routing reads the latest result.

Nodes return partial state updates rather than mutating shared state.

## 3. Architectural patterns and rationale

### Workflow orchestration over autonomous agents

The underwriting process is primarily a deterministic business workflow with explicit stages, dependencies and approval boundaries.

A LangGraph StateGraph is appropriate because:

- Intake must complete before financial analysis.
- Document retrieval provides context to risk assessment.
- Risk assessment must complete before routing.
- Human approval is required for borderline or high-risk cases.
- Execution must survive process restarts.

An autonomous agent controlling the entire process would make regulatory and lending decisions harder to constrain and audit.

### Separation of decisions and routing

Business decisions are made inside nodes or deterministic domain services.

Conditional edges only select the next node using the routing result.

The router is a pure function and does not invoke an LLM. Deterministic underwriting rules remain in code; LLM-generated risk analysis is a review signal, never an approval authority.

### Durable checkpointing and human-in-the-loop

SQLite checkpointing persists graph state using `thread_id`.

The human-review node uses `interrupt()` to pause execution. The resume path uses `Command(resume=...)` after validating the decision and authorizing the reviewer.

Reviewer identity, authority, decision, reason and timestamp are recorded in the audit trail.

This keeps human approval inside the workflow rather than treating it as an external, disconnected step.

## 4. Deterministic routing decision tree

The routing function evaluates conditions in this order:

1. Any deterministic policy check has status `fail`:
   - Route to `decline`.
2. No policy checks are available:
   - Route to `human_review`.
3. Any policy check is `not_assessable`:
   - Route to `human_review`.
4. Any policy status is unsupported:
   - Route to `human_review`.
5. Evidence is incomplete:
   - Route to `human_review`.
6. Document RAG abstained:
   - Route to `human_review`.
7. Risk level is anything other than `low`:
   - Route to `human_review`.
8. The assessment explicitly requires human review:
   - Route to `human_review`.
9. Policy requires human sign-off:
   - Route to `human_review`.
10. Requested amount or auto-approval limit is unavailable:
    - Route to `human_review`.
11. Requested amount exceeds the auto-approval limit:
    - Route to `human_review`.
    - If it also exceeds the named-signatory threshold, mark named signatory required.
12. Otherwise:
    - Route to `auto_approve`.

The auto-approval route produces an `auto_approval_candidate` status. It does not perform loan disbursement or claim that a loan has actually been approved.

## 5. Bounded execution and termination

The graph is acyclic and contains no retry or agent loops.

All terminal paths connect explicitly to LangGraph `END`.

Graph execution and resumption use an explicit recursion limit of 20 as a safety boundary.

## 6. Integration with previous milestones

- M1: validated Pydantic intake objects.
- M2: existing underwriting tools and risk analysis.
- M3: memory-aware underwriting session service.
- M4: grounded document retrieval, citations and abstention handling.

The graph orchestrates these existing capabilities rather than reimplementing them.

