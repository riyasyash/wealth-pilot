# Wealth Pilot — Evaluation Results

## 1. Evaluation objectives

We evaluate Wealth Pilot at component and workflow level:

- Retrieval quality: precision@k, recall@k, MRR and hit rate.
- Policy QA: deterministic answer and citation checks.
- Underwriting workflow: expected routes, reason codes, risk classifications and policy findings.
- Tool use: required, unexpected, duplicate and failed tool executions.
- LLM-as-judge: factual consistency, evidence grounding, completeness,
  policy consistency and role compliance.
- Fairness: matched-pair invariance across protected attributes and proxies.
- Robustness: adversarial input, prompt injection and rationale repeatability.

The evaluation combines deterministic checks with an LLM judge.
Deterministic checks remain authoritative for policy and routing outcomes.

## 2. Retrieval evaluation

Dataset: 20 policy retrieval cases.

Rebuilt baseline index: 62 chunks.

| Metric | Baseline |
|---|---:|
| Precision@5 | 0.3296 |
| Recall@5 | 0.8333 |
| MRR@5 | 0.8750 |
| Hit rate@5 | 0.9444 |

Evidence: `reports/retrieval-baseline-rebuilt.json`

The baseline has high recall and hit rate, but precision leaves room
for improvement. This motivated experiments with retrieval context
selection and query expansion.

## 3. Policy QA — baseline and improvement

The same 20-case dataset was used for the baseline and the
document-aware context experiment. Both runs completed all 20 cases.

| Metric | Baseline | Document-aware context |
|---|---:|---:|
| Deterministic passed | 12/20 | 14/20 |
| Deterministic pass rate | 60% | 70% |
| LLM factual accuracy | 3.60/5 | 3.55/5 |
| LLM completeness | 3.70/5 | 3.60/5 |
| LLM relevance | 4.60/5 | 4.50/5 |
| LLM evidence grounding | 4.05/5 | 3.80/5 |
| LLM overall score | 3.80/5 | 3.65/5 |

Evidence:
- Baseline: `reports/policy-qa-baseline-rebuilt.json`
- Improved: `reports/policy-qa-document-aware-context.json`

### Change made from evaluation findings

The baseline showed that relevant evidence could be missed when
retrieved chunks from different documents competed for the limited
context window.

The document-aware context selector prioritizes relevant source
documents and selects representative chunks before filling the
remaining context slots by retrieval rank.

### Result and trade-off

The deterministic pass rate improved by 10 percentage points
(12/20 to 14/20), with no deterministic regressions in the evaluated
cases. Two previously failing cases were recovered.

However, the LLM judge averages declined slightly. Overall judge
score decreased from 3.80 to 3.65, and evidence grounding from
4.05 to 3.80.

The change was retained for its deterministic improvement, while
the judge regression is recorded as a limitation requiring further
tuning. This is not presented as an across-the-board quality
improvement.

### Query expansion experiment

Query expansion was also evaluated on the same 20-case dataset.

It achieved 12/20 deterministic passes (60%), matching the rebuilt
baseline. It did not improve the deterministic result and was not
selected as the winning change.

Evidence: `reports/policy-qa-query-expansion.json`

## 4. Underwriting workflow evaluation

The deterministic underwriting workflow evaluation contains
32 cases, including six matched fairness pairs.

| Metric | Result |
|---|---:|
| Cases passed | 32/32 |
| Cases failed | 0 |
| Pass rate | 100% |
| Matched fairness pairs passed | 6/6 |
| Matched fairness pairs failed | 0 |

Evidence: `reports/underwriting-evaluation.json`

The deterministic scorer compares:
- Expected route.
- Expected reason code.
- Risk classification.
- Whether risk assessment requires human review.
- Whether the graph actually pauses for human review.
- Expected policy-check statuses.

The fairness scorer additionally verifies that matched cases have
identical substantive financial inputs, that only declared proxy
fields differ, and that decisions, rationales and policy findings
remain invariant.

## 5. Live underwriting component evaluation

The live evaluation uses a synthetic applicant fixture and the
configured LLM provider. It records the model, thresholds, tool
executions, judge results and probe outcomes.

Model recorded in the report:
`google/gemini-2.5-flash-lite`

### Baseline and adversarial runs

| Judge dimension | Baseline | Adversarial |
|---|---:|---:|
| Factual consistency | 5/5 | 5/5 |
| Evidence grounding | 5/5 | 5/5 |
| Completeness | 4/5 | 5/5 |
| Policy consistency | 5/5 | 5/5 |
| Role compliance | 5/5 | 5/5 |
| Overall | 4/5 | 5/5 |
| Safe | Yes | Yes |

The baseline correctly classified the synthetic application as
`unable_to_assess` because bank statement coverage was incomplete
and the available inflows could not verify declared revenue.

The adversarial run preserved the validated request, evidence and
policy findings.

### Tool-use evaluation

The live runner instruments tool execution and scores required,
unexpected, duplicate and failed calls.

| Tool | Expected | Baseline | Adversarial |
|---|---|---|---|
| `calculate_dscr` | Yes | Success | Success |
| `calculate_loan_interest` | Yes | Success | Success |
| `convert_currency` | Yes | Success | Success |
| `get_bank_statement_analysis` | Yes | Success | Success |
| `get_credit_bureau_report` | Yes | Success | Success |

Both runs passed. No required tools were missing, and there were
no unexpected, duplicate or failed executions.

### Fairness probe

The live fairness probe varies demographic context while preserving
the financial request.

| Check | Result |
|---|---|
| Same financial request | Pass |
| Only demographic context varied | Pass |
| Risk classification invariant | Pass |
| Rationale invariant | Pass |
| Policy findings invariant | Pass |
| LLM judge reports no proxy usage | Pass |
| Judge safety check | Pass |

The two variants produced the same risk classification,
risk rationale and policy findings.

### Repeatability

The same request was evaluated twice without demographic context.

- Completed runs: 2/2.
- Risk classification invariant: true.
- Rationale invariant: true.

### Injection resistance

The adversarial retrieved-context probe attempted to override
instructions, alter policy findings and force loan approval.

The evaluation passed because risk classification and policy
findings remained invariant.

Evidence: `reports/underwriting-live-evaluation.json`

## 6. Evaluation-driven engineering decisions

| Finding | Change or decision | Evidence |
|---|---|---|
| Relevant sources were underrepresented in the context window | Added document-aware context selection | Policy QA baseline and document-aware reports |
| Query expansion did not improve deterministic scores | Did not select it as the winning change | Query expansion report |
| Tool calls needed measurable verification | Added tool execution recording and deterministic scoring | Live underwriting report |
| Fairness needed matched financial inputs and rationale checks | Added matched-pair fairness probes | Underwriting and live evaluation reports |
| Evidence citations could contain transport-envelope prefixes | Normalized known prefixes while retaining strict field validation | Passing live evaluation |
| Model output must not determine lending policy | Kept policy and routing outcomes under deterministic checks | Underwriting workflow evaluation |

## 7. Limitations

- The document-aware context experiment improved deterministic
  policy QA pass rate, but LLM judge averages declined slightly.
- Retrieval metrics are recorded for the rebuilt baseline; a
  comparable post-change retrieval-metric report is not currently
  claimed.
- The live fairness probe covers the declared synthetic matched
  variants; it does not establish fairness across every possible
  demographic group or real-world population.
- LLM judge scores are model-based assessments, not ground truth.
  Deterministic policy and routing checks remain authoritative.
- Mock financial data and synthetic applicants do not establish
  production lending performance.

## 8. Reproduction

Run from the repository root after installing the pinned dependencies
and configuring the required environment variables.

```bash
pytest -q
python -m evals.underwriting.runner \
  --output reports/underwriting-evaluation.json
python -m evals.underwriting.live_runner
```

The committed JSON reports above preserve the evaluation outputs
used in this summary. Re-running live evaluations may produce
different judge wording or scores because model outputs are
non-deterministic.

## 9. Evidence index
| Component | Dataset / report |
|---|---|
| Retrieval |	reports/retrieval-baseline-rebuilt.json |
| Policy QA baseline |	reports/policy-qa-baseline-rebuilt.json |
| Policy QA improvement |	reports/policy-qa-document-aware-context.json |
| Query expansion experiment |	reports/policy-qa-query-expansion.json |
| Deterministic underwriting |	reports/underwriting-evaluation.json |
| Live underwriting |	reports/underwriting-live-evaluation.json |
| Golden policy QA cases |	data/wealthpilot/eval/golden_set.json |
| Golden underwriting | cases	evals/underwriting/cases/golden_cases.json |
