from datetime import datetime, timezone

from app.domain.models import (
    ExtractedFinancialSnapshot,
    ExtractionMetadata,
    IntakeResult,
    LoanApplication,
    IntakeChannel,
)
from app.domain.rag_models import (
    DocumentCitation,
    FinancialDocumentAnswer,
)
from app.domain.policy_models import RuleEvaluation
from app.domain.underwriting_models import RiskAnalysis


class CaseIntakeAdapter:
    """Returns the typed application and snapshot defined by a test case."""

    def __init__(self, case):
        self.case = case
        self.calls = []

    def extract(
        self,
        *,
        application_text,
        application_id,
        applicant_id,
        channel,
    ):
        self.calls.append(application_id)

        app = self.case.input.application

        loan_application = LoanApplication(
            application_id=application_id,
            applicant_id=applicant_id,
            business_name=app.business_name,
            sector=app.sector,
            requested_amount_inr=app.requested_amount_inr,
            requested_tenor_months=app.requested_tenor_months,
            purpose=app.purpose,
            location=app.location,
            channel=IntakeChannel(channel),
            received_at=datetime.now(timezone.utc),
        )

        snapshot = ExtractedFinancialSnapshot.model_validate(
            app.financial_snapshot.model_dump()
        )

        return IntakeResult(
            loan_application=loan_application,
            financial_snapshot=snapshot,
            raw_narrative=application_text,
            extraction_metadata=ExtractionMetadata(
                provider="evaluation",
                model="deterministic",
                attempts=1,
            ),
        )


class CaseDocumentRAGAdapter:
    """Provides deterministic grounded or abstained retrieval responses."""

    def __init__(self, *, abstained=False):
        self.abstained = abstained
        self.calls = []

    def answer(self, query):
        self.calls.append(query)

        citations = []

        if not self.abstained:
            citations = [
                DocumentCitation(
                    chunk_id="eval-chunk-001",
                    source_id="eval-source-001",
                    document_id="eval-policy-001",
                    document_title="Evaluation Underwriting Policy",
                    chunk_index=0,
                    source_path="eval/policy.md",
                    page_number=1,
                )
            ]

        return FinancialDocumentAnswer(
            answer=(
                "No supporting policy evidence was retrieved."
                if self.abstained
                else "Evaluation policy evidence retrieved."
            ),
            abstained=self.abstained,
            citations=citations,
        )


class CaseUnderwritingSessionAdapter:
    """Returns repeatable risk and policy outcomes for graph evaluation."""

    def __init__(self, case):
        self.case = case
        self.calls = []

    def analyze(
        self,
        request,
        *,
        owner_id,
        thread_id,
        retrieved_policy_context=None,
    ):
        self.calls.append(
            {
                "request": request,
                "owner_id": owner_id,
                "thread_id": thread_id,
            }
        )

        signals = self.case.signals

        policy_checks = [
            RuleEvaluation(
                rule_id=f"EVAL_POLICY_{index + 1}",
                status=status,
                observed_value="evaluation",
                threshold="evaluation",
                source="deterministic-evaluation",
                explanation=f"Deterministic evaluation result: {status}",
            )
            for index, status in enumerate(signals.policy_statuses)
        ]

        return RiskAnalysis(
            risk_level=signals.risk_level,
            summary="Deterministic evaluation risk assessment.",
            key_risks=[],
            mitigants=[],
            missing_information=signals.missing_information,
            evidence=[],
            limitations=["Deterministic evaluation adapter."],
            policy_checks=policy_checks,
        )
