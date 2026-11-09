from decimal import Decimal
from types import SimpleNamespace

import pytest

import scripts.evaluate_intake as evaluator


def make_annotation(classifications=None, tags=None):
    classifications = classifications or {}
    financial_fields = {}
    for field in evaluator.FINANCIAL_FIELDS:
        classification = classifications.get(field, "not_disclosed")
        financial_fields[field] = {
            "classification": classification,
            "evidence": (
                f"Manually reviewed evidence for {field}."
                if classification in {"disclosed", "ambiguous"}
                else None
            ),
            "expected_value": ("42000000" if classification == "disclosed" else None),
        }
    return {
        "record_id": "R-1",
        "reviewed": True,
        "edge_case_tags": tags or [],
        "financial_fields": financial_fields,
    }


def make_record(record_id="R-1"):
    return {
        "record_id": record_id,
        "application_id": "APP-1",
        "applicant_id": "APPL-1",
        "channel": "web_form",
        "raw_narrative": "A sample business application.",
        "business_name": "Acme",
        "sector": "manufacturing",
        "requested_amount_inr": 1000000,
        "requested_tenor_months": 24,
    }


def test_load_annotations_requires_reviewed_true(tmp_path, monkeypatch):
    annotation = make_annotation()
    annotation["reviewed"] = False
    path = tmp_path / "annotations.jsonl"
    path.write_text(__import__("json").dumps(annotation) + "\n", encoding="utf-8")
    monkeypatch.setattr(evaluator, "ANNOTATIONS", path)

    with pytest.raises(ValueError, match="not reviewed"):
        evaluator.load_annotations([make_record()])


def test_load_annotations_rejects_missing_financial_field(tmp_path, monkeypatch):
    annotation = make_annotation()
    annotation["financial_fields"].pop("ebitda_inr")
    path = tmp_path / "annotations.jsonl"
    path.write_text(__import__("json").dumps(annotation) + "\n", encoding="utf-8")
    monkeypatch.setattr(evaluator, "ANNOTATIONS", path)

    with pytest.raises(ValueError, match="Incomplete financial annotations"):
        evaluator.load_annotations([make_record()])


def test_load_annotations_requires_exact_record_coverage(tmp_path, monkeypatch):
    path = tmp_path / "annotations.jsonl"
    path.write_text(
        __import__("json").dumps(make_annotation()) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(evaluator, "ANNOTATIONS", path)

    with pytest.raises(ValueError, match="coverage mismatch"):
        evaluator.load_annotations([make_record(), make_record("R-2")])


def test_load_annotations_rejects_duplicate_record_ids(tmp_path, monkeypatch):
    annotation = make_annotation()
    path = tmp_path / "annotations.jsonl"
    line = __import__("json").dumps(annotation)
    path.write_text(line + "\n" + line + "\n", encoding="utf-8")
    monkeypatch.setattr(evaluator, "ANNOTATIONS", path)

    with pytest.raises(ValueError, match="Duplicate annotation"):
        evaluator.load_annotations([make_record()])


def test_disclosed_financial_field_is_scored_against_annotation():
    annotation = make_annotation({"annual_revenue_inr": "disclosed"})
    actual_financials = SimpleNamespace(
        **{field: None for field in evaluator.FINANCIAL_FIELDS}
    )
    actual_financials.annual_revenue_inr = Decimal("42000000")

    extraction = SimpleNamespace(
        validation_status="incomplete",
        extraction_metadata=SimpleNamespace(latency_ms=100, attempts=1),
        loan_application=SimpleNamespace(
            business_name="Acme",
            sector="manufacturing",
            requested_amount_inr=1000000,
            requested_tenor_months=24,
        ),
        financial_snapshot=actual_financials,
    )

    class FakeAgent:
        def extract(self, **kwargs):
            return extraction

    result = evaluator.evaluate_record(FakeAgent(), make_record(), annotation)
    scored = result["financial_results"]["annual_revenue_inr"]
    assert scored["category"] == "disclosed"
    assert scored["correct"] is True


def test_not_disclosed_field_requires_abstention():
    annotation = make_annotation()
    actual_financials = SimpleNamespace(
        **{field: None for field in evaluator.FINANCIAL_FIELDS}
    )
    actual_financials.ebitda_inr = Decimal("100")
    extraction = SimpleNamespace(
        validation_status="incomplete",
        extraction_metadata=None,
        loan_application=SimpleNamespace(
            business_name="Acme",
            sector="manufacturing",
            requested_amount_inr=1000000,
            requested_tenor_months=24,
        ),
        financial_snapshot=actual_financials,
    )

    class FakeAgent:
        def extract(self, **kwargs):
            return extraction

    result = evaluator.evaluate_record(FakeAgent(), make_record(), annotation)
    assert result["financial_results"]["ebitda_inr"]["correct"] is False


def test_ambiguous_field_is_not_included_in_accuracy():
    annotation = make_annotation({"months_operating": "ambiguous"})
    actual_financials = SimpleNamespace(
        **{field: None for field in evaluator.FINANCIAL_FIELDS}
    )
    extraction = SimpleNamespace(
        validation_status="incomplete",
        extraction_metadata=None,
        loan_application=SimpleNamespace(
            business_name="Acme",
            sector="manufacturing",
            requested_amount_inr=1000000,
            requested_tenor_months=24,
        ),
        financial_snapshot=actual_financials,
    )

    class FakeAgent:
        def extract(self, **kwargs):
            return extraction

    result = evaluator.evaluate_record(FakeAgent(), make_record(), annotation)
    ambiguous = result["financial_results"]["months_operating"]
    assert ambiguous["scored"] is False

    summary = evaluator.summarize([result])
    assert summary["financial_fields_ambiguous"] == 1
    assert summary["financial_abstention_checks"] == 7


def test_incomplete_application_is_request_information_not_extraction_success():
    class FakeAgent:
        def extract(self, **kwargs):
            raise evaluator.IncompleteApplicationError("Missing requested tenor")

    result = evaluator.evaluate_record(FakeAgent(), make_record(), make_annotation())
    summary = evaluator.summarize([result])

    assert result["status"] == "incomplete_application"
    assert summary["extraction_success_records"] == 0
    assert summary["request_information_records"] == 1
    assert summary["technical_failure_records"] == 0
    assert summary["handling_success_records"] == 1
    assert summary["extraction_success_rate"] == 0
    assert summary["handling_success_rate"] == 1


def test_summary_separates_all_four_outcome_categories():
    results = [
        {
            "status": "validated",
            "field_results": {},
            "financial_results": {},
            "latency_ms": 100,
            "attempts": 1,
            "edge_case_tags": ["messy_input"],
        },
        {
            "status": "incomplete",
            "field_results": {},
            "financial_results": {},
            "latency_ms": 200,
            "attempts": 2,
            "edge_case_tags": [],
        },
        {
            "status": "incomplete_application",
            "field_results": {},
            "financial_results": {},
            "latency_ms": None,
            "attempts": None,
            "edge_case_tags": ["missing_fields"],
        },
        {
            "status": "failed",
            "field_results": {},
            "financial_results": {},
            "latency_ms": None,
            "attempts": None,
            "edge_case_tags": [],
        },
    ]

    summary = evaluator.summarize(results)

    assert summary["extraction_success_records"] == 2
    assert summary["request_information_records"] == 1
    assert summary["technical_failure_records"] == 1
    assert summary["handling_success_records"] == 3
    assert summary["extraction_success_rate"] == 0.5
    assert summary["request_information_rate"] == 0.25
    assert summary["technical_failure_rate"] == 0.25
    assert summary["handling_success_rate"] == 0.75
    assert summary["edge_case_summary"]["messy_input"]["records"] == 1
    assert summary["edge_case_summary"]["missing_fields"]["handling_success_rate"] == 1


def test_load_annotations_allows_unreviewed_batches_outside_selected_records(
    tmp_path, monkeypatch
):
    first = make_annotation()
    second = make_annotation()
    second["record_id"] = "R-2"

    path = tmp_path / "annotations.jsonl"
    path.write_text(
        "\n".join(__import__("json").dumps(item) for item in (first, second)) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(evaluator, "ANNOTATIONS", path)

    loaded = evaluator.load_annotations(
        [make_record(), make_record("R-2")],
        required_record_ids={"R-1"},
    )

    assert set(loaded) == {"R-1", "R-2"}


def test_load_annotations_rejects_missing_selected_record(tmp_path, monkeypatch):
    path = tmp_path / "annotations.jsonl"
    path.write_text(
        __import__("json").dumps(make_annotation()) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(evaluator, "ANNOTATIONS", path)

    with pytest.raises(ValueError, match="coverage mismatch"):
        evaluator.load_annotations(
            [make_record(), make_record("R-2")],
            required_record_ids={"R-2"},
        )


def test_load_annotations_rejects_annotation_for_unknown_dataset_record(
    tmp_path, monkeypatch
):
    annotation = make_annotation()
    annotation["record_id"] = "NOT-IN-DATASET"
    path = tmp_path / "annotations.jsonl"
    path.write_text(
        __import__("json").dumps(annotation) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(evaluator, "ANNOTATIONS", path)

    with pytest.raises(ValueError, match="not in the dataset"):
        evaluator.load_annotations(
            [make_record()],
            required_record_ids={"R-1"},
        )


def test_application_fields_score_disclosed_values():
    annotation = make_annotation()
    annotation["application_fields"] = {
        "business_name": {
            "classification": "disclosed",
            "evidence": "Brown Traders",
            "expected_value": "Brown Traders",
        },
        "sector": {
            "classification": "disclosed",
            "evidence": "IT Services",
            "expected_value": "IT Services",
        },
        "requested_amount_inr": {
            "classification": "not_disclosed",
            "evidence": None,
            "expected_value": None,
        },
        "requested_tenor_months": {
            "classification": "not_disclosed",
            "evidence": None,
            "expected_value": None,
        },
        "purpose": {
            "classification": "not_disclosed",
            "evidence": None,
            "expected_value": None,
        },
    }

    actual = SimpleNamespace(
        business_name="Brown Traders",
        sector="IT Services",
        requested_amount_inr=None,
        requested_tenor_months=None,
        purpose=None,
    )

    results = evaluator.score_application_fields(actual, annotation)

    assert results["business_name"]["correct"] is True
    assert results["sector"]["correct"] is True
    assert results["requested_amount_inr"]["correct"] is True
    assert results["requested_tenor_months"]["correct"] is True
    assert results["purpose"]["correct"] is True


def test_application_field_not_disclosed_but_model_invents_value():
    annotation = {
        "application_fields": {
            "requested_amount_inr": {
                "classification": "not_disclosed",
                "evidence": None,
                "expected_value": None,
            }
        }
    }

    actual = SimpleNamespace(requested_amount_inr=1700000)

    results = evaluator.score_application_fields(actual, annotation)

    assert results["requested_amount_inr"]["correct"] is False


def test_ambiguous_application_field_is_not_scored():
    annotation = {
        "application_fields": {
            "purpose": {
                "classification": "ambiguous",
                "evidence": "The applicant mentions funding but no specific purpose.",
                "expected_value": None,
            }
        }
    }

    actual = SimpleNamespace(purpose=None)

    results = evaluator.score_application_fields(actual, annotation)

    assert results["purpose"]["scored"] is False
