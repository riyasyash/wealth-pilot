from pathlib import Path

import pytest

from app.domain.external_data_models import (
    CreditBureauLookupInput,
    CreditBureauReport,
)
from app.tools.external_data import ExternalDataToolError
from app.services.credit_bureau import (
    CreditBureauProvider,
    CreditBureauService,
)


def valid_report(provider_id="primary"):
    return CreditBureauReport(
        applicant_id="ASH-A-00000",
        bureau_score=750,
        enquiries_last_6m=1,
        active_trade_lines=3,
        dpd_30_last_12m=0,
        dpd_90_ever=False,
        written_off_amount_inr=0,
        report_pulled_on="2026-07-01",
        provider_id=provider_id,
    )


def unavailable():
    raise ExternalDataToolError(
        "DATA_SOURCE_UNAVAILABLE",
        "Provider unavailable.",
    )


def test_primary_success_does_not_use_fallback():
    primary = CreditBureauProvider(
        provider_id="primary",
        dataset_path=Path("primary.csv"),
        lookup=lambda *args, **kwargs: valid_report("primary"),
    )

    secondary = CreditBureauProvider(
        provider_id="secondary",
        dataset_path=Path("secondary.csv"),
        lookup=lambda *args, **kwargs: pytest.fail("Secondary must not be called"),
    )

    service = CreditBureauService(primary, secondary)

    result = service.get_report(CreditBureauLookupInput(applicant_id="ASH-A-00000"))

    assert result.provider_id == "primary"
    assert result.fallback_used is False
    assert result.retrieval_attempts == 1


def test_primary_retries_transient_failure_then_succeeds():
    calls = {"count": 0}

    def primary_lookup(*args, **kwargs):
        calls["count"] += 1

        if calls["count"] < 3:
            unavailable()

        return valid_report("primary")

    primary = CreditBureauProvider(
        provider_id="primary",
        dataset_path=Path("primary.csv"),
        lookup=primary_lookup,
    )

    secondary = CreditBureauProvider(
        provider_id="secondary",
        dataset_path=Path("secondary.csv"),
        lookup=lambda *args, **kwargs: pytest.fail("Secondary must not be called"),
    )

    service = CreditBureauService(
        primary,
        secondary,
        sleep=lambda _: None,
        jitter=lambda low, high: 0,
    )

    result = service.get_report(CreditBureauLookupInput(applicant_id="ASH-A-00000"))

    assert calls["count"] == 3
    assert result.provider_id == "primary"
    assert result.retrieval_attempts == 3


def test_secondary_is_used_after_primary_outage():
    primary = CreditBureauProvider(
        provider_id="primary",
        dataset_path=Path("primary.csv"),
        lookup=lambda *args, **kwargs: unavailable(),
    )

    secondary = CreditBureauProvider(
        provider_id="secondary",
        dataset_path=Path("secondary.csv"),
        lookup=lambda *args, **kwargs: valid_report("secondary"),
    )

    service = CreditBureauService(
        primary,
        secondary,
        sleep=lambda _: None,
        jitter=lambda low, high: 0,
    )

    result = service.get_report(CreditBureauLookupInput(applicant_id="ASH-A-00000"))

    assert result.provider_id == "secondary"
    assert result.fallback_used is True
    assert result.retrieval_attempts == 4


def test_permanent_data_error_is_not_retried_or_hidden():
    def invalid_lookup(*args, **kwargs):
        raise ExternalDataToolError(
            "INVALID_DATA_SOURCE",
            "Invalid provider data.",
        )

    primary = CreditBureauProvider(
        provider_id="primary",
        dataset_path=Path("primary.csv"),
        lookup=invalid_lookup,
    )

    secondary = CreditBureauProvider(
        provider_id="secondary",
        dataset_path=Path("secondary.csv"),
        lookup=lambda *args, **kwargs: pytest.fail(
            "Invalid primary data must not be silently bypassed"
        ),
    )

    service = CreditBureauService(primary, secondary)

    with pytest.raises(ExternalDataToolError) as exc:
        service.get_report(CreditBureauLookupInput(applicant_id="ASH-A-00000"))

    assert exc.value.code == "INVALID_DATA_SOURCE"


def test_both_providers_unavailable_returns_explicit_error():
    primary = CreditBureauProvider(
        provider_id="primary",
        dataset_path=Path("primary.csv"),
        lookup=lambda *args, **kwargs: unavailable(),
    )

    secondary = CreditBureauProvider(
        provider_id="secondary",
        dataset_path=Path("secondary.csv"),
        lookup=lambda *args, **kwargs: unavailable(),
    )

    service = CreditBureauService(
        primary,
        secondary,
        sleep=lambda _: None,
        jitter=lambda low, high: 0,
    )

    with pytest.raises(ExternalDataToolError) as exc:
        service.get_report(CreditBureauLookupInput(applicant_id="ASH-A-00000"))

    assert exc.value.code == "BUREAU_PROVIDERS_UNAVAILABLE"
