import pytest

from scripts.evaluate_intake import classify_financial_evidence


@pytest.mark.parametrize(
    "narrative",
    [
        "We have been supplying components for over eighteen years.",
        "Our business has operated for 18 years.",
        "We have been manufacturing parts for 20 years.",
    ],
)
def test_approximate_business_duration_is_ambiguous(narrative):
    assert (
        classify_financial_evidence(
            narrative,
            "months_operating",
            220,
        )
        == "ambiguous"
    )


@pytest.mark.parametrize(
    "narrative, value, expected",
    [
        ("We have 69 months of operations.", 69, "disclosed"),
        ("We have been manufacturing for 50 months.", 50, "disclosed"),
        ("We have been operating for 6 months.", 6, "disclosed"),
        ("Our business is based in Kanpur.", 69, "not_disclosed"),
    ],
)
def test_numeric_business_duration(narrative, value, expected):
    assert classify_financial_evidence(
        narrative, "months_operating", value
    ) == expected


@pytest.mark.parametrize(
    "narrative, value",
    [
        ("We are into Pharma Packaging for the past 110 months.", 110),
        ("We are engaged in Retail Trade for 156 months now.", 156),
        ("We are in the textiles trade for past 197 months.", 197),
        ("We are in textiles for 52 months.", 52),
        ("We have been running this establishment for 200 months.", 200),
        ("We have been doing business for 184 months.", 184),
        ("I started Williams Works in Indore 12 months ago.", 12),
        ("We have been operational for 92 months.", 92),
    ],
)
def test_explicit_business_duration_is_disclosed(narrative, value):
    assert classify_financial_evidence(
        narrative,
        "months_operating",
        value,
    ) == "disclosed"


def test_loan_tenor_is_not_business_duration():
    narrative = (
        "We require a term loan of 500000 INR over 60 months."
    )

    assert classify_financial_evidence(
        narrative,
        "months_operating",
        60,
    ) == "not_disclosed"


def test_approximate_years_remain_ambiguous():
    narrative = (
        "We have been supplying auto components "
        "for over eighteen years."
    )

    assert classify_financial_evidence(
        narrative,
        "months_operating",
        220,
    ) == "ambiguous"

def test_retail_trade_volume_is_revenue_evidence():
    narrative = (
        "Our retail trade volume touches 42,000,000 INR annually."
    )

    assert classify_financial_evidence(
        narrative,
        "annual_revenue_inr",
        42000000,
    ) == "disclosed"