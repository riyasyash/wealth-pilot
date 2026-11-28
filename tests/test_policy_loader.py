from decimal import Decimal

from pydantic import ValidationError
import pytest

from app.domain.models import Sector
from app.domain.policy_models import PolicyLimits
from app.policies.loader import (
    PolicyDataError,
    load_policy_bundle,
    load_policy_limits,
    load_sector_policies,
)


def test_load_policy_limits_from_repository_dataset():
    limits = load_policy_limits()

    assert limits.min_dscr == Decimal("1.25")
    assert limits.min_months_operating == 24
    assert limits.min_active_trade_lines == 1
    assert limits.max_leverage == Decimal("6.0")
    assert limits.min_current_ratio == Decimal("1.1")
    assert limits.min_bureau_score == 450
    assert limits.write_off_limit_inr == Decimal("500000")
    assert limits.assessment_rate_pct == Decimal("14.0")
    assert limits.auto_approve_limit_inr == Decimal("1000000")
    assert limits.signatory_threshold_inr == Decimal("5000000")
    assert limits.dscr_hard_decline_below == Decimal("1.00")


def test_load_sector_policies_from_repository_dataset():
    policies = load_sector_policies()

    assert len(policies) == len(Sector)

    logistics = policies[Sector.LOGISTICS]
    assert logistics.dscr_floor == Decimal("1.4")
    assert logistics.max_exposure_pct == Decimal("10.0")
    assert logistics.current_exposure_pct == Decimal("10.0")
    assert logistics.at_sector_cap is True
    assert logistics.max_tenor_months == 48


def test_load_policy_bundle():
    bundle = load_policy_bundle()

    assert bundle.limits.min_dscr == Decimal("1.25")
    assert Sector.LIGHT_ENGINEERING in bundle.sectors


def test_policy_loader_rejects_duplicate_policy_limit(tmp_path):
    path = tmp_path / "policy_limits.csv"
    path.write_text(
        "limit,value,unit,description\n"
        "min_dscr,1.25,ratio,Minimum DSCR\n"
        "min_dscr,1.30,ratio,Duplicate DSCR\n"
        "min_months_operating,24,months,Operating history\n"
        "min_active_trade_lines,1,lines,Active trade lines\n"
        "max_leverage,6.0,x EBITDA,Leverage\n"
        "min_current_ratio,1.1,ratio,Current ratio\n"
        "min_bureau_score,450,score,Bureau score\n"
        "write_off_limit_inr,500000,INR,Write off\n"
        "assessment_rate_pct,14.0,percent,Assessment rate\n"
        "auto_approve_limit_inr,1000000,INR,Auto approval limit\n"
        "signatory_threshold_inr,5000000,INR,Named signatory threshold\n",
        encoding="utf-8",
    )

    # Keep the existing loader invocation and duplicate assertion below.

    with pytest.raises(PolicyDataError, match="Duplicate"):
        load_policy_limits(path)


def test_policy_loader_rejects_missing_required_limit(tmp_path):
    path = tmp_path / "policy_limits.csv"
    path.write_text(
        "limit,value,unit,description\n" "min_dscr,1.25,ratio,Minimum DSCR\n",
        encoding="utf-8",
    )

    with pytest.raises(PolicyDataError, match="Missing required"):
        load_policy_limits(path)


def test_policy_loader_rejects_invalid_boolean_in_sector_policy(tmp_path):
    path = tmp_path / "sector_policies.csv"
    path.write_text(
        "sector,dscr_floor,working_capital_cycle_days,max_exposure_pct,"
        "current_exposure_pct,at_sector_cap,max_tenor_months,seasonal_peak\n"
        "Logistics,1.4,30,10,10,maybe,48,September to December\n",
        encoding="utf-8",
    )

    with pytest.raises(PolicyDataError, match="Invalid boolean"):
        load_sector_policies(path)


def test_policy_loader_rejects_missing_sector_policy(tmp_path):
    path = tmp_path / "sector_policies.csv"
    path.write_text(
        "sector,dscr_floor,working_capital_cycle_days,max_exposure_pct,"
        "current_exposure_pct,at_sector_cap,max_tenor_months,seasonal_peak\n"
        "Logistics,1.4,30,10,10,True,48,September to December\n",
        encoding="utf-8",
    )

    with pytest.raises(PolicyDataError, match="Missing sector policies"):
        load_sector_policies(path)


def test_policy_loader_rejects_missing_file(tmp_path):
    with pytest.raises(PolicyDataError, match="unavailable"):
        load_policy_limits(tmp_path / "missing.csv")


def test_policy_limits_reject_hard_decline_threshold_at_or_above_minimum():
    limits = load_policy_limits()

    payload = {
        **limits.model_dump(),
        "dscr_hard_decline_below": limits.min_dscr,
    }

    with pytest.raises(
        ValidationError,
        match="DSCR hard-decline threshold must be below the minimum DSCR",
    ):
        PolicyLimits.model_validate(payload)
