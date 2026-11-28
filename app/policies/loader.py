import csv
import logging
from decimal import Decimal, InvalidOperation
from pathlib import Path

from pydantic import ValidationError

from app.domain.models import Sector
from app.domain.policy_models import (
    PolicyBundle,
    PolicyLimits,
    SectorPolicy,
)
from app.domain.underwriting_models import ApprovalAuthority

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOCK_API_DIR = PROJECT_ROOT / "data" / "wealthpilot" / "mock_api"

DEFAULT_POLICY_LIMITS_PATH = MOCK_API_DIR / "policy_limits.csv"
DEFAULT_SECTOR_POLICIES_PATH = MOCK_API_DIR / "sector_policies.csv"
DEFAULT_APPROVAL_AUTHORITIES_PATH = MOCK_API_DIR / "approval_authorities.csv"


class PolicyDataError(Exception):
    """Raised when policy source data is unavailable or invalid."""


def _read_csv(
    path: Path,
    *,
    required_columns: set[str],
    dataset_name: str,
) -> list[dict[str, str]]:
    if not path.is_file():
        raise PolicyDataError(f"The {dataset_name} policy file is unavailable.")

    try:
        with path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)

            actual_columns = set(reader.fieldnames or [])
            if not required_columns.issubset(actual_columns):
                raise PolicyDataError(
                    f"The {dataset_name} policy file has an invalid schema."
                )

            rows = list(reader)

    except PolicyDataError:
        raise
    except (OSError, csv.Error, UnicodeError) as exc:
        logger.warning(
            "Unable to read policy data: dataset=%s error_type=%s",
            dataset_name,
            type(exc).__name__,
        )
        raise PolicyDataError(
            f"The {dataset_name} policy file could not be read."
        ) from exc

    if not rows:
        raise PolicyDataError(f"The {dataset_name} policy file is empty.")

    return rows


def _parse_decimal(raw: str | None, *, field_name: str) -> Decimal:
    if raw is None or not raw.strip():
        raise PolicyDataError(f"Missing policy value: {field_name}.")

    try:
        value = Decimal(raw.strip())
    except InvalidOperation as exc:
        raise PolicyDataError(f"Invalid decimal policy value: {field_name}.") from exc

    if not value.is_finite():
        raise PolicyDataError(f"Non-finite decimal policy value: {field_name}.")

    return value


def _parse_int(raw: str | None, *, field_name: str) -> int:
    if raw is None or not raw.strip():
        raise PolicyDataError(f"Missing policy value: {field_name}.")

    try:
        return int(raw.strip())
    except ValueError as exc:
        raise PolicyDataError(f"Invalid integer policy value: {field_name}.") from exc


def _parse_bool(raw: str | None, *, field_name: str) -> bool:
    if raw is None:
        raise PolicyDataError(f"Missing policy value: {field_name}.")

    value = raw.strip().lower()

    if value == "true":
        return True
    if value == "false":
        return False

    raise PolicyDataError(f"Invalid boolean policy value: {field_name}.")


def _validate_model(model_class, payload: dict, *, dataset_name: str):
    try:
        return model_class.model_validate(payload)
    except ValidationError as exc:
        logger.warning(
            "Policy data failed validation: dataset=%s model=%s",
            dataset_name,
            model_class.__name__,
        )
        raise PolicyDataError(
            f"The {dataset_name} policy data failed validation."
        ) from exc


def load_policy_limits(
    path: Path | None = None,
) -> PolicyLimits:
    path = path or DEFAULT_POLICY_LIMITS_PATH

    rows = _read_csv(
        path,
        required_columns={"limit", "value", "unit", "description"},
        dataset_name="policy limits",
    )

    values: dict[str, str] = {}

    for row in rows:
        key = (row.get("limit") or "").strip()
        value = (row.get("value") or "").strip()

        if not key or not value:
            raise PolicyDataError("The policy limits file contains an incomplete row.")

        if key in values:
            raise PolicyDataError(f"Duplicate policy limit found: {key}.")

        values[key] = value

    required = {
        "min_dscr",
        "dscr_hard_decline_below",
        "min_months_operating",
        "min_active_trade_lines",
        "max_leverage",
        "min_current_ratio",
        "min_bureau_score",
        "write_off_limit_inr",
        "assessment_rate_pct",
        "auto_approve_limit_inr",
        "signatory_threshold_inr",
    }

    missing = required - values.keys()
    if missing:
        raise PolicyDataError(
            "Missing required policy limits: " + ", ".join(sorted(missing))
        )

    payload = {
        "min_dscr": _parse_decimal(values["min_dscr"], field_name="min_dscr"),
        "dscr_hard_decline_below": _parse_decimal(
            values["dscr_hard_decline_below"],
            field_name="dscr_hard_decline_below",
        ),
        "min_months_operating": _parse_int(
            values["min_months_operating"],
            field_name="min_months_operating",
        ),
        "min_active_trade_lines": _parse_int(
            values["min_active_trade_lines"],
            field_name="min_active_trade_lines",
        ),
        "max_leverage": _parse_decimal(
            values["max_leverage"], field_name="max_leverage"
        ),
        "min_current_ratio": _parse_decimal(
            values["min_current_ratio"],
            field_name="min_current_ratio",
        ),
        "min_bureau_score": _parse_int(
            values["min_bureau_score"],
            field_name="min_bureau_score",
        ),
        "write_off_limit_inr": _parse_decimal(
            values["write_off_limit_inr"],
            field_name="write_off_limit_inr",
        ),
        "assessment_rate_pct": _parse_decimal(
            values["assessment_rate_pct"],
            field_name="assessment_rate_pct",
        ),
        "auto_approve_limit_inr": _parse_decimal(
            values["auto_approve_limit_inr"],
            field_name="auto_approve_limit_inr",
        ),
        "signatory_threshold_inr": _parse_decimal(
            values["signatory_threshold_inr"],
            field_name="signatory_threshold_inr",
        ),
    }

    return _validate_model(
        PolicyLimits,
        payload,
        dataset_name="policy limits",
    )


def load_sector_policies(
    path: Path | None = None,
) -> dict[Sector, SectorPolicy]:
    path = path or DEFAULT_SECTOR_POLICIES_PATH

    rows = _read_csv(
        path,
        required_columns={
            "sector",
            "dscr_floor",
            "working_capital_cycle_days",
            "max_exposure_pct",
            "current_exposure_pct",
            "at_sector_cap",
            "max_tenor_months",
            "seasonal_peak",
        },
        dataset_name="sector policies",
    )

    policies: dict[Sector, SectorPolicy] = {}

    for row in rows:
        raw_sector = (row.get("sector") or "").strip()

        try:
            sector = Sector(raw_sector)
        except ValueError as exc:
            raise PolicyDataError(
                f"Unknown sector in sector policies: {raw_sector}."
            ) from exc

        if sector in policies:
            raise PolicyDataError(f"Duplicate sector policy found: {raw_sector}.")

        payload = {
            "sector": sector,
            "dscr_floor": _parse_decimal(
                row.get("dscr_floor"),
                field_name=f"{raw_sector}.dscr_floor",
            ),
            "working_capital_cycle_days": _parse_int(
                row.get("working_capital_cycle_days"),
                field_name=f"{raw_sector}.working_capital_cycle_days",
            ),
            "max_exposure_pct": _parse_decimal(
                row.get("max_exposure_pct"),
                field_name=f"{raw_sector}.max_exposure_pct",
            ),
            "current_exposure_pct": _parse_decimal(
                row.get("current_exposure_pct"),
                field_name=f"{raw_sector}.current_exposure_pct",
            ),
            "at_sector_cap": _parse_bool(
                row.get("at_sector_cap"),
                field_name=f"{raw_sector}.at_sector_cap",
            ),
            "max_tenor_months": _parse_int(
                row.get("max_tenor_months"),
                field_name=f"{raw_sector}.max_tenor_months",
            ),
            "seasonal_peak": (row.get("seasonal_peak") or "").strip(),
        }

        policies[sector] = _validate_model(
            SectorPolicy,
            payload,
            dataset_name=f"sector policy for {raw_sector}",
        )

    missing_sectors = set(Sector) - policies.keys()
    if missing_sectors:
        raise PolicyDataError(
            "Missing sector policies: "
            + ", ".join(sorted(sector.value for sector in missing_sectors))
        )

    return policies


def load_policy_bundle(
    *,
    policy_limits_path: Path | None = None,
    sector_policies_path: Path | None = None,
) -> PolicyBundle:
    return PolicyBundle(
        limits=load_policy_limits(policy_limits_path),
        sectors=load_sector_policies(sector_policies_path),
    )


def load_approval_authorities(
    path: Path | None = None,
) -> dict[str, ApprovalAuthority]:
    path = path or DEFAULT_APPROVAL_AUTHORITIES_PATH

    rows = _read_csv(
        path,
        required_columns={
            "authority",
            "max_loan_inr",
            "named_signatory_required",
        },
        dataset_name="approval authorities",
    )

    authorities = {}

    for row in rows:
        name = (row.get("authority") or "").strip()

        if not name or name in authorities:
            raise PolicyDataError(
                "The approval authorities file contains an invalid or duplicate authority."
            )

        raw_limit = (row.get("max_loan_inr") or "").strip()

        max_loan = (
            _parse_decimal(raw_limit, field_name=f"{name}.max_loan_inr")
            if raw_limit
            else None
        )

        authority = ApprovalAuthority(
            authority=name,
            max_loan_inr=max_loan,
            named_signatory_required=_parse_bool(
                row.get("named_signatory_required"),
                field_name=f"{name}.named_signatory_required",
            ),
        )

        authorities[name] = authority

    return authorities
