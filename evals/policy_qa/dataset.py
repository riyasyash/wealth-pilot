import json
from pathlib import Path

from pydantic import ValidationError

from evals.policy_qa.schemas import PolicyQACase


DEFAULT_DATASET = Path("data/wealthpilot/eval/golden_set.json")


class PolicyQADatasetError(Exception):
    """Raised when the policy QA dataset is invalid."""


def load_dataset(
    path: Path = DEFAULT_DATASET,
) -> list[PolicyQACase]:
    """Load and validate the policy QA golden dataset."""

    try:
        with path.open(encoding="utf-8") as file:
            raw_cases = json.load(file)
    except FileNotFoundError as exc:
        raise PolicyQADatasetError(
            f"Dataset not found: {path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise PolicyQADatasetError(
            f"Invalid JSON in dataset {path}: {exc.msg}"
        ) from exc

    if not isinstance(raw_cases, list):
        raise PolicyQADatasetError(
            "The golden dataset must contain a JSON array."
        )

    cases = []

    for index, raw_case in enumerate(raw_cases):
        try:
            cases.append(PolicyQACase.model_validate(raw_case))
        except ValidationError as exc:
            raise PolicyQADatasetError(
                f"Invalid case at index {index}: {exc}"
            ) from exc

    case_ids = [case.id for case in cases]

    if len(case_ids) != len(set(case_ids)):
        raise PolicyQADatasetError(
            "The golden dataset contains duplicate case IDs."
        )

    if not cases:
        raise PolicyQADatasetError(
            "The golden dataset must contain at least one case."
        )

    return cases