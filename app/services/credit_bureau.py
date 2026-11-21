import logging
import random
import time
from pathlib import Path
from collections.abc import Callable

from app.core.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerOpenError,
)
from app.domain.external_data_models import (
    CreditBureauLookupInput,
    CreditBureauReport,
)
from app.tools.external_data import (
    ExternalDataToolError,
    get_credit_bureau_report,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOCK_API_DIR = PROJECT_ROOT / "data" / "wealthpilot" / "mock_api"

PRIMARY_DATASET = MOCK_API_DIR / "bureau_reports.csv"
SECONDARY_DATASET = MOCK_API_DIR / "bureau_reports_secondary.csv"

MAX_ATTEMPTS = 3
BASE_BACKOFF_SECONDS = 0.25
MAX_BACKOFF_SECONDS = 2.0


def is_transient_bureau_error(exc: BaseException) -> bool:
    """Only provider availability failures are retryable."""

    return (
        isinstance(exc, ExternalDataToolError) and exc.code == "DATA_SOURCE_UNAVAILABLE"
    )


class CreditBureauProvider:
    """Adapter around one independently configured bureau dataset."""

    def __init__(
        self,
        *,
        provider_id: str,
        dataset_path: Path,
        lookup: Callable = get_credit_bureau_report,
    ):
        self.provider_id = provider_id
        self.dataset_path = dataset_path
        self.lookup = lookup

    def fetch(
        self,
        args: CreditBureauLookupInput,
    ) -> CreditBureauReport:
        return self.lookup(
            args,
            dataset_path=self.dataset_path,
            provider_id=self.provider_id,
        )

    def get_report(self, args: dict) -> CreditBureauReport:
        return self.lookup(
            args,
            dataset_path=self.dataset_path,
            provider_id=self.provider_id,
        )


class CreditBureauService:
    """
    Resilient bureau retrieval with provider-specific retry and breakers.

    Missing reports may be checked against the secondary provider.
    Invalid or duplicate reports are not silently bypassed.
    """

    def __init__(
        self,
        primary: CreditBureauProvider | None = None,
        secondary: CreditBureauProvider | None = None,
        *,
        max_attempts: int = 3,
        base_delay: float = 0.25,
        max_delay: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

        self.primary = primary or CreditBureauProvider(
            provider_id="primary",
            dataset_path=PRIMARY_DATASET,
        )
        self.secondary = secondary or CreditBureauProvider(
            provider_id="secondary",
            dataset_path=SECONDARY_DATASET,
        )

        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.sleep = sleep
        self.jitter = jitter

        self.breakers = {
            "primary": CircuitBreaker(
                failure_threshold=3,
                recovery_timeout=30,
                is_failure=is_transient_bureau_error,
            ),
            "secondary": CircuitBreaker(
                failure_threshold=3,
                recovery_timeout=30,
                is_failure=is_transient_bureau_error,
            ),
        }

    def _fetch_with_retry(
        self,
        provider: CreditBureauProvider,
    ) -> tuple[CreditBureauReport, int]:
        last_error = None

        for attempt in range(1, self.max_attempts + 1):
            try:
                report = self.breakers[provider.provider_id].call(
                    lambda: provider.get_report(self.args)
                )
                return report, attempt

            except Exception as exc:
                last_error = exc

                if not is_transient_bureau_error(exc):
                    raise

                if attempt == self.max_attempts:
                    break

                delay = min(
                    self.base_delay * (2 ** (attempt - 1)),
                    self.max_delay,
                )
                delay += self.jitter(0, 0.1)
                self.sleep(delay)

        raise last_error

    def get_report(self, args: dict) -> CreditBureauReport:
        self.args = args
        total_attempts = 0

        try:
            report, attempts = self._fetch_with_retry(self.primary)
            total_attempts += attempts

            return report.model_copy(
                update={
                    "provider_id": "primary",
                    "fallback_used": False,
                    "retrieval_attempts": total_attempts,
                }
            )

        except (ExternalDataToolError, CircuitBreakerOpenError) as exc:
            if not should_fallback_to_secondary(exc):
                raise

            if isinstance(exc, CircuitBreakerOpenError):
                pass
            elif is_transient_bureau_error(exc):
                total_attempts += self.max_attempts
            else:
                total_attempts += 1

        try:
            report, attempts = self._fetch_with_retry(self.secondary)
            total_attempts += attempts

            return report.model_copy(
                update={
                    "provider_id": "secondary",
                    "fallback_used": True,
                    "retrieval_attempts": total_attempts,
                }
            )

        except Exception as secondary_error:
            raise ExternalDataToolError(
                "BUREAU_PROVIDERS_UNAVAILABLE",
                "Both credit bureau providers are unavailable.",
            ) from secondary_error


def should_fallback_to_secondary(exc: Exception) -> bool:
    if isinstance(exc, CircuitBreakerOpenError):
        return True

    if isinstance(exc, ExternalDataToolError):
        return exc.code in {
            "DATA_SOURCE_UNAVAILABLE",
            "BUREAU_REPORT_NOT_FOUND",
        }

    return False


# One service instance per MCP server process.
credit_bureau_service = CreditBureauService()
