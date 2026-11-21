import random
import time
from collections.abc import Callable
from pathlib import Path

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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOCK_API_DIR = PROJECT_ROOT / "data" / "wealthpilot" / "mock_api"

PRIMARY_DATASET = MOCK_API_DIR / "bureau_reports.csv"
SECONDARY_DATASET = MOCK_API_DIR / "bureau_reports_secondary.csv"

MAX_ATTEMPTS = 3
BASE_BACKOFF_SECONDS = 0.25
MAX_BACKOFF_SECONDS = 2.0


def is_transient_bureau_error(exc: BaseException) -> bool:
    return (
        isinstance(exc, ExternalDataToolError) and exc.code == "DATA_SOURCE_UNAVAILABLE"
    )


def should_fallback_to_secondary(exc: Exception) -> bool:
    if isinstance(exc, CircuitBreakerOpenError):
        return True

    if isinstance(exc, ExternalDataToolError):
        return exc.code in {
            "DATA_SOURCE_UNAVAILABLE",
            "BUREAU_REPORT_NOT_FOUND",
        }

    return False


class _ProviderUnavailable(Exception):
    """Internal exception retaining the cause and actual attempt count."""

    def __init__(self, cause: Exception, attempts: int):
        self.cause = cause
        self.attempts = attempts
        super().__init__(str(cause))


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

    def get_report(
        self,
        args: CreditBureauLookupInput,
    ) -> CreditBureauReport:
        return self.lookup(
            args,
            dataset_path=self.dataset_path,
            provider_id=self.provider_id,
        )


class CreditBureauService:
    """Resilient credit-bureau retrieval with provider-specific breakers."""

    def __init__(
        self,
        primary: CreditBureauProvider | None = None,
        secondary: CreditBureauProvider | None = None,
        *,
        max_attempts: int = MAX_ATTEMPTS,
        base_delay: float = BASE_BACKOFF_SECONDS,
        max_delay: float = MAX_BACKOFF_SECONDS,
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
        args: CreditBureauLookupInput,
    ) -> tuple[CreditBureauReport, int]:
        breaker = self.breakers[provider.provider_id]

        for attempt in range(1, self.max_attempts + 1):
            try:
                report = breaker.call(lambda: provider.get_report(args))
                return report, attempt

            except CircuitBreakerOpenError as exc:
                # The breaker rejected this call; it was not a provider attempt.
                raise _ProviderUnavailable(
                    exc,
                    attempts=attempt - 1,
                ) from exc

            except Exception as exc:
                if not is_transient_bureau_error(exc):
                    raise

                if attempt == self.max_attempts:
                    raise _ProviderUnavailable(
                        exc,
                        attempts=attempt,
                    ) from exc

                delay = min(
                    self.base_delay * (2 ** (attempt - 1)),
                    self.max_delay,
                )
                delay += self.jitter(0, 0.1)
                self.sleep(delay)

        raise RuntimeError("Unreachable retry state")

    def get_report(
        self,
        args: CreditBureauLookupInput,
    ) -> CreditBureauReport:
        total_attempts = 0

        # Try primary first.
        try:
            report, attempts = self._fetch_with_retry(
                self.primary,
                args,
            )
            return report.model_copy(
                update={
                    "provider_id": "primary",
                    "fallback_used": False,
                    "retrieval_attempts": attempts,
                }
            )

        except _ProviderUnavailable as exc:
            if not should_fallback_to_secondary(exc.cause):
                raise exc.cause from exc

            total_attempts += exc.attempts

        except ExternalDataToolError as exc:
            if not should_fallback_to_secondary(exc):
                raise

            # A report-not-found response is one completed provider request.
            total_attempts += 1

        # Primary unavailable or report absent: try secondary.
        try:
            report, attempts = self._fetch_with_retry(
                self.secondary,
                args,
            )
            total_attempts += attempts

            return report.model_copy(
                update={
                    "provider_id": "secondary",
                    "fallback_used": True,
                    "retrieval_attempts": total_attempts,
                }
            )

        except _ProviderUnavailable as exc:
            if not should_fallback_to_secondary(exc.cause):
                raise exc.cause from exc

            raise ExternalDataToolError(
                "BUREAU_PROVIDERS_UNAVAILABLE",
                "Both credit bureau providers are unavailable.",
            ) from exc.cause


# One service instance per MCP server process.
credit_bureau_service = CreditBureauService()
