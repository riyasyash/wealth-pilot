import json
import logging
import time
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from app.core.config import LLMConfig
from app.core.circuit_breaker import CircuitBreaker, CircuitBreakerOpenError
from app.core.pricing import estimate_cost
import litellm
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.observability.tracing import (
    current_observability_context,
    start_observation,
    _safe_update,
)
from app.observability.metrics import metrics_collector

_attempt_count = ContextVar("llm_attempt_count", default=1)


def record_attempt_start(retry_state) -> None:
    _attempt_count.set(retry_state.attempt_number)


logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3


def record_llm_metric(
    *,
    model: str,
    latency_ms: float,
    success: bool,
    attempts: int,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cost_usd: float | None = None,
    cost_source: str = "unavailable",
    circuit_breaker_rejected: bool = False,
    fallback_used: bool = False,
) -> None:
    """Record safe, aggregated LLM metrics without affecting the request."""
    try:
        context = current_observability_context()

        metrics_collector.record_llm_call(
            run_id=context.get("run_id", "unscoped"),
            agent=context.get("agent", "unknown"),
            model=model,
            latency_ms=latency_ms,
            success=success,
            attempts=attempts,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            circuit_breaker_rejected=circuit_breaker_rejected,
            fallback_used=fallback_used,
            cost_source=cost_source,
        )
    except Exception as exc:
        logger.warning(
            "Metrics recording failed: error_type=%s",
            type(exc).__name__,
        )


def is_daily_quota_exceeded(exc: BaseException) -> bool:
    message = str(exc).lower()

    return any(
        indicator in message
        for indicator in (
            "generaterequestsperdayperprojectpermodel",
            "generate_content_free_tier_requests",
            "requests per day limit exceeded",
        )
    )


def is_transient_error(exc: BaseException) -> bool:
    if is_daily_quota_exceeded(exc):
        return False

    status_code = get_status_code(exc)
    if status_code is not None and (
        status_code in {408, 409, 425, 429} or status_code >= 500
    ):
        return True

    transient_types = tuple(
        error_type
        for error_type in (
            getattr(litellm, "ServiceUnavailableError", None),
            getattr(litellm, "RateLimitError", None),
            getattr(litellm, "Timeout", None),
            getattr(litellm, "APIConnectionError", None),
        )
        if isinstance(error_type, type)
    )
    if isinstance(exc, transient_types):
        return True

    return type(exc).__name__ in {
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "RemoteProtocolError",
    }


def get_status_code(exc: BaseException) -> int | None:
    """Extract an HTTP status code when the provider exception exposes one."""
    for attribute in ("status_code", "status", "http_status"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int):
            return value
    return None


def record_attempt(retry_state) -> None:
    """Attach the latest attempt number to the exception."""
    if retry_state.outcome and retry_state.outcome.failed:
        exc = retry_state.outcome.exception()
        if exc is not None:
            exc._llm_attempts = retry_state.attempt_number


def log_retry(retry_state) -> None:
    exc = retry_state.outcome.exception()

    logger.warning(
        "Retrying LLM request: model=%s attempt=%d/%d error_type=%s " "status_code=%s",
        retry_state.kwargs.get("model", "unknown"),
        retry_state.attempt_number,
        MAX_ATTEMPTS,
        type(exc).__name__ if exc else "unknown",
        get_status_code(exc) if exc else None,
    )


def normalize_json_schema(schema: dict) -> dict:
    """
    Normalize Pydantic JSON Schema for gateway compatibility.

    Domain constraints remain enforced by Pydantic after generation.
    """
    if isinstance(schema, list):
        return [normalize_json_schema(item) for item in schema]

    if not isinstance(schema, dict):
        return schema

    normalized = {}

    for key, value in schema.items():
        # The gateway's structured-output implementation rejects this.
        if key == "exclusiveMinimum":
            continue

        normalized[key] = normalize_json_schema(value)

    properties = normalized.get("properties")

    if isinstance(properties, dict):
        normalized["required"] = list(properties.keys())
        normalized["additionalProperties"] = False

    return normalized


class LLMClientError(Exception):
    """Raised when an LLM request fails or returns an unusable response."""

    def __init__(
        self,
        message: str,
        *,
        model: str | None = None,
        provider_error_type: str | None = None,
        status_code: int | None = None,
        attempts: int = 1,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.model = model
        self.provider_error_type = provider_error_type
        self.status_code = status_code
        self.attempts = attempts
        self.retryable = retryable


@dataclass(frozen=True)
class LLMToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class LLMResult:
    content: str | None
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: float
    finish_reason: str | None
    cost_usd: float | None = None
    tool_calls: tuple[LLMToolCall, ...] = ()
    reasoning_content: Any | None = None


def _read_field(value: Any, field: str, default=None):
    """Read a field from either a LiteLLM object or dictionary."""
    if isinstance(value, dict):
        return value.get(field, default)

    return getattr(value, field, default)


def _parse_tool_calls(message: Any) -> tuple[LLMToolCall, ...]:
    """Normalize provider tool calls into a stable internal representation."""
    raw_calls = _read_field(message, "tool_calls", None) or []
    parsed = []

    for call in raw_calls:
        function = _read_field(call, "function")
        if function is None:
            continue

        call_id = _read_field(call, "id")
        name = _read_field(function, "name")
        arguments = _read_field(function, "arguments")

        if not isinstance(call_id, str) or not call_id:
            continue

        if not isinstance(name, str) or not name:
            continue

        if isinstance(arguments, dict):
            arguments = json.dumps(arguments)

        if not isinstance(arguments, str):
            continue

        parsed.append(
            LLMToolCall(
                id=call_id,
                name=name,
                arguments=arguments,
            )
        )

    return tuple(parsed)


class LLMClient:
    def __init__(self, config: LLMConfig):
        self.config = config
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=3,
            recovery_timeout=30.0,
            is_failure=is_transient_error,
        )
        self.fallback_circuit_breaker = CircuitBreaker(
            failure_threshold=3,
            recovery_timeout=30.0,
            is_failure=is_transient_error,
        )

    @retry(
        retry=retry_if_exception(is_transient_error),
        stop=stop_after_attempt(MAX_ATTEMPTS),
        wait=wait_exponential(multiplier=1, min=2, max=8),
        before=record_attempt_start,
        before_sleep=log_retry,
        reraise=True,
    )
    def _call_provider(self, **kwargs):
        # Tenacity owns retries so LiteLLM cannot silently multiply attempts.
        kwargs.setdefault("num_retries", 0)
        return litellm.completion(**kwargs)

    def complete(
        self,
        messages: list[dict[str, Any]],
        response_format: Any | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
    ) -> LLMResult:
        _attempt_count.set(1)
        start = time.perf_counter()
        prompt_tokens = None
        completion_tokens = None
        cost_usd = None
        cost_source = "unavailable"
        generation = None
        fallback_used = False
        active_model = self.config.model
        total_attempts = 1
        if response_format and response_format.get("type") == "json_schema":
            response_format = deepcopy(response_format)

            json_schema = response_format.get("json_schema", {})
            schema = json_schema.get("schema")

            if schema:
                json_schema["schema"] = normalize_json_schema(schema)
        # Preserve LiteLLM's native model routing in direct mode. The
        # working main-branch Vercel configuration passes the configured
        # model ID unchanged; adding an openai/ prefix changes the provider
        # adapter and transport path.
        model = self.config.model
        kwargs = {
            "model": model,
            "messages": messages,
            "timeout": self.config.timeout,
        }
        if self.config.llm_mode == "gateway":
            # LiteLLM Proxy mode is distinct from direct provider/gateway mode.
            kwargs["use_litellm_proxy"] = True
        if self.config.max_tokens is not None:
            kwargs["max_tokens"] = self.config.max_tokens
        if self.config.llm_mode == "gateway" or not self.config.model.startswith(
            "gemini/"
        ):
            kwargs["temperature"] = self.config.temperature
        if self.config.api_key:
            kwargs["api_key"] = self.config.api_key

        if self.config.api_base:
            kwargs["api_base"] = self.config.api_base

        if response_format is not None:
            kwargs["response_format"] = response_format

        if tools is not None:
            kwargs["tools"] = tools

        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        endpoint_name = (
            "vercel_ai_gateway"
            if self.config.llm_mode == "direct"
            else "litellm_proxy"
        )

        try:
            logger.info(
                "LLM request diagnostics: model=%s messages=%d "
                "prompt_chars=%d tools=%d tool_names=%s "
                "max_tokens=%s",
                model,
                len(messages),
                sum(len(str(message.get("content") or "")) for message in messages),
                len(tools or []),
                [tool["function"]["name"] for tool in (tools or [])],
                self.config.max_tokens,
            )
            with start_observation(
                name="llm.completion",
                as_type="generation",
                model=self.config.model,
                model_parameters={
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens,
                    "timeout": self.config.timeout,
                },
                metadata={
                    "provider": endpoint_name,
                    "llm_client": "litellm_sdk",
                    "llm_mode": self.config.llm_mode,
                    "retry_count": 0,
                    "fallback_used": False,
                    "circuit_breaker_state": "closed",
                },
            ) as generation:
                try:
                    response = self.circuit_breaker.call(
                        lambda: self._call_provider(**kwargs)
                    )
                    total_attempts = max(1, _attempt_count.get())
                except Exception as primary_error:
                    primary_attempts = (
                        0
                        if isinstance(primary_error, CircuitBreakerOpenError)
                        else max(1, _attempt_count.get())
                    )
                    total_attempts = primary_attempts
                    fallback_model = self.config.fallback_model
                    if not fallback_model or not (
                        is_transient_error(primary_error)
                        or isinstance(primary_error, CircuitBreakerOpenError)
                    ):
                        raise

                    fallback_mode = self.config.fallback_llm_mode or self.config.llm_mode
                    fallback_kwargs = dict(kwargs)
                    fallback_kwargs["model"] = fallback_model
                    if fallback_mode == "gateway":
                        fallback_kwargs["use_litellm_proxy"] = True
                    else:
                        fallback_kwargs.pop("use_litellm_proxy", None)
                    if fallback_mode == "direct" and fallback_model.startswith("gemini/"):
                        fallback_kwargs.pop("temperature", None)
                    if self.config.fallback_api_key:
                        fallback_kwargs["api_key"] = self.config.fallback_api_key
                    else:
                        fallback_kwargs.pop("api_key", None)
                    if self.config.fallback_api_base:
                        fallback_kwargs["api_base"] = self.config.fallback_api_base
                    else:
                        fallback_kwargs.pop("api_base", None)

                    active_model = fallback_model
                    fallback_used = True
                    endpoint_name = "litellm_proxy" if fallback_mode == "gateway" else "direct_provider"
                    logger.warning(
                        "Primary LLM provider unavailable; using configured fallback: "
                        "primary_model=%s fallback_model=%s error_type=%s",
                        self.config.model, fallback_model, type(primary_error).__name__,
                    )
                    with start_observation(
                        name="llm.fallback_completion",
                        as_type="generation",
                        model=fallback_model,
                        model_parameters={
                            "temperature": self.config.temperature,
                            "max_tokens": self.config.max_tokens,
                            "timeout": self.config.timeout,
                        },
                        metadata={
                            "provider": endpoint_name,
                            "fallback_used": True,
                            "primary_model": self.config.model,
                            "trigger_error_type": type(primary_error).__name__,
                        },
                    ) as fallback_generation:
                        try:
                            response = self.fallback_circuit_breaker.call(
                                lambda: self._call_provider(**fallback_kwargs)
                            )
                        finally:
                            total_attempts = primary_attempts + max(1, _attempt_count.get())
                        _safe_update(
                            fallback_generation,
                            model=fallback_model,
                            metadata={
                                "fallback_used": True,
                                "primary_model": self.config.model,
                                "fallback_model": fallback_model,
                                "circuit_breaker_state": self.fallback_circuit_breaker.state.value,
                            },
                        )
                    _safe_update(
                        generation,
                        model=fallback_model,
                        metadata={
                            "provider": endpoint_name,
                            "fallback_used": True,
                            "primary_model": self.config.model,
                            "fallback_model": fallback_model,
                        },
                    )

                usage = getattr(response, "usage", None)
                prompt_tokens = getattr(usage, "prompt_tokens", None)
                completion_tokens = getattr(usage, "completion_tokens", None)

                hidden_params = getattr(response, "_hidden_params", None)

                reported_cost = (
                    hidden_params.get("response_cost")
                    if isinstance(hidden_params, dict)
                    else None
                )

                if reported_cost is None:
                    try:
                        reported_cost = litellm.completion_cost(
                            completion_response=response
                        )
                    except Exception as cost_exc:
                        logger.debug(
                            "LLM cost unavailable: model=%s error_type=%s",
                            self.config.model,
                            type(cost_exc).__name__,
                        )

                try:
                    reported_cost = (
                        float(reported_cost) if reported_cost is not None else None
                    )
                except (TypeError, ValueError):
                    reported_cost = None

                if reported_cost is not None and reported_cost > 0:
                    cost_usd = reported_cost
                    cost_source = "litellm_reported"
                else:
                    cost_usd, cost_source = estimate_cost(
                        model=active_model,
                        input_tokens=prompt_tokens,
                        output_tokens=completion_tokens,
                    )

                usage_details = {}
                if prompt_tokens is not None:
                    usage_details["input_tokens"] = prompt_tokens
                if completion_tokens is not None:
                    usage_details["output_tokens"] = completion_tokens

                _safe_update(
                    generation,
                    model=active_model,
                    usage_details={
                        "input_tokens": prompt_tokens,
                        "output_tokens": completion_tokens,
                    },
                    cost_details={"total": cost_usd} if cost_usd is not None else None,
                    metadata={
                        "provider": endpoint_name,
                        "llm_client": "litellm_sdk",
                        "llm_mode": self.config.fallback_llm_mode if fallback_used else self.config.llm_mode,
                        "retry_count": max(0, total_attempts - (2 if fallback_used else 1)),
                        "fallback_used": fallback_used,
                        **(
                            {
                                "primary_model": self.config.model,
                                "fallback_model": active_model,
                            }
                            if fallback_used
                            else {}
                        ),
                        "circuit_breaker_state": self.fallback_circuit_breaker.state.value if fallback_used else self.circuit_breaker.state.value,
                    },
                )

            choice = response.choices[0]
            message = choice.message

            content = message.content
            tool_calls = _parse_tool_calls(message)
            reasoning_content = _read_field(message, "reasoning_content")

            if not isinstance(content, str) or not content.strip():
                content = None

            if content is None and not tool_calls:
                finish_reason = _read_field(choice, "finish_reason")

                if finish_reason == "length":
                    raise LLMClientError(
                        f"LLM output token limit reached: model={active_model}",
                        model=active_model,
                    )

                raise LLMClientError(
                    f"LLM returned empty or non-text content: "
                    f"model={active_model}, "
                    f"finish_reason={finish_reason}",
                    model=self.config.model,
                )

            choice = response.choices[0]
            finish_reason = _read_field(choice, "finish_reason")

            if finish_reason == "length":
                raise LLMClientError(
                    f"LLM output token limit reached: model={active_model}, "
                    f"max_tokens={self.config.max_tokens}",
                    model=active_model,
                )

            result = LLMResult(
                content=content,
                model=getattr(response, "model", active_model),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=(time.perf_counter() - start) * 1000,
                finish_reason=finish_reason,
                cost_usd=cost_usd,
                tool_calls=tool_calls,
                reasoning_content=reasoning_content,
            )

            record_llm_metric(
                model=result.model,
                latency_ms=result.latency_ms,
                success=True,
                attempts=total_attempts,
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                cost_usd=cost_usd,
                cost_source=cost_source,
                fallback_used=fallback_used,
            )

            return result

        except LLMClientError as exc:
            _safe_update(
                generation,
                metadata={
                    "retry_count": max(0, total_attempts - (2 if fallback_used else 1)),
                    "fallback_used": fallback_used,
                    "circuit_breaker_state": self.fallback_circuit_breaker.state.value if fallback_used else self.circuit_breaker.state.value,
                },
            )
            record_llm_metric(
                model=active_model,
                latency_ms=(time.perf_counter() - start) * 1000,
                success=False,
                attempts=total_attempts,
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                cost_usd=cost_usd,
                cost_source=cost_source,
                fallback_used=fallback_used,
            )
            raise
        except CircuitBreakerOpenError as exc:
            total_attempts = 0
            logger.warning(
                "LLM circuit breaker open: model=%s retry_after_seconds=%.2f",
                self.config.model,
                exc.retry_after_seconds,
            )
            _safe_update(
                generation,
                metadata={
                    "retry_count": max(0, _attempt_count.get() - 1),
                    "fallback_used": fallback_used,
                    "circuit_breaker_state": self.fallback_circuit_breaker.state.value if fallback_used else "open",
                },
            )
            record_llm_metric(
                model=active_model,
                latency_ms=(time.perf_counter() - start) * 1000,
                success=False,
                attempts=total_attempts,
                circuit_breaker_rejected=True,
                fallback_used=fallback_used,
            )

            raise LLMClientError(
                f"LLM circuit breaker open: model={active_model}",
                model=active_model,
                provider_error_type="CircuitBreakerOpenError",
                attempts=0,
                retryable=False,
            ) from exc
        except Exception as exc:
            attempts = max(1, _attempt_count.get())
            total_attempts = attempts
            status_code = get_status_code(exc)
            retryable = is_transient_error(exc)

            logger.error(
                "LLM request failed: model=%s attempts=%d "
                "provider_error_type=%s status_code=%s",
                self.config.model,
                attempts,
                type(exc).__name__,
                status_code,
            )
            _safe_update(
                generation,
                metadata={
                    "retry_count": max(0, total_attempts - (2 if fallback_used else 1)),
                    "fallback_used": fallback_used,
                    "circuit_breaker_state": self.fallback_circuit_breaker.state.value if fallback_used else self.circuit_breaker.state.value,
                },
            )
            record_llm_metric(
                model=active_model,
                latency_ms=(time.perf_counter() - start) * 1000,
                success=False,
                attempts=total_attempts,
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                cost_usd=cost_usd,
                cost_source=cost_source,
                fallback_used=fallback_used,
            )

            raise LLMClientError(
                f"LLM request failed: model={active_model}, "
                f"provider_error={type(exc).__name__}, "
                f"status_code={status_code}, "
                f"attempts={total_attempts}",
                model=active_model,
                provider_error_type=type(exc).__name__,
                status_code=status_code,
                attempts=attempts,
                retryable=retryable,
            ) from exc
