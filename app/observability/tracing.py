from __future__ import annotations

import hashlib
import logging
import os
from contextlib import contextmanager
from functools import wraps
from typing import Callable

from langfuse import Langfuse, get_client, propagate_attributes
from contextvars import ContextVar

logger = logging.getLogger(__name__)
_observability_context: ContextVar[dict] = ContextVar(
    "wealth_pilot_observability_context",
    default={},
)


def current_observability_context() -> dict:
    return _observability_context.get()


@contextmanager
def metric_context(*, run_id: str | None, agent: str):
    """Set safe run/agent context for metrics generated inside a graph node."""
    safe_run_id = pseudonymize(run_id) if run_id else "unscoped"

    token = _observability_context.set(
        {
            "run_id": safe_run_id,
            "agent": agent,
        }
    )

    try:
        yield
    finally:
        _observability_context.reset(token)


def tracing_enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def trace_id_for_thread(thread_id: str) -> str:
    """Return the deterministic Langfuse trace ID for an underwriting session."""
    return Langfuse.create_trace_id(seed=thread_id)


def flush_tracing() -> None:
    """Flush buffered Langfuse observations before a demo process exits."""
    if not tracing_enabled():
        return

    try:
        get_client().flush()
    except Exception as exc:
        logger.warning(
            "Observability flush failed: error_type=%s",
            type(exc).__name__,
        )


def pseudonymize(value: str | None) -> str | None:
    if not value:
        return None

    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def _safe_update(observation, **kwargs) -> None:
    if observation is None:
        return

    try:
        observation.update(**kwargs)
    except Exception as exc:
        logger.warning(
            "Observability update failed: error_type=%s",
            type(exc).__name__,
        )


@contextmanager
def start_observation(
    *,
    name: str,
    as_type: str = "span",
    metadata: dict | None = None,
    trace_context: dict | None = None,
    model: str | None = None,
    model_parameters: dict | None = None,
):
    """
    Create a Langfuse observation without capturing application payloads.

    Telemetry failures must never interrupt the business workflow.
    """

    if not tracing_enabled():
        yield None
        return

    try:
        client = get_client()

        manager = client.start_as_current_observation(
            name=name,
            as_type=as_type,
            metadata=metadata,
            trace_context=trace_context,
            model=model,
            model_parameters=model_parameters,
        )

        observation = manager.__enter__()

    except Exception as exc:
        logger.warning(
            "Observability initialization failed: name=%s error_type=%s",
            name,
            type(exc).__name__,
        )
        yield None
        return

    try:
        yield observation

    except BaseException as exc:
        _safe_update(
            observation,
            level="ERROR",
            status_message=type(exc).__name__,
        )

        try:
            manager.__exit__(type(exc), exc, exc.__traceback__)
        except Exception as telemetry_exc:
            logger.warning(
                "Observability finalization failed: error_type=%s",
                type(telemetry_exc).__name__,
            )

        raise

    else:
        try:
            manager.__exit__(None, None, None)
        except Exception as exc:
            logger.warning(
                "Observability finalization failed: error_type=%s",
                type(exc).__name__,
            )


@contextmanager
def underwriting_trace(
    *,
    thread_id: str,
    user_id: str | None,
    name: str = "wealth-pilot-underwriting",
):
    """Create or continue the trace associated with an underwriting session."""

    if not tracing_enabled():
        yield None
        return

    trace_id = trace_id_for_thread(thread_id)

    attributes = {
        "session_id": pseudonymize(thread_id),
    }

    if user_id:
        attributes["user_id"] = pseudonymize(user_id)

    # Propagate identity before creating the root observation so that
    # the root and all child observations inherit the same attributes.
    with propagate_attributes(**attributes):
        with start_observation(
            name=name,
            as_type="span",
            metadata={
                "workflow": "underwriting",
                "component": "wealth-pilot",
            },
            trace_context={"trace_id": trace_id},
        ) as root:
            yield root


def traced_node(name: str, node: Callable) -> Callable:
    """Wrap a LangGraph node in a trace span and metrics context."""

    @wraps(node)
    def wrapper(state, *args, **kwargs):
        run_id = state.get("thread_id") if isinstance(state, dict) else None

        with metric_context(run_id=run_id, agent=name):
            with start_observation(
                name=f"node.{name}",
                as_type="span",
                metadata={
                    "component": "langgraph_node",
                    "node": name,
                },
            ):
                return node(state, *args, **kwargs)

    return wrapper
