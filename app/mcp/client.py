from __future__ import annotations

import asyncio
import json
import logging
import threading
from concurrent.futures import Future
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger(__name__)


class MCPClientError(RuntimeError):
    """Raised when an MCP operation fails."""


class MCPClient:
    def __init__(
        self,
        *,
        command: str = "python",
        args: tuple[str, ...] = ("-m", "app.mcp.wealthpilot_server"),
        timeout_seconds: float = 30.0,
    ):
        self.command = command
        self.args = args
        self.timeout_seconds = timeout_seconds

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._ready = threading.Event()
        self._closed = False

    def __enter__(self) -> "MCPClient":
        if self._closed:
            raise RuntimeError("MCPClient cannot be reused after closing")

        if self._thread is not None:
            raise RuntimeError("MCPClient is already running")

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="wealthpilot-mcp-client",
            daemon=True,
        )
        self._thread.start()

        try:
            self._submit(self._connect())
        except Exception:
            self._cleanup_after_failed_connect()
            raise

        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._closed:
            return

        self._closed = True

        try:
            self._submit(self._disconnect())
        finally:
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._loop.stop)

            if self._thread is not None:
                self._thread.join(timeout=self.timeout_seconds)

            self._loop = None
            self._thread = None

    def _run_loop(self) -> None:
        assert self._loop is not None

        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

        pending = asyncio.all_tasks(self._loop)
        for task in pending:
            task.cancel()

        if pending:
            self._loop.run_until_complete(
                asyncio.gather(*pending, return_exceptions=True)
            )

        self._loop.close()

    def _submit(self, coroutine) -> Any:
        if self._loop is None:
            raise MCPClientError("MCP client is not running")

        future: Future = asyncio.run_coroutine_threadsafe(
            coroutine,
            self._loop,
        )

        try:
            return future.result(timeout=self.timeout_seconds)
        except Exception as exc:
            future.cancel()
            raise MCPClientError("The MCP operation could not be completed.") from exc

    async def _connect(self) -> None:
        self._stack = AsyncExitStack()

        params = StdioServerParameters(
            command=self.command,
            args=list(self.args),
        )

        read_stream, write_stream = await self._stack.enter_async_context(
            stdio_client(params)
        )

        self._session = await self._stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )

        await self._session.initialize()
        self._ready.set()

    async def _disconnect(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()

        self._session = None
        self._stack = None

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise MCPClientError("MCP session is not initialized")

        return self._session

    async def _call_tool(self, name: str, arguments: dict) -> dict:
        result = await self._require_session().call_tool(
            name,
            arguments,
        )

        if result.is_error:
            raise MCPClientError(f"MCP tool execution failed: {name}")

        return self._extract_result(result)

    @staticmethod
    def _extract_result(result) -> dict:
        """
        Normalize MCP structured output and text output.

        Supports structured content when supplied by the server and
        JSON text content as a fallback.
        """
        structured = getattr(result, "structuredContent", None)

        if structured is None:
            structured = getattr(result, "structured_content", None)

        if isinstance(structured, dict):
            return structured

        for block in getattr(result, "content", []):
            text = getattr(block, "text", None)

            if not isinstance(text, str):
                continue

            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                continue

            if isinstance(payload, dict):
                return payload

        raise MCPClientError("MCP returned no usable structured result.")

    def get_credit_bureau_report(self, applicant_id: str) -> dict:
        return self._submit(
            self._call_tool(
                "get_credit_bureau_report",
                {"applicant_id": applicant_id},
            )
        )

    def get_bank_statement_analysis(
        self,
        applicant_id: str,
        start_month: str,
        end_month: str,
    ) -> dict:
        return self._submit(
            self._call_tool(
                "get_bank_statement_analysis",
                {
                    "applicant_id": applicant_id,
                    "start_month": start_month,
                    "end_month": end_month,
                },
            )
        )

    async def _read_resource(self, uri: str) -> str:
        result = await self._require_session().read_resource(uri)

        if not result.contents:
            raise MCPClientError("MCP resource returned no content")

        content = result.contents[0]
        text = getattr(content, "text", None)

        if not isinstance(text, str):
            raise MCPClientError("MCP resource is not textual")

        return text

    def read_resource(self, uri: str) -> str:
        return self._submit(self._read_resource(uri))

    async def _get_prompt(self, name: str, arguments: dict | None = None) -> str:
        result = await self._require_session().get_prompt(
            name,
            arguments=arguments or {},
        )

        return "\n".join(
            message.content.text
            for message in result.messages
            if hasattr(message.content, "text")
        )

    def get_prompt(self, name: str, arguments: dict | None = None) -> str:
        return self._submit(self._get_prompt(name, arguments))

    def _cleanup_after_failed_connect(self) -> None:
        """Release partially initialized MCP resources and stop the loop."""
        try:
            if (
                self._loop is not None
                and self._thread is not None
                and self._thread.is_alive()
            ):
                try:
                    self._submit(self._disconnect())
                except Exception:
                    logger.exception(
                        "Failed to disconnect MCP session after startup failure"
                    )
        finally:
            self._closed = True

            if self._loop is not None and self._loop.is_running():
                self._loop.call_soon_threadsafe(self._loop.stop)

            if self._thread is not None:
                self._thread.join(timeout=self.timeout_seconds)

            self._session = None
            self._stack = None
            self._ready.clear()
            self._loop = None
            self._thread = None
