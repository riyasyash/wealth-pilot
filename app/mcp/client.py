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
        self._requests: asyncio.Queue | None = None
        self._session: ClientSession | None = None

        self._ready = threading.Event()
        self._startup_error: BaseException | None = None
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

        if not self._ready.wait(timeout=self.timeout_seconds):
            self._stop_loop()
            raise MCPClientError("Timed out while starting the MCP client")

        if self._startup_error is not None:
            self._closed = True
            self._stop_loop()
            raise MCPClientError(
                "The MCP session could not be initialized"
            ) from self._startup_error

        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._closed:
            return

        self._closed = True

        try:
            if self._loop is not None and self._requests is not None:
                future: Future = Future()

                self._loop.call_soon_threadsafe(
                    self._requests.put_nowait,
                    (None, future),
                )

                try:
                    future.result(timeout=self.timeout_seconds)
                except Exception:
                    logger.exception("MCP client shutdown failed")
        finally:
            self._stop_loop()

    def _run_loop(self) -> None:
        assert self._loop is not None

        asyncio.set_event_loop(self._loop)
        self._loop.create_task(self._serve())
        self._loop.run_forever()

        pending = asyncio.all_tasks(self._loop)

        for task in pending:
            task.cancel()

        if pending:
            self._loop.run_until_complete(
                asyncio.gather(*pending, return_exceptions=True)
            )

        self._loop.close()

    async def _serve(self) -> None:
        """
        Own the MCP session lifecycle in one asyncio task.

        AnyIO requires async context managers such as stdio_client()
        to be exited by the task that entered them.
        """
        self._requests = asyncio.Queue()

        try:
            async with AsyncExitStack() as stack:
                params = StdioServerParameters(
                    command=self.command,
                    args=list(self.args),
                )

                read_stream, write_stream = await stack.enter_async_context(
                    stdio_client(params)
                )

                self._session = await stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )

                await self._session.initialize()
                self._ready.set()

                while True:
                    coroutine, future = await self._requests.get()

                    if coroutine is None:
                        future.set_result(None)
                        break

                    try:
                        result = await coroutine
                    except BaseException as exc:
                        if not future.done():
                            future.set_exception(exc)
                    else:
                        if not future.done():
                            future.set_result(result)

        except BaseException as exc:
            if not self._ready.is_set():
                self._startup_error = exc
                self._ready.set()
            else:
                logger.exception(
                    "MCP session terminated: error_type=%s",
                    type(exc).__name__,
                )
        except asyncio.CancelledError:
            if not self._closing:
                raise
            # Expected cancellation while closing the MCP session.
        finally:
            self._session = None
            self._requests = None

            if self._loop is not None:
                self._loop.call_soon(self._loop.stop)

    def _stop_loop(self) -> None:
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)

        if self._thread is not None:
            self._thread.join(timeout=self.timeout_seconds)

        self._loop = None
        self._thread = None
        self._requests = None
        self._session = None

    def _submit(self, coroutine) -> Any:
        if self._loop is None or self._requests is None:
            coroutine.close()
            raise MCPClientError("MCP client is not running")

        future: Future = Future()

        self._loop.call_soon_threadsafe(
            self._requests.put_nowait,
            (coroutine, future),
        )

        try:
            return future.result(timeout=self.timeout_seconds)
        except Exception as exc:
            future.cancel()
            raise MCPClientError("The MCP operation could not be completed.") from exc

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise MCPClientError("MCP session is not initialized")

        return self._session

    async def _call_tool(self, name: str, arguments: dict) -> dict:
        result = await self._require_session().call_tool(name, arguments)

        if result.is_error:
            raise MCPClientError(f"MCP tool execution failed: {name}")

        return self._extract_result(result)

    @staticmethod
    def _extract_result(result) -> dict:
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

    async def _get_prompt(
        self,
        name: str,
        arguments: dict | None = None,
    ) -> str:
        result = await self._require_session().get_prompt(
            name,
            arguments=arguments or {},
        )

        return "\n".join(
            message.content.text
            for message in result.messages
            if hasattr(message.content, "text")
        )

    def get_prompt(
        self,
        name: str,
        arguments: dict | None = None,
    ) -> str:
        return self._submit(self._get_prompt(name, arguments))
