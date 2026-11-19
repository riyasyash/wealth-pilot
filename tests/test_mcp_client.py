import pytest

from app.mcp.client import MCPClient, MCPClientError


def test_client_cleans_up_when_connection_initialization_fails(monkeypatch):
    client = MCPClient()

    async def fail_connect():
        raise RuntimeError("MCP initialization failed")

    monkeypatch.setattr(client, "_connect", fail_connect)

    with pytest.raises(MCPClientError):
        client.__enter__()

    assert client._thread is None
    assert client._loop is None
    assert client._stack is None
    assert client._session is None
    assert client._closed is True


def test_client_rejects_entering_while_already_running():
    client = MCPClient()
    client._thread = object()

    with pytest.raises(RuntimeError, match="already running"):
        client.__enter__()
