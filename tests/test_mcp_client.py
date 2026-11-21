import pytest

from app.mcp.client import MCPClient, MCPClientError


def test_client_cleans_up_when_connection_initialization_fails(monkeypatch):
    client = MCPClient()

    def fail_stdio_client(params):
        raise RuntimeError("MCP initialization failed")

    monkeypatch.setattr(
        "app.mcp.client.stdio_client",
        fail_stdio_client,
    )

    with pytest.raises(MCPClientError, match="could not be initialized"):
        client.__enter__()

    assert client._thread is None
    assert client._loop is None
    assert client._requests is None
    assert client._session is None


def test_client_rejects_entering_while_already_running():
    client = MCPClient()
    client._thread = object()

    with pytest.raises(RuntimeError, match="already running"):
        client.__enter__()


def test_mcp_client_can_execute_multiple_operations_and_close():
    from app.mcp.client import MCPClient

    with MCPClient() as client:
        policy = client.read_resource("wealthpilot://policies/fair-lending")
        prompt = client.get_prompt("committee_review_prompt")

        assert policy.strip()
        assert prompt.strip()

        report = client.get_credit_bureau_report("ASH-A-00001")
        assert report["ok"] is True
