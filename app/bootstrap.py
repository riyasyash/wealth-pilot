from contextlib import contextmanager

from app.agents.underwriting import UnderwritingAgent
from app.mcp.client import MCPClient
from app.services.mcp_gateway import MCPGateway
from app.services.underwriting_session import UnderwritingSessionService
from app.tools.registry import ToolRegistry


@contextmanager
def open_underwriting_session(
    *,
    llm,
    memory,
    episodic_memory=None,
    semantic_memory=None,
    procedural_memory=None,
):
    with MCPClient() as mcp_client:
        gateway = MCPGateway(mcp_client)

        registry = ToolRegistry(
            mcp_gateway=gateway,
        )

        agent = UnderwritingAgent(
            llm=llm,
            registry=registry,
            bureau_lookup=lambda args: gateway.get_credit_bureau_report(
                args.applicant_id
            ),
        )

        session = UnderwritingSessionService(
            agent=agent,
            memory=memory,
            episodic_memory=episodic_memory,
            semantic_memory=semantic_memory,
            procedural_memory=procedural_memory,
        )

        yield session
