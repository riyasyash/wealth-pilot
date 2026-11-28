from contextlib import contextmanager
from pathlib import Path

from app.agents.committee_critic import CommitteeCriticAgent
from app.agents.compliance_reviewer import ComplianceReviewerAgent
from app.agents.intake import IntakeAgent
from app.agents.risk_reviewer import RiskReviewerAgent
from app.agents.underwriting import UnderwritingAgent
from app.domain.policy_models import PolicyBundle
from app.graphs.underwriting import build_underwriting_graph
from app.mcp.client import MCPClient
from app.services.mcp_gateway import MCPGateway
from app.services.underwriting_session import UnderwritingSessionService
from app.tools import external_data
from app.tools.registry import ToolRegistry
from langgraph.checkpoint.sqlite import SqliteSaver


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
            enable_human_handoff=True,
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


@contextmanager
def open_committee_underwriting_graph(
    *,
    llm,
    memory,
    document_rag,
    policies: PolicyBundle,
    checkpoint_db_path: str | Path,
    episodic_memory=None,
    semantic_memory=None,
    procedural_memory=None,
    max_committee_revisions: int = 1,
):
    """
    Compose the real M6 underwriting committee graph.

    The MCP client remains alive for the graph's lifetime because the
    Analyst uses it for external financial evidence.

    The fair-lending resource and committee prompt are fetched from MCP
    during startup and injected into their respective agents.
    """
    database_path = Path(checkpoint_db_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)

    with MCPClient() as mcp_client:
        gateway = MCPGateway(mcp_client)

        # MCP resource: authoritative fair-lending policy.
        fair_lending_policy = gateway.get_fair_lending_policy()

        # MCP prompt: additional committee review guidance.
        committee_prompt = gateway.get_committee_prompt()

        # Analyst tools are routed through the MCP client.
        registry = ToolRegistry(
            mcp_gateway=gateway,
        )

        analyst = UnderwritingAgent(
            llm=llm,
            registry=registry,
            enable_human_handoff=True,
            bureau_lookup=lambda args: gateway.get_credit_bureau_report(
                args.applicant_id
            ),
        )

        underwriting_session = UnderwritingSessionService(
            agent=analyst,
            memory=memory,
            episodic_memory=episodic_memory,
            semantic_memory=semantic_memory,
            procedural_memory=procedural_memory,
        )

        intake_agent = IntakeAgent(llm)

        risk_reviewer = RiskReviewerAgent(llm)

        compliance_reviewer = ComplianceReviewerAgent(
            llm,
            fair_lending_policy=fair_lending_policy,
        )

        committee_critic = CommitteeCriticAgent(
            llm,
            committee_prompt=committee_prompt,
        )

        with SqliteSaver.from_conn_string(str(database_path)) as checkpointer:
            checkpointer.setup()

            graph = build_underwriting_graph(
                intake_agent=intake_agent,
                document_rag=document_rag,
                underwriting_session=underwriting_session,
                policies=policies,
                risk_reviewer=risk_reviewer,
                compliance_reviewer=compliance_reviewer,
                committee_critic=committee_critic,
                max_committee_revisions=max_committee_revisions,
                checkpointer=checkpointer,
                applicant_profile_lookup=external_data.get_applicant_profile,
            )

            yield graph
