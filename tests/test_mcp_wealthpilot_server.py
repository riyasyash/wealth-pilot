import asyncio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def _test_mcp_server():
    server_params = StdioServerParameters(
        command="python",
        args=["-m", "app.mcp.wealthpilot_server"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            tool_names = {tool.name for tool in tools.tools}

            assert "get_credit_bureau_report" in tool_names
            assert "get_bank_statement_analysis" in tool_names

            resources = await session.list_resources()
            resource_uris = {str(resource.uri) for resource in resources.resources}

            assert "wealthpilot://policies/fair-lending" in resource_uris

            prompts = await session.list_prompts()
            prompt_names = {prompt.name for prompt in prompts.prompts}

            assert "committee_review_prompt" in prompt_names

            policy = await session.read_resource(
                "wealthpilot://policies/fair-lending"
            )
            assert "Fair Lending" in policy.contents[0].text

            bureau = await session.call_tool(
                "get_credit_bureau_report",
                {"applicant_id": "ASH-A-00000"},
            )
            assert not bureau.is_error

            statements = await session.call_tool(
                "get_bank_statement_analysis",
                {
                    "applicant_id": "ASH-A-00000",
                    "start_month": "2025-01",
                    "end_month": "2025-12",
                },
            )
            assert not statements.is_error

            invalid = await session.call_tool(
                "get_credit_bureau_report",
                {"applicant_id": "INVALID-ID"},
            )
            assert invalid.is_error


def test_mcp_server_integration():
    asyncio.run(_test_mcp_server())