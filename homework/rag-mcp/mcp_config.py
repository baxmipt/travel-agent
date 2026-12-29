from travel_agent.agent.mcp_clients import knowledge_base_parameters


def server_parameters():
    return knowledge_base_parameters()


def mcp_config() -> dict:
    parameters = server_parameters()
    return {"mcpServers": {"knowledge_base": {
        "command": parameters.command, "args": parameters.args, "env": parameters.env,
    }}}
