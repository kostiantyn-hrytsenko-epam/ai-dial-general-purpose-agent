import os

import uvicorn
from aidial_sdk import DIALApp
from aidial_sdk.chat_completion import ChatCompletion, Request, Response

from task.agent import GeneralPurposeAgent
from task.prompts import SYSTEM_PROMPT
from task.tools.base import BaseTool
from task.tools.deployment.image_generation_tool import ImageGenerationTool
from task.tools.files.file_content_extraction_tool import FileContentExtractionTool
from task.tools.py_interpreter.python_code_interpreter_tool import PythonCodeInterpreterTool
from task.tools.mcp.mcp_client import MCPClient
from task.tools.mcp.mcp_tool import MCPTool
from task.tools.rag.document_cache import DocumentCache
from task.tools.rag.rag_tool import RagTool

DIAL_ENDPOINT = os.getenv('DIAL_ENDPOINT', "http://localhost:8080")
DEPLOYMENT_NAME = os.getenv('DEPLOYMENT_NAME', 'gpt-4o')
# DEPLOYMENT_NAME = os.getenv('DEPLOYMENT_NAME', 'claude-sonnet-3-7')


class GeneralPurposeAgentApplication(ChatCompletion):

    def __init__(self):
        self.tools: list[BaseTool] = []

    async def _get_mcp_tools(self, url: str) -> list[BaseTool]:
        #TODO:
        # 1. Create list of BaseTool
        remote_tools: list[BaseTool] = []
        # 2. Create MCPClient
        client = await MCPClient.create(url)
        # 3. Get tools, iterate through them and add them to created list as MCPTool where the client will be created
        #    MCPClient and mcp_tool_model will be the tool itself (see what `mcp_client.get_tools` returns).
        for tool in await client.get_tools():
            remote_tools.append(MCPTool(client=client, mcp_tool_model=tool))
        # 4. Return created tool list
        return remote_tools

    async def _create_tools(self) -> list[BaseTool]:
        #TODO:
        # 1. Create list of BaseTool
        list: list[BaseTool] = []
        # ---
        # At the beginning this list can be empty. We will add here tools after they will be implemented
        # ---
        # 2. Add ImageGenerationTool with DIAL_ENDPOINT
        list.append(ImageGenerationTool(endpoint=DIAL_ENDPOINT))
        # 3. Add FileContentExtractionTool with DIAL_ENDPOINT
        list.append(FileContentExtractionTool(endpoint=DIAL_ENDPOINT))
        # 4. Add RagTool with DIAL_ENDPOINT, DEPLOYMENT_NAME, and create DocumentCache (it has static method `create`)
        list.append(RagTool(endpoint=DIAL_ENDPOINT, deployment_name=DEPLOYMENT_NAME, document_cache=DocumentCache().create()))
        # 5. Add PythonCodeInterpreterTool with DIAL_ENDPOINT, `http://localhost:8050/mcp` mcp_url, tool_name is
        #    `execute_code`, more detailed about tools see in repository https://github.com/khshanovskyi/mcp-python-code-interpreter
        py_interpreter_mcp_url = os.getenv('PYINTERPRETER_MCP_URL', "http://localhost:8050/mcp")
        list.append(await PythonCodeInterpreterTool.create(
                mcp_url=py_interpreter_mcp_url,
                tool_name="execute_code",
                dial_endpoint=DIAL_ENDPOINT
            ))
        # 6. Extend tools with MCP tools from `http://localhost:8051/mcp` (use method `_get_mcp_tools`)
        ddg_mcp_url = os.getenv('DDG_MCP_URL', "http://localhost:8051/mcp")
        list.extend(await self._get_mcp_tools(ddg_mcp_url))
        return list

    async def chat_completion(self, request: Request, response: Response) -> None:
        # If `self.tools` are absent then call `_create_tools` method and assign to the `self.tools`
        if not self.tools:
            self.tools = await self._create_tools()
        
        # Create `choice` and handle request
        with response.create_single_choice() as choice:
            # Create GeneralPurposeAgent
            agent = GeneralPurposeAgent(
                endpoint=DIAL_ENDPOINT,
                system_prompt=SYSTEM_PROMPT,
                tools=self.tools
            )
            # Call `handle_request` on created agent
            await agent.handle_request(
                deployment_name=DEPLOYMENT_NAME,
                choice=choice,
                request=request,
                response=response
            )

# Create DIALApp
app = DIALApp()

# Create GeneralPurposeAgentApplication
agent_app = GeneralPurposeAgentApplication()

# Add to created DIALApp chat_completion
app.add_chat_completion(
    deployment_name="general-purpose-agent",
    impl=agent_app
)

# Run it with uvicorn
if __name__ == "__main__":
    uvicorn.run(app, port=5030, host="0.0.0.0")
