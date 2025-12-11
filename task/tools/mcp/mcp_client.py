from typing import Optional, Any

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.types import CallToolResult, TextContent, ReadResourceResult, TextResourceContents, BlobResourceContents
from pydantic import AnyUrl

from task.tools.mcp.mcp_tool_model import MCPToolModel


class MCPClient:
    """Handles MCP server connection and tool execution"""

    def __init__(self, mcp_server_url: str) -> None:
        self.server_url = mcp_server_url
        self.session: Optional[ClientSession] = None
        self._streams_context = None
        self._session_context = None

    @classmethod
    async def create(cls, mcp_server_url: str) -> 'MCPClient':
        """Async factory method to create and connect MCPClient"""
        # 1. Create instance of MCPClient with `cls`
        instance = cls(mcp_server_url)
        # 2. Connect to MCP server
        await instance.connect()
        # 3. return created instance
        return instance

    async def connect(self):
        """Connect to MCP server"""
        # 1. Check if session is present, if yes just return to finsh execution
        if self.session is not None:
            return
        
        # 2. Call `streamablehttp_client` method with `server_url` and set as `self._streams_context`
        self._streams_context = streamablehttp_client(self.server_url)
        
        # 3. Enter `self._streams_context`, result set as `read_stream, write_stream, _`
        read_stream, write_stream, _ = await self._streams_context.__aenter__()
        
        # 4. Create ClientSession with streams from above and set as `self._session_context`
        self._session_context = ClientSession(read_stream, write_stream)
        
        # 5. Enter `self._session_context` and set as self.session
        self.session = await self._session_context.__aenter__()
        
        # 6. Initialize session and print its result to console
        init_result = await self.session.initialize()
        print(f"[MCPClient] Initialized: {init_result}")


    async def get_tools(self) -> list[MCPToolModel]:
        """Get available tools from MCP server"""
        if self.session is None:
            await self.connect()
        
        tools_result = await self.session.list_tools()
        tools = []
        for tool in tools_result.tools:
            # Get inputSchema, handling different possible attribute names
            input_schema = {}
            if hasattr(tool, 'inputSchema') and tool.inputSchema:
                input_schema = tool.inputSchema
            elif hasattr(tool, 'input_schema') and tool.input_schema:
                input_schema = tool.input_schema
            elif hasattr(tool, 'parameters') and tool.parameters:
                input_schema = tool.parameters
            
            tools.append(MCPToolModel(
                name=tool.name,
                description=tool.description or "",
                parameters=input_schema if isinstance(input_schema, dict) else {}
            ))
        return tools

    async def call_tool(self, tool_name: str, tool_args: dict[str, Any]) -> Any:
        """Call a tool on the MCP server"""
        if self.session is None:
            await self.connect()
        
        result: CallToolResult = await self.session.call_tool(tool_name, tool_args)
        
        # Handle array of content properly
        content_parts = []
        for content_item in result.content:
            if isinstance(content_item, TextContent):
                content_parts.append(content_item.text)
            else:
                # Handle other content types if needed
                content_parts.append(str(content_item))
        
        # Return as string (join all parts)
        return "\n".join(content_parts)

    async def get_resource(self, uri: AnyUrl) -> str | bytes:
        if not self.session:
            raise RuntimeError("MCP client not connected.")

        resource_result: ReadResourceResult = await self.session.read_resource(uri)

        if not resource_result.contents:
            raise ValueError(f"No content in resource: {uri}")

        content = resource_result.contents[0]

        if isinstance(content, TextResourceContents):
            return content.text
        elif isinstance(content, BlobResourceContents):
            return content.blob
        else:
            raise ValueError(f"Unexpected content type: {type(content)}")

    async def close(self):
        """Close connection to MCP server"""
        # 1. Close `self._session_context`
        if self._session_context is not None:
            await self._session_context.__aexit__(None, None, None)
        
        # 2. Close `self._streams_context`
        if self._streams_context is not None:
            await self._streams_context.__aexit__(None, None, None)
        
        # 3. Set session, _session_context and _streams_context as None
        self.session = None
        self._session_context = None
        self._streams_context = None

    async def __aenter__(self):
        """Async context manager entry"""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        await self.close()
        return False

