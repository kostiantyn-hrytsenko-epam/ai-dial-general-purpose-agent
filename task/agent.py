import asyncio
import json
from typing import Any

from aidial_client import AsyncDial
from aidial_client.types.chat.legacy.chat_completion import CustomContent, ToolCall
from aidial_sdk.chat_completion import Message, Role, Choice, Request, Response

from task.tools.base import BaseTool
from task.tools.models import ToolCallParams
from task.utils.constants import TOOL_CALL_HISTORY_KEY
from task.utils.history import unpack_messages
from task.utils.stage import StageProcessor


class GeneralPurposeAgent:

    def __init__(
            self,
            endpoint: str,
            system_prompt: str,
            tools: list[BaseTool],
    ):
        self.endpoint = endpoint
        self.system_prompt = system_prompt
        self.tools = tools
        # Prepare tools_dict where key will be tool name and value tool itself
        self._tools_dict: dict[str, BaseTool] = {tool.name: tool for tool in tools}
        # Create dict with `state` name. Inside this dict we need to add `TOOL_CALL_HISTORY_KEY` with empty array.
        # Here, in state, we will 'hide' tool call history. We need it since we need to preserve full conversation history.
        self.state = {TOOL_CALL_HISTORY_KEY: []}

    async def handle_request(self, deployment_name: str, choice: Choice, request: Request, response: Response) -> Message:
        # Create AsyncDial, don't forget to provide endpoint as base_url and api_key
        # Get api_key from request (Per-request API key)
        api_key = request.api_key
        async_dial: AsyncDial = AsyncDial(
            base_url=self.endpoint,
            api_key=api_key,
            api_version=request.api_version,
        )
        
        # Create `chunks` with created AsyncDial client
        messages = self._prepare_messages(request.messages)
        tool_schemas = [tool.schema for tool in self.tools]

        chunks = await async_dial.chat.completions.create(
            messages=messages,
            tools=tool_schemas,
            deployment_name=deployment_name,
            stream=True
        )
        
        # Create tool_call_index_map and content
        tool_call_index_map: dict[int, dict[str, Any]] = {}
        content = ""
        
        # Make async loop through `chunks`
        async for chunk in chunks:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta:
                    # If delta content is present then append this content to `choice` and concat to `content`
                    if delta.content:
                        choice.append_content(delta.content)
                        content += delta.content
                    
                    # If delta has tool_calls then process them
                    if delta.tool_calls:
                        for tool_call_delta in delta.tool_calls:
                            if tool_call_delta.id:
                                # First chunk of tool call - add to map
                                tool_call_index_map[tool_call_delta.index] = {
                                    "id": tool_call_delta.id,
                                    "type": tool_call_delta.type,
                                    "function": {
                                        "name": tool_call_delta.function.name if tool_call_delta.function else "",
                                        "arguments": tool_call_delta.function.arguments if tool_call_delta.function and tool_call_delta.function.arguments else ""
                                    }
                                }
                            else:
                                # Subsequent chunks - update arguments
                                if tool_call_delta.index in tool_call_index_map:
                                    if tool_call_delta.function:
                                        argument_chunk = tool_call_delta.function.arguments or ""
                                        tool_call_index_map[tool_call_delta.index]["function"]["arguments"] += argument_chunk
        
        # Create `assistant_message` with role, content and tool_calls
        tool_calls_list = []
        for index in sorted(tool_call_index_map.keys()):
            tool_call_data = tool_call_index_map[index]
            tool_call = ToolCall.validate({
                "id": tool_call_data["id"],
                "type": tool_call_data.get("type", "function"),
                "function": tool_call_data["function"]
            })
            tool_calls_list.append(tool_call)

        custom_content: CustomContent = CustomContent(attachments=[])
        assistant_message = Message(
            role=Role.ASSISTANT,
            content=content if content else None,
            custom_content=custom_content,
            tool_calls=tool_calls_list if tool_calls_list else None
        )
        
        # Check if `assistant_message` contains `tool_calls`
        if assistant_message.tool_calls:
            # Get conversation_id from request headers
            conversation_id = ""
            if hasattr(request, "headers"):
                conversation_id = request.headers.get("x-conversation-id") or request.headers.get("X-Conversation-Id", "")
            
            # Create `tasks` list for async tool execution
            tasks = [
                self._process_tool_call(tool_call, choice, api_key, conversation_id)
                for tool_call in assistant_message.tool_calls
            ]
            
            # Gather tasks with asyncio
            tool_messages = await asyncio.gather(*tasks)
            
            # Append assistant_message to state TOOL_CALL_HISTORY_KEY
            self.state[TOOL_CALL_HISTORY_KEY].append(assistant_message.dict(exclude_none=True))
            
            # Extend the state TOOL_CALL_HISTORY_KEY with tool_messages
            self.state[TOOL_CALL_HISTORY_KEY].extend(tool_messages)
            
            # Make recursive call
            return await self.handle_request(deployment_name, choice, request, response)
        
        # No tool calls - ready to finish user request
        choice.set_state(self.state)
        return assistant_message

    def _prepare_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        unpacked_messages = unpack_messages(messages, self.state[TOOL_CALL_HISTORY_KEY])
        unpacked_messages.insert(
            0,
            {
                "role": Role.SYSTEM.value,
                "content": self.system_prompt,
            }
        )

        print("\nHistory:")
        for msg in unpacked_messages:
            print(f"     {json.dumps(msg)}")

        print(f"{'-' * 100}\n")

        return unpacked_messages

    async def _process_tool_call(self, tool_call: ToolCall, choice: Choice, api_key: str, conversation_id: str) -> dict[str, Any]:
        # Get tool name from tool_call function name
        tool_name = tool_call.function.name
        # Open Stage with StageProcessor
        stage = StageProcessor.open_stage(choice, tool_name)
        # Get tool from `_tools_dict` by tool name
        tool = self._tools_dict.get(tool_name)
        if not tool:
            stage.append_content(f"Error: Tool '{tool_name}' not found")
            StageProcessor.close_stage_safely(stage)
            return {
                "role": Role.TOOL.value,
                "content": f"Tool '{tool_name}' not found",
                "tool_call_id": tool_call.id
            }
        
        # If tool show_in_stage is true then append request arguments
        if tool.show_in_stage:
            stage.append_content("## Request arguments: \n")
            try:
                args_dict = json.loads(tool_call.function.arguments)
                stage.append_content(f"```json\n\r{json.dumps(args_dict, indent=2)}\n\r```\n\r")
            except json.JSONDecodeError:
                stage.append_content(f"```json\n\r{tool_call.function.arguments}\n\r```\n\r")
            stage.append_content("## Response: \n")
        
        # Execute tool
        tool_call_params = ToolCallParams(
            tool_call=tool_call,
            stage=stage,
            choice=choice,
            api_key=api_key,
            conversation_id=conversation_id
        )
        tool_message = await tool.execute(tool_call_params)
        
        # Close stage with StageProcessor
        StageProcessor.close_stage_safely(stage)
        
        # Return tool message as dict and exclude none
        return tool_message.dict(exclude_none=True)
