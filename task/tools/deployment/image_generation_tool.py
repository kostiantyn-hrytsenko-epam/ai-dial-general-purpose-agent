from typing import Any

from aidial_sdk.chat_completion import Message
from pydantic import StrictStr

from task.tools.deployment.base import DeploymentTool
from task.tools.models import ToolCallParams


class ImageGenerationTool(DeploymentTool):

    async def _execute(self, tool_call_params: ToolCallParams) -> str | Message:
        # In this override impl we just need to add extra actions, we need to propagate attachment to the Choice since
        # in DeploymentTool they were propagated to the stage only as files. The main goal here is show pictures in chat
        # (DIAL Chat support special markdown to load pictures from DIAL bucket directly to the chat)
        # ---
        # 1. Call parent function `_execute` and get result
        result = await super()._execute(tool_call_params)
        
        # 2. If attachments are present then filter only "image/png" and "image/jpeg"
        image_attachments = []
        if result.custom_content and result.custom_content.attachments:
            image_attachments = [
                att for att in result.custom_content.attachments
                if att.type in ["image/png", "image/jpeg"]
            ]
        
        # 3. Append then as content to choice in such format `f"\n\r![image]({attachment.url})\n\r")`
        for attachment in image_attachments:
            tool_call_params.choice.append_content(f"\n\r![image]({attachment.url})\n\r")

        # 4. After iteration through attachment if message content is absent add such instruction:
        #    'The image has been successfully generated according to request and shown to user!'
        #    Sometimes models are trying to add generated pictures as well to content (choice), with this instruction
        #    we are notifing LLLM that it was done (but anyway sometimes it will try to add file 😅)
        if image_attachments and not result.content:
            instruction = "The image has been successfully generated according to request and shown to user!"
            result.content = instruction
        
        return result

    @property
    def deployment_name(self) -> str:
        return "dall-e-3"

    @property
    def name(self) -> str:
        return "generate_image"

    @property
    def description(self) -> str:
        return (
            "Generates high-quality images based on text descriptions using DALL-E 3. "
            "Supports customization options: size (1024x1024, 1792x1024, 1024x1792), quality (standard/hd), and style (vivid/natural). "
            "Returns image URLs that are automatically displayed in the chat."
        )
    
    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Extensive description of the image that should be generated."
                },
                "size": {
                    "type": "string",
                    "enum": ["1024x1024", "1792x1024", "1024x1792"],
                    "description": "The size of the generated images. Must be one of 1024x1024, 1792x1024, or 1024x1792."
                },
                "quality": {
                    "type": "string",
                    "enum": ["standard", "hd"],
                    "description": "The quality of the image that will be generated. hd creates images with finer details and greater consistency across the image."
                },
                "style": {
                    "type": "string",
                    "enum": ["vivid", "natural"],
                    "description": "The style of the generated images. Must be one of vivid or natural. Vivid causes the model to lean towards generating hyper-real and dramatic images. Natural causes the model to produce more natural, less hyper-real looking images."
                }
            },
            "required": ["prompt"]
        }

