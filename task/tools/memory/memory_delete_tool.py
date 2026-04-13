from typing import Any

from task.tools.base import BaseTool
from task.tools.memory.memory_store import LongTermMemoryStore
from task.tools.models import ToolCallParams


class DeleteMemoryTool(BaseTool):
    """
    Tool for deleting all long-term memories about the user.

    This permanently removes all stored memories from the system.
    Use with caution - this action cannot be undone.
    """

    def __init__(self, memory_store: LongTermMemoryStore):
        self.memory_store = memory_store

    @property
    def name(self) -> str:
        return "delete_all_long_term_memories"

    @property
    def description(self) -> str:
        return (
            "Permanently deletes every stored long-term memory for this user (cannot be undone). "
            "Use only when the user clearly asks to forget, wipe, or remove all saved personal context. "
            "Do not call for routine questions; confirm intent if the request is ambiguous."
        )[:1024]

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {},
        }

    async def _execute(self, tool_call_params: ToolCallParams) -> str:
        result = await self.memory_store.delete_all_memories(tool_call_params.api_key)
        tool_call_params.stage.append_content(f"{result}\n")
        return result
