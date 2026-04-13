import json
from typing import Any

from task.tools.base import BaseTool
from task.tools.memory._models import MemoryData
from task.tools.memory.memory_store import LongTermMemoryStore
from task.tools.models import ToolCallParams


class SearchMemoryTool(BaseTool):
    """
    Tool for searching long-term memories about the user.

    Performs semantic search over stored memories to find relevant information.
    """

    def __init__(self, memory_store: LongTermMemoryStore):
        self.memory_store = memory_store


    @property
    def name(self) -> str:
        return "search_long_term_memory"

    @property
    def description(self) -> str:
        return (
            "Semantic search over saved user memories from past conversations. "
            "Use before answering questions where location, preferences, job, or prior context may matter (weather, clothing, scheduling, recommendations). "
            "If nothing relevant is found, answer without inventing user facts. "
            "This does not replace web search or RAG; combine with other tools when needed."
        )[:1024]

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query. Can be a question or keywords to find relevant memories",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of most relevant memories to return.",
                    "minimum": 1,
                    "maximum": 20,
                    "default": 5,
                },
            },
            "required": ["query"],
        }


    async def _execute(self, tool_call_params: ToolCallParams) -> str:
        arguments = json.loads(tool_call_params.tool_call.function.arguments)
        query = arguments["query"]
        top_k = int(arguments.get("top_k", 5))
        top_k = max(1, min(20, top_k))
        results: list[MemoryData] = await self.memory_store.search_memories(
            tool_call_params.api_key,
            query,
            top_k=top_k,
        )
        if not results:
            final_result = "No memories found."
        else:
            lines: list[str] = []
            for r in results:
                lines.append(f"- **Content:** {r.content}")
                lines.append(f"  - **Category:** {r.category}")
                if r.topics:
                    lines.append(f"  - **Topics:** {', '.join(r.topics)}")
            final_result = "\n".join(lines)
        tool_call_params.stage.append_content(f"{final_result}\n")
        return final_result
