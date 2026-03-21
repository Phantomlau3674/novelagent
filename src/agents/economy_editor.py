from __future__ import annotations

from typing import TYPE_CHECKING

from src.agents.base_agent import BaseAgent, AgentInput, AgentOutput

if TYPE_CHECKING:
    from src.config import AgentsConfig
    from src.models.llm_client import LLMClient


class EconomyEditorAgent(BaseAgent):
    """Agent responsible for cutting redundant exposition and scene fat."""

    def __init__(
        self,
        config: AgentsConfig,
        llm_client: LLMClient,
        novel_id: str | None = None,
    ) -> None:
        super().__init__(
            name="economy_editor",
            config=config,
            llm_client=llm_client,
            system_prompt_path="config/prompts/economy_editor.txt",
            novel_id=novel_id,
        )
        self.model = config.economy_editor.model
        self.max_tokens = config.economy_editor.max_tokens

    async def process(self, input_data: AgentInput) -> AgentOutput:
        return await self.edit(input_data.context, input_data.instruction)

    async def edit(
        self,
        chapter_content: str,
        edit_instructions: str = "",
    ) -> AgentOutput:
        try:
            context = chapter_content
            if edit_instructions:
                context = f"{edit_instructions}\n\n{chapter_content}"

            messages = self._build_messages([
                (
                    "system",
                    self.system_prompt
                    or "You are a narrative economy editor. Remove redundant exposition while preserving plot, character logic, and chapter hooks.",
                ),
                (
                    "user",
                    "请对下面章节做一次“叙事经济性裁剪”。只删或压缩冗余，不新增大事件，不改变事实。\n\n"
                    f"{context}\n\n"
                    "输出完整章节 Markdown：",
                ),
            ])

            response = await self._call_llm(
                messages=messages,
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=0.4,
                agent_id="economy_editor",
            )

            edited_content = response.content if hasattr(response, "content") else str(response)
            return AgentOutput(
                agent_name=self.name,
                success=True,
                content=edited_content,
                token_usage={
                    "prompt_tokens": getattr(getattr(response, "usage", None), "prompt_tokens", 0),
                    "completion_tokens": getattr(getattr(response, "usage", None), "completion_tokens", 0),
                },
                cost=getattr(response, "cost", 0.0),
            )
        except Exception as exc:
            self.logger.error("Economy editor failed: %s", exc)
            return AgentOutput(agent_name=self.name, success=False, content="", error=str(exc))
