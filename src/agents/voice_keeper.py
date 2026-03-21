from __future__ import annotations

from typing import TYPE_CHECKING

from src.agents.base_agent import BaseAgent, AgentInput, AgentOutput

if TYPE_CHECKING:
    from src.config import AgentsConfig
    from src.models.llm_client import LLMClient


class VoiceKeeperAgent(BaseAgent):
    """Agent responsible for preserving project voice and human dialogue feel."""

    def __init__(
        self,
        config: AgentsConfig,
        llm_client: LLMClient,
        novel_id: str | None = None,
    ) -> None:
        super().__init__(
            name="voice_keeper",
            config=config,
            llm_client=llm_client,
            system_prompt_path="config/prompts/voice_keeper.txt",
            novel_id=novel_id,
        )
        self.model = config.voice_keeper.model
        self.max_tokens = config.voice_keeper.max_tokens

    async def process(self, input_data: AgentInput) -> AgentOutput:
        return await self.keep_voice(input_data.context, input_data.instruction)

    async def keep_voice(
        self,
        chapter_content: str,
        voice_instructions: str = "",
    ) -> AgentOutput:
        try:
            context = chapter_content
            if voice_instructions:
                context = f"{voice_instructions}\n\n{chapter_content}"

            messages = self._build_messages([
                (
                    "system",
                    self.system_prompt
                    or "You are a voice keeper. Make prose more human, stable, and character-consistent without changing facts.",
                ),
                (
                    "user",
                    "请把下面章节做一次“声音保真”处理：稳住项目叙述气口、角色对白和白话落地感，不改剧情事实。\n\n"
                    f"{context}\n\n"
                    "输出完整章节 Markdown：",
                ),
            ])

            response = await self._call_llm(
                messages=messages,
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=0.4,
                agent_id="voice_keeper",
            )

            kept_content = response.content if hasattr(response, "content") else str(response)
            return AgentOutput(
                agent_name=self.name,
                success=True,
                content=kept_content,
                token_usage={
                    "prompt_tokens": getattr(getattr(response, "usage", None), "prompt_tokens", 0),
                    "completion_tokens": getattr(getattr(response, "usage", None), "completion_tokens", 0),
                },
                cost=getattr(response, "cost", 0.0),
            )
        except Exception as exc:
            self.logger.error("Voice keeper failed: %s", exc)
            return AgentOutput(agent_name=self.name, success=False, content="", error=str(exc))
