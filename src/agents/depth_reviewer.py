from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from src.agents.base_agent import BaseAgent, AgentInput, AgentOutput

if TYPE_CHECKING:
    from src.config import AgentsConfig
    from src.models.llm_client import LLMClient


class DepthReviewerAgent(BaseAgent):
    """Structured prose reviewer for depth, voice, and style canon audits."""

    def __init__(
        self,
        config: AgentsConfig,
        llm_client: LLMClient,
        novel_id: str | None = None,
    ) -> None:
        super().__init__(
            name="depth_reviewer",
            config=config,
            llm_client=llm_client,
            system_prompt_path="config/prompts/depth_reviewer.txt",
            novel_id=novel_id,
        )
        self.model = config.depth_reviewer.model
        self.max_tokens = config.depth_reviewer.max_tokens

    async def process(self, input_data: AgentInput) -> AgentOutput:
        return await self.review(input_data.context, input_data.instruction)

    async def review(
        self,
        chapter_content: str,
        review_instructions: str = "",
    ) -> AgentOutput:
        try:
            messages = self._build_messages([
                (
                    "system",
                    self.system_prompt
                    or "You are a prose reviewer. Return only valid JSON with findings and recommendations.",
                ),
                (
                    "user",
                    "请按要求审查下面章节，并只返回 JSON。\n\n"
                    f"审查说明：\n{review_instructions}\n\n"
                    f"章节正文：\n{chapter_content}",
                ),
            ])

            response = await self._call_llm(
                messages=messages,
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=0.2,
                response_format="json",
                agent_id="depth_reviewer",
            )

            parsed: dict[str, Any]
            if getattr(response, "parsed_content", None):
                parsed = response.parsed_content
            else:
                parsed = json.loads(response.content)

            return AgentOutput(
                agent_name=self.name,
                success=True,
                content=json.dumps(parsed, ensure_ascii=False, indent=2),
                metadata={"parsed": parsed},
                token_usage={
                    "prompt_tokens": getattr(getattr(response, "usage", None), "prompt_tokens", 0),
                    "completion_tokens": getattr(getattr(response, "usage", None), "completion_tokens", 0),
                },
                cost=getattr(response, "cost", 0.0),
            )
        except Exception as exc:
            self.logger.error("Depth reviewer failed: %s", exc)
            return AgentOutput(agent_name=self.name, success=False, content="", error=str(exc))
