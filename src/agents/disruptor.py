from __future__ import annotations

from src.agents.base_agent import BaseAgent, AgentInput, AgentOutput
from src.config import AgentsConfig
from src.models.llm_client import LLMClient


class DisruptorAgent(BaseAgent):
    """Structural disruption agent.

    Finds and breaks AI structural patterns in assembled chapter drafts:
    symmetric triads, full three-layer paragraphs, organized sensory sequences.
    Also inserts "noise details" and fulfills disorder_anchors from the brief.
    """

    def __init__(
        self,
        config: AgentsConfig,
        llm_client: LLMClient,
        novel_id: str | None = None,
    ) -> None:
        super().__init__(
            name="disruptor",
            config=config,
            llm_client=llm_client,
            system_prompt_path="config/prompts/disruptor.txt",
            novel_id=novel_id,
        )
        self.writer_config = config.writer  # reuse writer model/tokens

    async def process(self, input_data: AgentInput) -> AgentOutput:
        """Disrupt AI structural patterns in a chapter draft.

        input_data.context should contain the assembled chapter draft.
        input_data.instruction should contain disorder_anchors JSON (optional).
        """
        try:
            system_prompt = self.system_prompt or (
                "你是结构破坏者。找到AI结构特征并打破它们。不改情节，只改结构。输出完整章节正文。"
            )

            user_content = f"章节草稿：\n\n{input_data.context}"
            if input_data.instruction:
                user_content += f"\n\ndisorder_anchors（需要兑现的混乱锚点）：\n{input_data.instruction}"

            messages = self._build_messages([
                ("system", system_prompt),
                ("user", user_content),
            ])

            response = await self._call_llm(
                messages=messages,
                model=self.writer_config.model,
                max_tokens=self.writer_config.max_tokens,
                temperature=0.8,
                agent_id="disruptor",
            )

            content = response.content if hasattr(response, "content") else str(response)

            token_usage = {}
            cost = 0.0
            if hasattr(response, "usage") and response.usage:
                token_usage = {
                    "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                    "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                }
            if hasattr(response, "cost"):
                cost = response.cost

            return AgentOutput(
                agent_name=self.name,
                success=True,
                content=content,
                token_usage=token_usage,
                cost=cost,
            )

        except Exception as e:
            self.logger.error("DisruptorAgent failed: %s", e)
            return AgentOutput(
                agent_name=self.name,
                success=False,
                content="",
                error=str(e),
            )
