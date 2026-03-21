"""Skills adapter layer for Claude Code integration.

Exposes each agent as a callable async function. Claude acts as the Director —
reviewing global state, planning chapters, and invoking agents through these
skills. All skills share infrastructure (config, storage, memory, LLM client)
via a lazily-initialized ``NovelSession``.

Usage from Claude Code::

    from src.skills import session

    # Initialize a session for a novel
    await session.init("qiewei_001")

    # Check project status
    status = await session.status()

    # Build world setting
    result = await session.build_world("北魏末年穿越小说，主角...")

    # Design outline
    result = await session.design_outline()

    # Write a chapter with full pipeline
    result = await session.write_chapter(3)

    # Or call individual stages
    draft = await session.draft_chapter(3)
    report = await session.check_consistency(3)
    polished = await session.polish_chapter(3)
    risk = await session.assess_risk(3)
    await session.update_memory(3)
"""

from __future__ import annotations

import asyncio
import json
import hashlib
import re
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agents.base_agent import AgentInput
from src.agents.consistency_checker import ConsistencyCheckerAgent
from src.agents.depth_reviewer import DepthReviewerAgent
from src.agents.disruptor import DisruptorAgent
from src.agents.economy_editor import EconomyEditorAgent
from src.agents.emotion_risk_control import EmotionRiskControlAgent
from src.agents.pacing_optimizer import PacingOptimizerAgent
from src.agents.plot_designer import PlotDesignerAgent
from src.agents.sandbox_debater import SandboxDebaterAgent
from src.agents.style_polisher import StylePolisherAgent
from src.agents.voice_keeper import VoiceKeeperAgent
from src.agents.world_builder import WorldBuilderAgent
from src.agents.writer import WriterAgent
from src.config import AppConfig, load_config, get_config
from src.context_assembler import ContextAssembler
from src.memory.memory_manager import MemoryManager
from src.models.data_models import (
    ChapterOutline,
    ChapterShape,
    DetailAnchor,
    DetailLedger,
    GenerationReadinessReport,
    OutlineDiscussionPacket,
    SegmentPlan,
    SegmentStyleCard,
    ShapeTransitionRule,
    WorldSetting,
)
from src.models.llm_client import LLMClient
from src.utils.continuity_ledger import ContinuityLedger
from src.utils.logger import get_logger
from src.utils.outline_loader import load_outlines_for_novel
from src.utils.persistence import NovelStorage


logger = get_logger("skills")


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SkillResult:
    """Uniform return type for all skills."""

    success: bool
    content: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def __str__(self) -> str:
        if self.success:
            preview = self.content[:200] + "..." if len(self.content) > 200 else self.content
            return preview
        return f"[FAILED] {self.error}"


# ---------------------------------------------------------------------------
# Novel Session — shared infrastructure
# ---------------------------------------------------------------------------

class NovelSession:
    """Holds all shared state for a single novel project.

    Call ``await session.init(novel_id)`` before using any skill.
    Switching novels is supported — just call ``init`` again.
    """

    def __init__(self) -> None:
        self._novel_id: str = ""
        self._config: AppConfig | None = None
        self._storage: NovelStorage | None = None
        self._llm_client: LLMClient | None = None
        self._memory: MemoryManager | None = None
        self._context: ContextAssembler | None = None
        self._continuity_ledger: ContinuityLedger | None = None

        # agents
        self._world_builder: WorldBuilderAgent | None = None
        self._plot_designer: PlotDesignerAgent | None = None
        self._writer: WriterAgent | None = None
        self._checker: ConsistencyCheckerAgent | None = None
        self._economy_editor: EconomyEditorAgent | None = None
        self._depth_reviewer: DepthReviewerAgent | None = None
        self._voice_keeper: VoiceKeeperAgent | None = None
        self._polisher: StylePolisherAgent | None = None
        self._risk: EmotionRiskControlAgent | None = None
        self._debater: SandboxDebaterAgent | None = None
        self._pacing_optimizer: PacingOptimizerAgent | None = None
        self._disruptor: DisruptorAgent | None = None

        # cached outlines
        self._outlines: list[ChapterOutline] = []

    # ── bootstrap ──────────────────────────────────────────────────────

    async def init(
        self,
        novel_id: str,
        config_path: str = "config/settings.yaml",
    ) -> SkillResult:
        """Initialize (or re-initialize) session for a novel project."""
        self._novel_id = novel_id

        # config (reuse if already loaded)
        try:
            self._config = get_config()
        except RuntimeError:
            self._config = load_config(config_path)

        self._storage = NovelStorage(self._config.project.data_dir)
        self._storage.init_novel_dir(novel_id)
        stored_writing_mode = self._storage.load_writing_mode(novel_id)
        try:
            active_writing_mode = self._config.set_writing_mode(stored_writing_mode)
        except ValueError as exc:
            logger.warning(
                "Ignoring invalid writing mode for novel %s: %s",
                novel_id,
                exc,
            )
            active_writing_mode = self._config.set_writing_mode(None)
        self._llm_client = LLMClient(self._config)

        agents = self._config.agents
        self._world_builder = WorldBuilderAgent(agents, self._llm_client, novel_id=novel_id)
        self._plot_designer = PlotDesignerAgent(agents, self._llm_client, novel_id=novel_id)
        self._writer = WriterAgent(agents, self._llm_client, novel_id=novel_id)
        self._checker = ConsistencyCheckerAgent(agents, self._llm_client, novel_id=novel_id)
        self._economy_editor = EconomyEditorAgent(agents, self._llm_client, novel_id=novel_id)
        self._depth_reviewer = DepthReviewerAgent(agents, self._llm_client, novel_id=novel_id)
        self._voice_keeper = VoiceKeeperAgent(agents, self._llm_client, novel_id=novel_id)
        self._polisher = StylePolisherAgent(agents, self._llm_client, novel_id=novel_id)
        self._risk = EmotionRiskControlAgent(agents, self._llm_client, novel_id=novel_id)
        self._debater = SandboxDebaterAgent(agents, self._llm_client, novel_id=novel_id)
        self._pacing_optimizer = PacingOptimizerAgent(agents, self._llm_client, novel_id=novel_id)
        self._disruptor = DisruptorAgent(agents, self._llm_client, novel_id=novel_id)

        # Initialize RAG only when a local vector DB is actually present.
        # This keeps the write pipeline usable in environments that have LLM
        # dependencies configured but no embedding / Chroma runtime installed.
        rag_retriever = None
        if self._config.rag.vector_db_path:
            try:
                import os
                if os.path.exists(self._config.rag.vector_db_path):
                    from src.knowledge.embedding_service import EmbeddingService
                    from src.knowledge.rag_retriever import RAGRetriever

                    embedding_svc = EmbeddingService(self._config.rag)
                    rag_retriever = RAGRetriever(self._config.rag, embedding_svc)
                    logger.info("RAG initialized: %s", self._config.rag.vector_db_path)
                else:
                    logger.warning("RAG vector DB not found: %s", self._config.rag.vector_db_path)
            except Exception as e:
                logger.warning("RAG initialization failed: %s", e)

        self._memory = MemoryManager(
            novel_id=novel_id,
            storage=self._storage,
            llm_client=self._llm_client,
            rag_retriever=rag_retriever,
            summarizer_model=agents.summarizer.model,
        )
        self._context = ContextAssembler(storage=self._storage, rag_retriever=rag_retriever)
        self._continuity_ledger = ContinuityLedger(self._storage)

        # load outlines if they exist
        novel_dir = self._storage._novel_dir(novel_id)
        self._outlines = load_outlines_for_novel(novel_dir)
        if (
            self._continuity_ledger is not None
            and not (novel_dir / "continuity_ledger.json").exists()
            and (novel_dir / "summaries").exists()
        ):
            self._continuity_ledger.rebuild(novel_id, self._outlines)
            logger.info("Continuity ledger rebuilt during init for novel: %s", novel_id)

        logger.info(
            "Session initialized for novel: %s (writing_mode=%s)",
            novel_id,
            active_writing_mode,
        )
        return SkillResult(
            success=True,
            content=f"Session ready: {novel_id}, {len(self._outlines)} chapters in outline.",
        )

    def _ensure_init(self) -> None:
        if not self._novel_id:
            raise RuntimeError("Call session.init(novel_id) first.")

    def _format_writing_brief(self, brief_content: str) -> str:
        """Render WritingBrief JSON into a tighter director-style brief."""
        try:
            brief = json.loads(brief_content)
        except json.JSONDecodeError:
            return brief_content.strip()

        lines: list[str] = []

        title = brief.get("chapter_title") or brief.get("title")
        if title:
            lines.append(f"章节标题: {title}")

        target_word_count = brief.get("target_word_count")
        min_word_count = brief.get("min_word_count")
        max_word_count = brief.get("max_word_count")
        target_tension = brief.get("target_tension")
        if target_word_count or target_tension or min_word_count or max_word_count:
            meta_parts = []
            if target_word_count:
                meta_parts.append(f"目标字数 {target_word_count}")
            if min_word_count and max_word_count:
                meta_parts.append(f"成稿区间 {min_word_count}-{max_word_count}")
            if target_tension:
                meta_parts.append(f"目标紧张度 {target_tension}/10")
            lines.append("本章目标: " + "，".join(meta_parts))

        chapter_mission = brief.get("chapter_mission")
        if chapter_mission:
            lines.append(f"本章主事: {chapter_mission}")

        surface_conflict = brief.get("surface_conflict")
        deep_contradiction = brief.get("deep_contradiction")
        unsaid_truth = brief.get("unsaid_truth")
        depth_carrier = brief.get("depth_carrier")
        if surface_conflict or deep_contradiction or unsaid_truth or depth_carrier:
            lines.append("深意合同:")
            if surface_conflict:
                lines.append(f"- 表面冲突: {surface_conflict}")
            if deep_contradiction:
                lines.append(f"- 深层矛盾: {deep_contradiction}")
            if unsaid_truth:
                lines.append(f"- 不能直说: {unsaid_truth}")
            if depth_carrier:
                lines.append(f"- 深意承载体: {depth_carrier}")

        allowed_reveals = brief.get("allowed_reveals") or []
        forbidden_reveals = brief.get("forbidden_reveals") or []
        reflection_budget = brief.get("reflection_budget") or {}
        if allowed_reveals or forbidden_reveals or reflection_budget:
            lines.append("露出与反思预算:")
            if allowed_reveals:
                lines.append("- 本章允许明说: " + " / ".join(allowed_reveals))
            if forbidden_reveals:
                lines.append("- 本章禁止偷跑: " + " / ".join(forbidden_reveals))
            if reflection_budget:
                max_points = reflection_budget.get("max_points")
                max_chars = reflection_budget.get("max_chars_per_point")
                lines.append(
                    "- 反思预算: "
                    + "，".join(
                        part
                        for part in [
                            f"最多 {max_points} 处" if max_points else "",
                            f"单处不超过 {max_chars} 字" if max_chars else "",
                        ]
                        if part
                    )
                )

        cutlist = brief.get("cutlist") or []
        if cutlist:
            lines.append("本章不展开:")
            for item in cutlist:
                lines.append(f"- {item}")

        opening = brief.get("opening") or {}
        if opening:
            lines.append("开场抓手:")
            if opening.get("style"):
                lines.append(f"- 开场方式: {opening['style']}")
            if opening.get("hook"):
                lines.append(f"- 开场画面: {opening['hook']}")
            if opening.get("first_sentence_hint"):
                lines.append(f"- 首句提示: {opening['first_sentence_hint']}")

        bridge_contract = brief.get("bridge_contract") or brief.get("opening_bridge") or {}
        if bridge_contract:
            lines.append("开场桥接合同:")
            if isinstance(bridge_contract, str):
                lines.append(f"- {bridge_contract}")
            else:
                previous_hook = bridge_contract.get("previous_hook")
                if previous_hook:
                    lines.append(f"- 上章接口: {previous_hook}")
                summary_hook = bridge_contract.get("summary_hook")
                if summary_hook:
                    lines.append(f"- 读者挂点: {summary_hook}")
                for question in bridge_contract.get("opening_questions") or []:
                    lines.append(f"- 开场先回答: {question}")
                if bridge_contract.get("enforcement_note"):
                    lines.append(f"- 执行要求: {bridge_contract['enforcement_note']}")

        rhythm = brief.get("narrative_rhythm") or {}
        if rhythm:
            lines.append("节奏定位:")
            if rhythm.get("position"):
                lines.append(f"- 当前章节位置: {rhythm['position']}")
            if rhythm.get("recent_tensions"):
                lines.append(f"- 前后章节张力: {rhythm['recent_tensions']}")
            if rhythm.get("reasoning"):
                lines.append(f"- 节奏要求: {rhythm['reasoning']}")

        scene_plan = brief.get("scene_plan") or []
        if scene_plan:
            lines.append("场景推进:")
            for scene in scene_plan:
                lines.append(
                    f"- Scene {scene.get('scene', '?')}: {scene.get('purpose', '')} | "
                    f"长度 {scene.get('length', '')} | 焦点 {scene.get('focus', '')}"
                )

        density_requirements = brief.get("density_requirements") or {}
        if density_requirements:
            lines.append("厚度合同:")
            if density_requirements.get("required_micro_layers_per_scene"):
                lines.append(
                    f"- 每场最少层数: {density_requirements['required_micro_layers_per_scene']}"
                )
            if density_requirements.get("minimum_scene_layers"):
                lines.append("- 每场必须覆盖: " + " / ".join(density_requirements["minimum_scene_layers"]))
            if density_requirements.get("expansion_policy"):
                lines.append(f"- 补写原则: {density_requirements['expansion_policy']}")
            if density_requirements.get("short_paragraph_guardrail"):
                lines.append(f"- 碎段警戒: {density_requirements['short_paragraph_guardrail']}")

        expansion_targets = brief.get("expansion_targets") or []
        if expansion_targets:
            lines.append("补层重点:")
            for item in expansion_targets:
                lines.append(f"- {item}")

        nodes = brief.get("shuangdian_nodes") or []
        if nodes:
            lines.append("关键爆点:")
            for node in nodes:
                lines.append(
                    f"- {node.get('position_hint', '')}: {node.get('type', '')} | "
                    f"{node.get('description', '')} | 强度 {node.get('intensity', '')}"
                )

        dopamine_cycle = brief.get("dopamine_cycle") or {}
        if dopamine_cycle:
            lines.append("爽感回路:")
            for key in ["suppress", "explosion", "harvest"]:
                value = dopamine_cycle.get(key)
                if value:
                    lines.append(f"- {key}: {value}")

        info_gap = brief.get("information_asymmetry") or []
        if info_gap:
            lines.append("信息差:")
            for item in info_gap:
                lines.append(
                    f"- {item.get('who_knows', '')} 知道 / {item.get('who_doesnt', '')} 不知道: "
                    f"{item.get('what', '')}；作用: {item.get('tension_effect', '')}"
                )

        character_notes = brief.get("character_notes") or {}
        if character_notes:
            lines.append("角色抓手:")
            for name, note in character_notes.items():
                lines.append(
                    f"- {name}: 状态={note.get('current_state', '')} | "
                    f"声音={note.get('voice', '')} | 目标={note.get('goal', '')}"
                )

        foreshadowing = brief.get("foreshadowing") or {}
        if foreshadowing:
            if foreshadowing.get("plant"):
                lines.append("本章埋线:")
                for item in foreshadowing["plant"]:
                    lines.append(f"- {item}")
            if foreshadowing.get("payoff"):
                lines.append("本章兑现:")
                for item in foreshadowing["payoff"]:
                    lines.append(f"- {item}")

        cliffhanger = brief.get("cliffhanger")
        if cliffhanger:
            lines.append("结尾卡点:")
            if isinstance(cliffhanger, str):
                lines.append(f"- {cliffhanger}")
            else:
                if cliffhanger.get("type"):
                    lines.append(f"- 类型: {cliffhanger['type']}")
                if cliffhanger.get("content"):
                    lines.append(f"- 结尾画面: {cliffhanger['content']}")
                if cliffhanger.get("next_chapter_hook"):
                    lines.append(f"- 下章接口: {cliffhanger['next_chapter_hook']}")

        sensory_focus = brief.get("sensory_focus") or {}
        if sensory_focus:
            lines.append("感官重点:")
            for key in ["primary", "secondary", "tactile"]:
                value = sensory_focus.get(key)
                if value:
                    lines.append(f"- {key}: {value}")

        dialogue_tension = brief.get("dialogue_tension") or {}
        if dialogue_tension:
            lines.append("对白张力:")
            if dialogue_tension.get("core_confrontation"):
                lines.append(f"- 核心冲突: {dialogue_tension['core_confrontation']}")
            if dialogue_tension.get("subtext"):
                lines.append(f"- 潜台词: {dialogue_tension['subtext']}")

        hard_constraints = brief.get("hard_constraints") or []
        if hard_constraints:
            lines.append("硬约束:")
            for item in hard_constraints:
                lines.append(f"- {item}")

        context_control = brief.get("context_control") or {}
        if context_control:
            lines.append("上下文控制:")
            for key, items in context_control.items():
                if items:
                    lines.append(f"- {key}: {'；'.join(items)}")

        ai_trace = brief.get("ai_trace_avoidance") or []
        if ai_trace:
            lines.append("AI痕迹规避:")
            for item in ai_trace:
                lines.append(f"- {item}")

        # ── style anchor: reference paragraph for tone/rhythm calibration ──
        style_anchor = brief.get("style_anchor")
        if style_anchor:
            lines.append("风格锚点:")
            if isinstance(style_anchor, str):
                lines.append(f"- {style_anchor}")
            else:
                if style_anchor.get("description"):
                    lines.append(f"- 说明: {style_anchor['description']}")
                if style_anchor.get("sample"):
                    lines.append(
                        f"- 参考段落（对齐节奏和感官密度，不要抄袭内容）:\n{style_anchor['sample']}"
                    )

        # ── micro-hooks: mandatory external events per scene ──
        micro_hooks = brief.get("micro_hooks") or []
        if micro_hooks:
            lines.append("micro-hook节点（每个必须出现在正文中）:")
            for hook in micro_hooks:
                position = hook.get("position", "")
                event = hook.get("event", "")
                effect = hook.get("effect", "")
                lines.append(f"- [{position}] {event}" + (f" → {effect}" if effect else ""))

        historical = brief.get("historical_accuracy") or {}
        if historical:
            lines.append("史实锚点:")
            for key in ["time_period", "location", "notes"]:
                value = historical.get(key)
                if value:
                    lines.append(f"- {key}: {value}")

        # ── novel_constraints: scene boundaries, voice reminders, ai-trace rules ──
        # Rendered from the novel_constraints block filled in by the Director.
        # This is the primary way genre config rules reach the Writer when a Brief exists.
        novel_constraints = brief.get("novel_constraints") or {}
        if novel_constraints:
            scene_constraints = novel_constraints.get("scene_hard_constraints") or []
            if scene_constraints:
                lines.append("场景硬约束（0容忍，违反即重写）:")
                for item in scene_constraints:
                    lines.append(f"- {item}")

            voice_reminders = novel_constraints.get("character_voice_reminders") or {}
            if voice_reminders:
                lines.append("人物声音提醒:")
                for char, reminder in voice_reminders.items():
                    lines.append(f"- {char}: {reminder}")

            ai_trace_avoid = novel_constraints.get("ai_trace_avoid") or []
            if ai_trace_avoid:
                lines.append("AI痕迹规避（来自genre config）:")
                for item in ai_trace_avoid:
                    lines.append(f"- {item}")

        anti_ai_contract = brief.get("anti_ai_contract") or {}
        if anti_ai_contract:
            lines.append("反AI硬约束（零容忍）:")
            for item in anti_ai_contract.get("line_level_rewrite_rules") or []:
                lines.append(f"- {item}")
            max_counts = anti_ai_contract.get("max_counts") or {}
            if max_counts:
                lines.append("- 句式预算:")
                for name, limit in max_counts.items():
                    lines.append(f"  - {name}: 最多 {limit} 次")
            for item in anti_ai_contract.get("extra_patterns") or []:
                description = item.get("description") or item.get("name") or "自定义模式"
                lines.append(f"- 额外禁句: {description}")

        # ── mechanics_plan: special mechanics (e.g. light_pulse_probe) ──
        # Only present when the chapter uses a special mechanic defined in novel_genre_config.
        # Absent for novels without special_mechanics (e.g. qiewei_v2).
        mechanics_plan = brief.get("mechanics_plan") or brief.get("_mechanics_plan（条件字段，仅在 genre config 存在对应机制且本章使用时填写，否则删除此字段）")
        if mechanics_plan and isinstance(mechanics_plan, dict) and mechanics_plan.get("mechanism_name"):
            lines.append(f"特殊机制——{mechanics_plan.get('mechanism_name', '')}:")
            if mechanics_plan.get("target"):
                lines.append(f"- 触探对象: {mechanics_plan['target']}")
            if mechanics_plan.get("cost"):
                lines.append(f"- 额度代价: {mechanics_plan['cost']}")
            if mechanics_plan.get("sensory_focus"):
                lines.append(f"- 感官焦点（至少两种）: {mechanics_plan['sensory_focus']}")
            if mechanics_plan.get("exit_marker"):
                lines.append(f"- 退出标记: {mechanics_plan['exit_marker']}")
            if mechanics_plan.get("side_effect"):
                lines.append(f"- 副作用/反噬: {mechanics_plan['side_effect']}")
            if mechanics_plan.get("post_action"):
                lines.append(f"- 退出后第一个动作（不是总结）: {mechanics_plan['post_action']}")

        return "\n".join(lines).strip()

    def _load_director_profile(self) -> dict[str, Any]:
        if self._storage is None or not self._novel_id:
            return {}
        return self._storage.load_director_profile(self._novel_id) or {}

    def _default_reflection_budget(self, chapter_number: int) -> dict[str, Any]:
        if chapter_number <= 20:
            return {
                "max_points": 2,
                "max_chars_per_point": 90,
                "must_attach_to_scene": True,
            }
        return {
            "max_points": 3,
            "max_chars_per_point": 120,
            "must_attach_to_scene": True,
        }

    def _default_style_canon(self) -> dict[str, Any]:
        return {
            "label": "general_story_first",
            "narrative_temperature": "cool",
            "descriptive_pressure": [
                "奇观之后尽快回到机制、制度、工位、风险或人物动作",
                "深意优先长在冲突和代价里，不长在讲解里",
            ],
            "reflection_rules": [
                "反思要短、晚、少，不连续解释",
                "反思必须贴着动作、物件、对白或流程阻碍",
            ],
            "dialogue_rules": [
                "对白保留活人感，不修成标准答案",
                "角色说话有差分，不要统一成作者腔",
            ],
            "metaphor_rules": [
                "比喻从简，优先尺度感和物理感",
            ],
            "scenic_return_rules": [
                "每个奇观点后 1-2 段必须回到现场承托物",
            ],
        }

    def _build_voice_bible(self) -> dict[str, Any]:
        profile = self._load_director_profile()
        voice_bible = profile.get("voice_bible")
        if isinstance(voice_bible, dict) and voice_bible:
            return voice_bible

        if self._storage is None or not self._novel_id:
            return {}

        characters_payload = self._storage._load_json(
            self._storage._novel_dir(self._novel_id) / "characters.json"
        ) or {}
        compiled: dict[str, Any] = {}
        for name, data in (characters_payload.get("characters") or {}).items():
            if not isinstance(data, dict):
                continue
            voice = data.get("voice") or {}
            compiled[name] = {
                "speech_pattern": voice.get("speech_pattern", ""),
                "verbal_tics": voice.get("verbal_tics") or [],
                "vocabulary_level": voice.get("vocabulary_level", "common"),
                "sentence_length": voice.get("sentence_length", "medium"),
                "emotional_expression": voice.get("emotional_expression", "neutral"),
                "forbidden_phrases": voice.get("forbidden_phrases") or [],
                "relation_deltas": voice.get("relation_deltas") or {},
                "stress_variants": voice.get("stress_variants") or {},
            }
        return compiled

    def _build_dialogue_intents(
        self,
        chapter_number: int,
        brief: dict[str, Any],
        voice_bible: dict[str, Any],
    ) -> list[dict[str, Any]]:
        existing = brief.get("dialogue_intents") or []
        if existing:
            return existing

        scene_plan = brief.get("scene_plan") or []
        character_notes = brief.get("character_notes") or {}
        dialogue_tension = brief.get("dialogue_tension") or {}
        intents: list[dict[str, Any]] = []
        for idx, scene in enumerate(scene_plan, start=1):
            if "dialogue" not in str(scene.get("scene_type", "")).lower():
                continue
            scene_label = f"Scene {idx}"
            pressure_flow = dialogue_tension.get("core_confrontation") or scene.get("purpose", "")
            unfinished: list[str] = []
            for name, note in character_notes.items():
                voice = voice_bible.get(name) or {}
                if voice.get("sentence_length") in {"very_short", "short"}:
                    unfinished.append(f"{name} 不把话说满")
            intents.append(
                {
                    "scene_label": scene_label,
                    "pressure_flow": pressure_flow,
                    "avoidance_flow": dialogue_tension.get("subtext", ""),
                    "unfinished_lines": unfinished[:2],
                    "must_leave_unsaid": [brief.get("unsaid_truth", "")] if brief.get("unsaid_truth") else [],
                    "lines_that_cannot_explain": [
                        "不要把这场对话写成设定说明会",
                    ],
                }
            )
        return intents

    def _compile_runtime_brief_payload(
        self,
        chapter_number: int,
        brief_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        brief = brief_payload or self._load_brief_payload(chapter_number)
        outline = self._get_outline(chapter_number)
        profile = self._ensure_director_profile()
        reveal_rule = self._get_reveal_rule(chapter_number)
        voice_bible = profile.get("voice_bible") or self._build_voice_bible()
        segment_style_cards = profile.get("segment_style_cards") or self._default_segment_style_cards()
        chapter_shape = self._load_chapter_shape(chapter_number)
        director_constraints = self._get_director_constraints()
        segment_plan = chapter_shape.get("segment_plan") or []
        stage_contract = brief.get("stage_contract") or self._get_stage_contract(chapter_number)
        bridge_contract = self._minimal_bridge_contract(
            chapter_number,
            brief.get("bridge_contract") or {},
            outline,
        )
        current_outline_hook = self._outline_hook(chapter_number, fallback_to_summary=False)
        ending_hook = self._minimal_hook_text(
            current_outline_hook
            or brief.get("ending_hook")
            or brief.get("chapter_boundary")
        )
        allowed_reveals = brief.get("allowed_reveals") or reveal_rule.get("allowed_reveals") or []
        forbidden_reveals = brief.get("forbidden_reveals") or reveal_rule.get("forbidden_reveals") or []
        slim_detail_ledger = self._slim_detail_ledger(
            chapter_shape.get("detail_ledger") or {},
            segment_plan,
        )
        voice_anchor = self._build_minimal_voice_anchor(chapter_number, brief, outline, voice_bible)
        required_details = self._build_required_detail_list(slim_detail_ledger)
        draft_mode = self._choose_draft_mode(chapter_number, segment_plan)
        chapter_boundary = ending_hook or self._first_sentence(getattr(outline, "summary", "") or "")

        packet = {
            "chapter_number": chapter_number,
            "chapter_title": brief.get("chapter_title") or brief.get("title") or getattr(outline, "title", ""),
            "chapter_mission": self._compact_packet_text(
                brief.get("chapter_mission") or reveal_rule.get("chapter_mission") or getattr(outline, "summary", ""),
                max_chunks=1,
                max_chars=30,
            ),
            "chapter_boundary": chapter_boundary,
            "draft_mode": draft_mode,
            "primary_conflict": self._compact_packet_text(
                brief.get("surface_conflict") or reveal_rule.get("surface_conflict") or "",
                max_chunks=1,
                max_chars=36,
            ),
            "deep_contradiction": self._compact_packet_text(
                brief.get("deep_contradiction") or reveal_rule.get("deep_contradiction") or "",
                max_chunks=1,
                max_chars=36,
            ),
            "unsaid_truth": self._compact_packet_text(
                brief.get("unsaid_truth") or reveal_rule.get("unsaid_truth") or "",
                max_chunks=1,
                max_chars=36,
            ),
            "depth_carrier": self._compact_packet_text(
                brief.get("depth_carrier") or reveal_rule.get("depth_carrier") or "",
                max_chunks=1,
                max_chars=20,
            ),
            "allowed_reveals": allowed_reveals,
            "forbidden_reveals": forbidden_reveals,
            "voice_anchor": voice_anchor,
            "required_details": required_details,
            "ending_hook": ending_hook or "",
            "bridge_contract": bridge_contract,
            "segment_plan": segment_plan,
            "segment_style_cards": segment_style_cards,
            "shape_signature": chapter_shape.get("shape_signature") or "",
            "detail_ledger": slim_detail_ledger,
            "stage_contract": stage_contract,
            "director_constraints": director_constraints,
            "brief_stale": self._brief_staleness_report(chapter_number, brief).get("stale", False),
        }
        return packet

    async def compile_runtime_brief(self, chapter_number: int) -> SkillResult:
        self._ensure_init()
        assert self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        brief_payload = self._load_brief_payload(chapter_number)
        if not brief_payload:
            return SkillResult(success=False, error=f"Brief for {chapter_id} not found.")
        stale_report = self._brief_staleness_report(chapter_number, brief_payload)
        if stale_report.get("stale"):
            return SkillResult(
                success=False,
                error=f"Brief for {chapter_id} is stale: {', '.join(stale_report.get('reasons') or [])}",
                data=stale_report,
            )

        packet = self._compile_runtime_brief_payload(chapter_number, brief_payload)
        self._storage.save_runtime_brief(self._novel_id, chapter_id, packet)
        return SkillResult(
            success=True,
            content=json.dumps(packet, ensure_ascii=False, indent=2),
            data=packet,
        )

    def _default_reveal_forbidden_terms(self, chapter_number: int) -> list[str]:
        if chapter_number <= 20:
            return [
                "1793",
                "鸦片战争",
                "明初海禁",
                "路径依赖",
                "共同虚构",
            ]
        return []

    def _ensure_director_profile(self) -> dict[str, Any]:
        assert self._storage is not None
        profile = self._storage.load_director_profile(self._novel_id) or {}
        changed = False

        if not isinstance(profile.get("style_canon"), dict):
            profile["style_canon"] = self._default_style_canon()
            changed = True
        if not isinstance(profile.get("voice_bible"), dict):
            profile["voice_bible"] = self._build_voice_bible()
            changed = True
        if not isinstance(profile.get("reveal_ladder"), list):
            profile["reveal_ladder"] = []
            changed = True
        if not isinstance(profile.get("source_layers"), dict):
            profile["source_layers"] = {
                "world_bible": ["world_setting.json", "series_architecture.json", "chapters_1_40_outline.json"],
                "runtime_source": ["briefs/ch_XXX.brief.json", "briefs/ch_XXX.runtime.json", "summaries/ch_XXX.json"],
                "archive_notes": ["docs/new_civilization_novel_handoff.md"],
            }
            changed = True
        if not isinstance(profile.get("segment_style_cards"), dict):
            profile["segment_style_cards"] = self._default_segment_style_cards()
            changed = True
        if not isinstance(profile.get("chapter_shape_bias"), dict):
            profile["chapter_shape_bias"] = {}
            changed = True
        if not isinstance(profile.get("director_constraints"), dict):
            profile["director_constraints"] = self._default_director_constraints()
            changed = True
        if not isinstance(profile.get("stage_contracts"), dict):
            profile["stage_contracts"] = {
                "default": {
                    "protagonist_form": "unspecified",
                    "allowed_spaces": [],
                    "forbidden_spaces": [],
                    "allowed_interactions": [],
                    "forbidden_actions": [],
                    "allowed_institutions": [],
                    "forbidden_institutions": [],
                    "reveal_blacklist": self._default_reveal_forbidden_terms(20),
                },
                "chapter_overrides": {},
            }
            changed = True
        if self._novel_id == "wenming_zhilun_001":
            stage_contracts = profile.get("stage_contracts") or {}
            chapter_overrides = stage_contracts.get("chapter_overrides")
            if not isinstance(chapter_overrides, dict):
                chapter_overrides = {}
                stage_contracts["chapter_overrides"] = chapter_overrides
                profile["stage_contracts"] = stage_contracts
                changed = True
            chapter_three_defaults = {
                "protagonist_form": "observer",
                "hard_stop_at_outline_hook": True,
                "hard_stop_cues": [
                    "去三楼报到吧",
                    "你的上级在等你",
                    "那道暗纹和那个年份还压在心口",
                ],
                "allowed_spaces": ["录用司", "评估区"],
                "forbidden_spaces": ["工位", "档案柜", "工作台", "办公室"],
                "allowed_interactions": ["灵魂评估", "分配结果", "记住警告"],
                "forbidden_actions": ["正式报到", "领取工位", "开始任务", "查看档案", "阅读绿色档案"],
                "allowed_institutions": ["录用司", "中华文明局", "监察司"],
                "forbidden_institutions": [],
                "forbidden_terms": [
                    "工位号",
                    "等待任务分配",
                    "绿色档案",
                    "黄河改道",
                    "权限不足",
                    "光幕墙",
                    "档案柜",
                    "右手边走廊",
                    "左转",
                    "一楼",
                    "上不去",
                    "只能到一楼",
                    "你的上级在一楼",
                ],
            }
            chapter_three = dict(chapter_overrides.get("3") or {})
            for key, value in chapter_three_defaults.items():
                if chapter_three.get(key) != value:
                    chapter_three[key] = value
                    changed = True
            chapter_overrides["3"] = chapter_three
        if changed:
            self._storage.save_director_profile(self._novel_id, profile)
        return profile

    def _get_stage_contract(self, chapter_number: int) -> dict[str, Any]:
        profile = self._ensure_director_profile()
        contracts = profile.get("stage_contracts") or {}
        default_contract = dict(contracts.get("default") or {})
        chapter_overrides = contracts.get("chapter_overrides") or {}
        override = dict(chapter_overrides.get(str(chapter_number)) or chapter_overrides.get(chapter_number) or {})
        list_keys = {
            "allowed_spaces",
            "forbidden_spaces",
            "allowed_interactions",
            "forbidden_actions",
            "allowed_institutions",
            "forbidden_institutions",
            "reveal_blacklist",
            "forbidden_terms",
            "hard_stop_cues",
        }
        merged = {
            "protagonist_form": default_contract.get("protagonist_form", "unspecified"),
            "allowed_spaces": list(default_contract.get("allowed_spaces") or []),
            "forbidden_spaces": list(default_contract.get("forbidden_spaces") or []),
            "allowed_interactions": list(default_contract.get("allowed_interactions") or []),
            "forbidden_actions": list(default_contract.get("forbidden_actions") or []),
            "allowed_institutions": list(default_contract.get("allowed_institutions") or []),
            "forbidden_institutions": list(default_contract.get("forbidden_institutions") or []),
            "reveal_blacklist": list(default_contract.get("reveal_blacklist") or []),
            "forbidden_terms": list(default_contract.get("forbidden_terms") or []),
            "hard_stop_at_outline_hook": bool(default_contract.get("hard_stop_at_outline_hook", False)),
            "hard_stop_cues": list(default_contract.get("hard_stop_cues") or []),
        }
        for key in set(default_contract) | set(override) | set(merged):
            if key not in merged and key in default_contract:
                merged[key] = list(default_contract.get(key) or []) if key in list_keys else default_contract.get(key)
            if key in override:
                merged[key] = list(override.get(key) or []) if key in list_keys else override.get(key)
        if chapter_number <= 20:
            merged["reveal_blacklist"] = list(
                dict.fromkeys(
                    list(merged.get("reveal_blacklist") or [])
                    + self._default_reveal_forbidden_terms(chapter_number)
                )
            )
        return merged

    def _load_chapter_status(self, chapter_number: int) -> dict[str, Any]:
        assert self._storage is not None
        chapter_id = f"ch_{chapter_number:03d}"
        status = self._storage.load_chapter_status(self._novel_id, chapter_id) or {}
        if status:
            return status
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if content:
            return {
                "chapter_id": chapter_id,
                "chapter_number": chapter_number,
                "status": "legacy_generated",
                "trusted_summary": False,
            }
        return {
            "chapter_id": chapter_id,
            "chapter_number": chapter_number,
            "status": "missing",
            "trusted_summary": False,
        }

    def _save_chapter_status(
        self,
        chapter_number: int,
        status: str,
        **extra: Any,
    ) -> dict[str, Any]:
        assert self._storage is not None
        chapter_id = f"ch_{chapter_number:03d}"
        payload = {
            "chapter_id": chapter_id,
            "chapter_number": chapter_number,
            "status": status,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "trusted_summary": status == "accepted",
        }
        payload.update(extra)
        self._storage.save_chapter_status(self._novel_id, chapter_id, payload)
        return payload

    def _previous_chapter_accepted(self, chapter_number: int) -> bool:
        if chapter_number <= 1:
            return True
        return str(self._load_chapter_status(chapter_number - 1).get("status") or "") == "accepted"

    def _previous_summary_trusted(self, chapter_number: int) -> bool:
        if chapter_number <= 1:
            return True
        status = self._load_chapter_status(chapter_number - 1)
        summary = self._storage.load_summary(self._novel_id, f"ch_{chapter_number - 1:03d}") if self._storage else None
        return bool(summary) and bool(status.get("trusted_summary"))

    def _infer_hard_fail_codes(
        self,
        chapter_number: int,
        content: str,
        issues: list[dict[str, Any]] | None = None,
        stage_contract: dict[str, Any] | None = None,
    ) -> list[str]:
        codes: list[str] = []
        lowered = str(content or "")
        contract = stage_contract or self._get_stage_contract(chapter_number)

        for term in contract.get("reveal_blacklist") or []:
            if term and term in lowered:
                codes.append("forbidden_reveal")
                break
        for issue in issues or []:
            issue_type = str(issue.get("issue_type") or "").lower()
            description = str(issue.get("description") or "")
            severity = str(issue.get("severity") or "").lower()
            if severity != "error":
                continue
            if "bridge" in issue_type or "承接" in description:
                codes.append("bridge_break")
            if "ontology" in issue_type or "意识态" in description or "实体" in description:
                codes.append("ontology_violation")
            if "institution" in issue_type or "机构" in description or "职位" in description:
                codes.append("institution_invention")
            if "reveal" in issue_type or "1793" in description or "鸦片战争" in description or "海禁" in description:
                codes.append("forbidden_reveal")
            if severity == "error":
                codes.append("stage_violation")

        return list(dict.fromkeys(code for code in codes if code))

    def _consistency_has_blocking_issues(self, check_data: dict[str, Any] | None) -> bool:
        if not isinstance(check_data, dict):
            return False
        issues = check_data.get("issues") or []
        for issue in issues:
            if not isinstance(issue, dict):
                continue
            if str(issue.get("severity") or "").lower() in {"high", "error", "blocking", "critical"}:
                return True
        return False

    def _is_institution_guard_term(self, term: str) -> bool:
        normalized = str(term or "").strip()
        if not normalized:
            return False
        if len(normalized) >= 3:
            return True
        return bool(re.search(r"(局|司|部|署|院|科|处|府|会|中心)$", normalized))

    def _segment_hard_violations(
        self,
        segment_packet: dict[str, Any],
        content: str,
    ) -> list[str]:
        text = str(content or "")
        segment = segment_packet.get("segment") or {}
        contract = segment_packet.get("stage_contract") or {}
        is_final_segment = int(segment_packet.get("segment_index") or 0) == int(segment_packet.get("segment_count") or 0)
        is_first_segment = int(segment_packet.get("segment_index") or 0) <= 1
        hits: list[str] = []
        for group in ("reveal_blacklist",):
            for term in contract.get(group) or []:
                if term and term in text:
                    hits.append(term)
        ending_hook = str(segment_packet.get("ending_hook") or "").strip()
        stop_cues = [str(item).strip() for item in (contract.get("hard_stop_cues") or []) if str(item).strip()]
        draft_mode = str(segment_packet.get("draft_mode") or "")
        enforce_premature_hook_guard = draft_mode != "split_halves"
        if enforce_premature_hook_guard and is_first_segment and not is_final_segment:
            for cue in stop_cues:
                if cue in text:
                    hits.append("__premature_boundary_cue__")
                    break
        if ending_hook and enforce_premature_hook_guard and is_first_segment and not is_final_segment and ending_hook in text:
            hits.append("__premature_ending_hook__")
        target_words = int(segment.get("target_words") or 0)
        if target_words and draft_mode != "split_halves":
            segment_role = str(segment.get("segment_role") or "")
            if is_final_segment and segment_role == "ending_hook":
                max_chars = max(420, int(target_words * 1.6))
            elif is_final_segment:
                max_chars = max(680, int(target_words * 1.35))
            else:
                max_chars = max(760, int(target_words * 1.45))
            if self._count_story_chars(text) > max_chars:
                hits.append("__segment_length_overrun__")
        if (
            contract.get("hard_stop_at_outline_hook")
            and is_final_segment
        ):
            if ending_hook and ending_hook not in text:
                hits.append("__missing_ending_hook__")
            hits.extend(
                self._outline_boundary_fail_codes(
                    text,
                    {
                        "ending_hook": ending_hook,
                        "stage_contract": contract,
                    },
                )
            )
        return list(dict.fromkeys(hits))

    def _clamp_to_outline_hook(
        self,
        chapter_number: int,
        content: str,
        runtime_packet: dict[str, Any],
    ) -> str:
        stage_contract = runtime_packet.get("stage_contract") or self._get_stage_contract(chapter_number)
        if not stage_contract.get("hard_stop_at_outline_hook"):
            return content

        ending_hook = str(runtime_packet.get("ending_hook") or "").strip()
        cues = [str(item).strip() for item in (stage_contract.get("hard_stop_cues") or []) if str(item).strip()]
        if ending_hook:
            cues.append(ending_hook)

        text = str(content or "")
        cut_at = -1
        matched = ""
        for cue in dict.fromkeys(cues):
            pos = text.rfind(cue)
            if pos != -1 and pos + len(cue) > cut_at:
                cut_at = pos + len(cue)
                matched = cue
        if cut_at == -1:
            return text.strip()

        terminal = ending_hook or matched
        if not terminal:
            return text[:cut_at].strip()

        terminal_start = text.rfind(terminal, 0, cut_at)
        if terminal_start == -1 and matched:
            terminal = matched
            terminal_start = text.rfind(terminal, 0, cut_at)

        prefix = text[:terminal_start].rstrip() if terminal_start != -1 else text[:cut_at].rstrip()
        if prefix and not prefix.endswith(("\u3002", "\uff01", "\uff1f", ".", "!", "?", "\u201d", "\"", "'", "\u2019")):
            prefix += "\u3002"

        if prefix:
            return f"{prefix}\n\n{terminal}".strip()
        return terminal.strip()

    def _outline_boundary_fail_codes(
        self,
        content: str,
        runtime_packet: dict[str, Any],
    ) -> list[str]:
        stage_contract = runtime_packet.get("stage_contract") or {}
        if not stage_contract.get("hard_stop_at_outline_hook"):
            return []

        ending_hook = str(runtime_packet.get("ending_hook") or "").strip()
        if not ending_hook:
            return []

        text = str(content or "").strip()
        if not text:
            return ["outline_boundary_missing"]

        hook_pos = text.rfind(ending_hook)
        if hook_pos == -1:
            return ["outline_boundary_missing"]

        suffix = text[hook_pos + len(ending_hook):].strip()
        if suffix:
            return ["outline_boundary_overrun"]
        return []

    def _get_chapter_shape_bias(self, chapter_number: int) -> dict[str, Any]:
        profile = self._ensure_director_profile()
        bias_map = profile.get("chapter_shape_bias") or {}
        if not isinstance(bias_map, dict):
            return {}
        direct = bias_map.get(str(chapter_number)) or bias_map.get(chapter_number)
        return direct if isinstance(direct, dict) else {}

    def _default_director_constraints(self) -> dict[str, Any]:
        return {
            "preserve_segment_boundaries": False,
            "postprocess_mode": "full",  # full | audit_only
            "allow_consistency_rewrite": True,
            "disable_disruptor_reflow": False,
            "bridge_source_mode": "outline_first",  # outline_first | generated_first
            "strict_detail_ledger": True,
            "max_new_details_per_segment": 2,
            "max_new_named_nouns_per_segment": 1,
            "previous_segment_tail_chars": 220,
            "recent_summary_count": 2,
        }

    def _get_director_constraints(self) -> dict[str, Any]:
        profile = self._ensure_director_profile()
        constraints = dict(self._default_director_constraints())
        configured = profile.get("director_constraints") or {}
        if isinstance(configured, dict):
            constraints.update(configured)
        return constraints

    def _build_detail_ledger(
        self,
        chapter_number: int,
        outline: ChapterOutline,
        reveal_rule: dict[str, Any],
        bridge_interface: dict[str, Any],
        roles: list[str],
    ) -> dict[str, Any]:
        constraints = self._get_director_constraints()
        must_use: list[DetailAnchor] = []
        allowed: list[DetailAnchor] = []
        seen_keys: set[str] = set()

        def add_anchor(bucket: list[DetailAnchor], detail_key: str, detail_type: str, content: str, source: str, pressure_role: str, reusable: bool = True) -> None:
            content_clean = str(content or "").strip()
            key_clean = str(detail_key or "").strip()
            if not content_clean or not key_clean or key_clean in seen_keys:
                return
            seen_keys.add(key_clean)
            bucket.append(
                DetailAnchor(
                    detail_key=key_clean,
                    detail_type=detail_type,
                    content=content_clean,
                    source=source,
                    pressure_role=pressure_role,
                    reusable=reusable,
                )
            )

        summary_bits = self._split_outline_summary_bits(outline.summary or "", max_chunks=4)
        for idx, bit in enumerate(summary_bits[:3], start=1):
            add_anchor(
                must_use if idx <= 2 else allowed,
                f"summary_{idx}",
                "process" if idx == 1 else "concept",
                bit,
                "outline",
                "chapter_summary",
            )
        if outline.cliffhanger:
            add_anchor(
                allowed,
                "outline_cliffhanger",
                "process",
                outline.cliffhanger,
                "outline",
                "ending_state",
                reusable=False,
            )

        if bridge_interface.get("entry_action"):
            add_anchor(
                must_use,
                "entry_action",
                "process",
                bridge_interface.get("entry_action", ""),
                "bridge",
                "opening_pressure",
            )
        for idx, item in enumerate((bridge_interface.get("must_answer_in_first_segment") or [])[:2], start=1):
            add_anchor(
                must_use,
                f"bridge_q_{idx}",
                "relation",
                item,
                "bridge",
                "opening_answer",
                reusable=False,
            )

        mission = reveal_rule.get("chapter_mission") or ""
        if mission:
            add_anchor(
                allowed,
                "chapter_mission",
                "process",
                mission,
                "reveal_rule",
                "mission",
            )
        contradiction = reveal_rule.get("deep_contradiction") or ""
        if contradiction:
            add_anchor(
                allowed,
                "deep_contradiction",
                "concept",
                contradiction,
                "reveal_rule",
                "pressure_core",
            )

        segment_details: dict[str, list[dict[str, Any]]] = {}
        base_anchor_pool = must_use + allowed
        used_detail_keys: set[str] = set()
        role_priority = {
            "hook": {"opening_pressure", "chapter_summary", "process"},
            "observation": {"concept", "pressure_core", "chapter_summary"},
            "procedure": {"mission", "process", "opening_answer"},
            "dialogue_pressure": {"relation", "opening_answer", "process"},
            "conflict_turn": {"pressure_core", "mission", "concept"},
            "mechanism_drop": {"concept", "mission", "pressure_core"},
            "aftertaste": {"concept", "pressure_core"},
            "ending_hook": {"ending_state", "mission", "process", "chapter_summary"},
        }
        for idx, role in enumerate(roles, start=1):
            segment_id = f"seg_{idx:02d}"
            selected: list[DetailAnchor] = []
            preferred_tags = role_priority.get(role, set())
            if idx == 1 and must_use:
                first_anchor = next((anchor for anchor in must_use if anchor.detail_key not in used_detail_keys), None)
                if first_anchor:
                    selected.append(first_anchor)
                    used_detail_keys.add(first_anchor.detail_key)
            if role == "ending_hook":
                ending_anchor = next(
                    (
                        anchor
                        for anchor in base_anchor_pool
                        if anchor.detail_key not in used_detail_keys
                        and anchor.pressure_role == "ending_state"
                    ),
                    None,
                )
                if ending_anchor and ending_anchor not in selected:
                    selected.append(ending_anchor)
                    used_detail_keys.add(ending_anchor.detail_key)
            role_match = next(
                (
                    anchor
                    for anchor in base_anchor_pool
                    if anchor.detail_key not in used_detail_keys
                    and (
                        anchor.pressure_role in preferred_tags
                        or anchor.detail_type in preferred_tags
                        or role in anchor.pressure_role
                    )
                ),
                None,
            )
            if role_match and role_match not in selected:
                selected.append(role_match)
                used_detail_keys.add(role_match.detail_key)
            if not selected and base_anchor_pool:
                fallback = next(
                    (anchor for anchor in base_anchor_pool if anchor.detail_key not in used_detail_keys),
                    base_anchor_pool[min(idx - 1, len(base_anchor_pool) - 1)],
                )
                selected.append(fallback)
                used_detail_keys.add(fallback.detail_key)
            segment_details[segment_id] = [anchor.model_dump() for anchor in selected[:1]]

        forbidden_details = list(reveal_rule.get("forbidden_reveals") or [])
        ledger = DetailLedger(
            chapter_number=chapter_number,
            chapter_title=outline.title,
            must_use_details=must_use[:3],
            allowed_details=allowed[:2],
            forbidden_details=forbidden_details,
            segment_details=segment_details,
            max_new_details_per_segment=int(constraints.get("max_new_details_per_segment", 2) or 2),
            max_new_named_nouns_per_segment=int(constraints.get("max_new_named_nouns_per_segment", 1) or 1),
        )
        return ledger.model_dump()

    def _default_segment_style_cards(self) -> dict[str, Any]:
        return {
            "cool_narration": {
                "style_slot": "cool_narration",
                "tone": "cool",
                "goals": [
                    "冷静叙述当前场面",
                    "奇观后尽快回到制度、工位、动作或风险",
                ],
                "hard_limits": {
                    "max_metaphor_markers": 3,
                    "max_emdash_pairs": 2,
                    "max_reflection_points": 1,
                },
                "preferred_moves": ["动作承托", "物件落地", "短反思"],
                "forbidden_moves": ["长篇解释", "报告腔总括"],
            },
            "plain_dialogue": {
                "style_slot": "plain_dialogue",
                "tone": "plain_spoken",
                "goals": [
                    "对白有活人感和角色差分",
                    "用关系和压力推进信息，不把对白写成讲义",
                ],
                "hard_limits": {
                    "max_explanation_lines": 1,
                    "max_emdash_pairs": 1,
                },
                "preferred_moves": ["短句", "打断", "留白"],
                "forbidden_moves": ["标准答案式对白", "连续意义解释"],
            },
            "hard_procedure": {
                "style_slot": "hard_procedure",
                "tone": "procedural",
                "goals": [
                    "把流程、权限、岗位和制度写硬",
                    "抽象设定必须落在表格、门禁、档案、日志等承托物上",
                ],
                "hard_limits": {
                    "max_metaphor_markers": 1,
                    "max_reflection_points": 0,
                },
                "preferred_moves": ["流程阻碍", "物件细节", "工位感"],
                "forbidden_moves": ["宏大抒情", "长句铺陈"],
            },
            "pressure_turn": {
                "style_slot": "pressure_turn",
                "tone": "compressed",
                "goals": [
                    "句长收紧",
                    "让冲突在动作和对白里转弯",
                ],
                "hard_limits": {
                    "max_explanation_lines": 0,
                    "max_emdash_pairs": 1,
                },
                "preferred_moves": ["短动作", "短对白", "硬转折"],
                "forbidden_moves": ["总结句", "价值判断先行"],
            },
            "aftertaste": {
                "style_slot": "aftertaste",
                "tone": "restrained",
                "goals": [
                    "只留下短余味",
                    "让下一章接口清楚，但不预讲主题答案",
                ],
                "hard_limits": {
                    "max_reflection_points": 1,
                    "max_chars_per_reflection": 60,
                },
                "preferred_moves": ["余味", "动作收口", "钩子"],
                "forbidden_moves": ["长解释", "哲理总结"],
            },
        }

    def _default_generation_freeze(self) -> dict[str, Any]:
        return {
            "active": False,
            "stale_all_briefs": False,
            "stale_chapters": [],
            "reason": "",
            "locked_after_outline_discussion": False,
        }

    def _load_generation_freeze(self) -> dict[str, Any]:
        assert self._storage is not None
        manifest = self._storage.load_generation_freeze(self._novel_id) or {}
        if not isinstance(manifest, dict):
            manifest = {}
        merged = self._default_generation_freeze()
        merged.update(manifest)
        return merged

    def _save_generation_freeze(self, manifest: dict[str, Any]) -> None:
        assert self._storage is not None
        payload = self._default_generation_freeze()
        payload.update(manifest)
        self._storage.save_generation_freeze(self._novel_id, payload)

    async def activate_restart_freeze(self, reason: str = "director_4_restart") -> SkillResult:
        self._ensure_init()
        freeze = self._load_generation_freeze()
        freeze.update(
            {
                "active": True,
                "stale_all_briefs": True,
                "reason": reason,
                "locked_after_outline_discussion": False,
            }
        )
        self._save_generation_freeze(freeze)
        return SkillResult(
            success=True,
            content=json.dumps(freeze, ensure_ascii=False, indent=2),
            data=freeze,
        )

    async def plan_reveal_ladder(
        self,
        start_chapter: int = 1,
        end_chapter: int = 20,
    ) -> SkillResult:
        self._ensure_init()
        assert self._storage is not None

        if end_chapter < start_chapter:
            start_chapter, end_chapter = end_chapter, start_chapter

        profile = self._ensure_director_profile()
        existing_rules = profile.get("reveal_ladder") or []
        keep_rules = [
            item for item in existing_rules
            if isinstance(item, dict)
            and not (start_chapter <= int(item.get("chapter_number", -1)) <= end_chapter)
        ]

        planned_rules: list[dict[str, Any]] = []
        for chapter_number in range(start_chapter, end_chapter + 1):
            outline = self._get_outline(chapter_number)
            brief = self._load_brief_payload(chapter_number)
            chapter_title = (
                brief.get("chapter_title")
                or brief.get("title")
                or getattr(outline, "title", "")
                or f"Chapter {chapter_number}"
            )
            chapter_mission = brief.get("chapter_mission") or (
                str(getattr(outline, "summary", "")).split("。")[0].strip()
                if outline else ""
            )
            allowed_reveals = list(dict.fromkeys(brief.get("allowed_reveals") or []))
            if len(allowed_reveals) > 1:
                allowed_reveals = allowed_reveals[:1]
            forbidden_reveals = list(
                dict.fromkeys((brief.get("forbidden_reveals") or []) + self._default_reveal_forbidden_terms(chapter_number))
            )
            planned_rules.append(
                {
                    "chapter_number": chapter_number,
                    "chapter_title": chapter_title,
                    "allowed_reveals": allowed_reveals,
                    "forbidden_reveals": forbidden_reveals,
                    "chapter_mission": chapter_mission,
                    "deep_contradiction": brief.get("deep_contradiction", ""),
                    "unsaid_truth": brief.get("unsaid_truth", ""),
                    "depth_carrier": brief.get("depth_carrier", ""),
                }
            )

        merged_rules = keep_rules + planned_rules
        merged_rules.sort(key=lambda item: int(item.get("chapter_number", 0)))
        profile["reveal_ladder"] = merged_rules
        self._storage.save_director_profile(self._novel_id, profile)

        return SkillResult(
            success=True,
            content=json.dumps(
                {
                    "novel_id": self._novel_id,
                    "range": [start_chapter, end_chapter],
                    "planned_rules": planned_rules,
                    "total_rules": len(merged_rules),
                },
                ensure_ascii=False,
                indent=2,
            ),
            data={
                "novel_id": self._novel_id,
                "range": [start_chapter, end_chapter],
                "planned_rules": planned_rules,
                "total_rules": len(merged_rules),
            },
        )

    def _get_reveal_rule(self, chapter_number: int) -> dict[str, Any]:
        profile = self._ensure_director_profile()
        reveal_rules = profile.get("reveal_ladder") or []
        return next(
            (
                item for item in reveal_rules
                if isinstance(item, dict) and int(item.get("chapter_number", -1)) == chapter_number
            ),
            {},
        )

    def _recent_shape_signatures(self, chapter_number: int, lookback: int = 3) -> list[str]:
        assert self._storage is not None
        signatures: list[str] = []
        for prev in range(max(1, chapter_number - lookback), chapter_number):
            chapter_id = f"ch_{prev:03d}"
            payload = self._storage.load_chapter_shape(self._novel_id, chapter_id) or {}
            signature = str(payload.get("shape_signature") or "").strip()
            if signature:
                signatures.append(signature)
        return signatures

    def _build_shape_signature(self, chapter_type: str, roles: list[str]) -> str:
        base = f"{chapter_type}|{'-'.join(roles)}"
        digest = hashlib.md5(base.encode("utf-8")).hexdigest()[:8]
        return f"{chapter_type}:{'-'.join(roles)}:{digest}"

    def _contains_any(self, text: str, keywords: list[str]) -> bool:
        return any(keyword in text for keyword in keywords)

    def _infer_chapter_type(self, chapter_number: int, outline: ChapterOutline | None) -> str:
        summary = ((outline.summary if outline else "") or "").lower()
        title = ((outline.title if outline else "") or "").lower()
        text = f"{title} {summary}"
        if any(token in text for token in ["报到", "规则", "录用", "规范", "额度", "监察"]):
            return "procedure"
        if any(token in text for token in ["观察", "第一课", "黄河", "草原", "结构图", "系统设计"]):
            return "observation"
        if any(token in text for token in ["夜谈", "老友", "面试", "欧洲局"]):
            return "dialogue_pressure"
        if any(token in text for token in ["异动", "反冲", "选择", "暗涌"]):
            return "conflict_turn"
        if chapter_number <= 5 or any(token in text for token in ["光脉", "七脉", "灰廊"]):
            return "wonder_contact"
        return "mixed"

    def _pick_segment_roles(
        self,
        chapter_type: str,
        chapter_number: int,
        outline: ChapterOutline | None,
        recent_signatures: list[str],
    ) -> list[str]:
        bias = self._get_chapter_shape_bias(chapter_number)
        forced_roles = bias.get("preferred_roles")
        if isinstance(forced_roles, list) and forced_roles:
            cleaned_roles = [str(role).strip() for role in forced_roles if str(role).strip()]
            if cleaned_roles:
                return self._compress_roles_for_elastic_plan(
                    chapter_type,
                    chapter_number,
                    outline,
                    cleaned_roles[:9],
                )

        title = ((outline.title if outline else "") or "").lower()
        summary = ((outline.summary if outline else "") or "").lower()
        text = f"{title} {summary}"
        variants_by_type = {
            "procedure": [
                ["hook", "procedure", "dialogue_pressure", "mechanism_drop", "aftertaste", "ending_hook"],
                ["hook", "observation", "procedure", "dialogue_pressure", "mechanism_drop", "aftertaste", "ending_hook"],
                ["hook", "procedure", "observation", "dialogue_pressure", "conflict_turn", "aftertaste", "ending_hook"],
            ],
            "observation": [
                ["hook", "observation", "observation", "mechanism_drop", "aftertaste", "ending_hook"],
                ["hook", "observation", "dialogue_pressure", "observation", "aftertaste", "ending_hook"],
                ["hook", "observation", "mechanism_drop", "dialogue_pressure", "aftertaste", "ending_hook"],
                ["hook", "observation", "observation", "conflict_turn", "aftertaste", "ending_hook"],
            ],
            "dialogue_pressure": [
                ["hook", "dialogue_pressure", "conflict_turn", "dialogue_pressure", "aftertaste", "ending_hook"],
                ["hook", "observation", "dialogue_pressure", "conflict_turn", "aftertaste", "ending_hook"],
                ["hook", "dialogue_pressure", "mechanism_drop", "dialogue_pressure", "aftertaste", "ending_hook"],
            ],
            "conflict_turn": [
                ["hook", "observation", "dialogue_pressure", "conflict_turn", "aftertaste", "ending_hook"],
                ["hook", "dialogue_pressure", "observation", "conflict_turn", "aftertaste", "ending_hook"],
                ["hook", "observation", "conflict_turn", "dialogue_pressure", "aftertaste", "ending_hook"],
            ],
            "wonder_contact": [
                ["hook", "observation", "mechanism_drop", "dialogue_pressure", "aftertaste", "ending_hook"],
                ["hook", "observation", "dialogue_pressure", "mechanism_drop", "aftertaste", "ending_hook"],
                ["hook", "observation", "mechanism_drop", "aftertaste", "ending_hook"],
            ],
            "mixed": [
                ["hook", "observation", "dialogue_pressure", "mechanism_drop", "aftertaste", "ending_hook"],
                ["hook", "observation", "conflict_turn", "dialogue_pressure", "aftertaste", "ending_hook"],
            ],
        }
        variants = [list(item) for item in variants_by_type.get(chapter_type, variants_by_type["mixed"])]
        preferred_index = chapter_number % len(variants)

        if chapter_type == "procedure":
            if self._contains_any(text, ["额度"]):
                preferred_index = min(2, len(variants) - 1)
            elif self._contains_any(text, ["规则", "规范"]):
                preferred_index = min(1, len(variants) - 1)
            elif self._contains_any(text, ["监察", "录用", "干预"]):
                preferred_index = min(2, len(variants) - 1)
        elif chapter_type == "observation":
            if self._contains_any(text, ["系统设计", "结构图"]):
                preferred_index = min(1, len(variants) - 1)
            elif self._contains_any(text, ["草原"]):
                preferred_index = min(3, len(variants) - 1)
            elif self._contains_any(text, ["黄河"]):
                preferred_index = 0
            elif self._contains_any(text, ["七脉"]):
                preferred_index = min(1, len(variants) - 1)
            elif self._contains_any(text, ["第一课", "远古", "观察"]):
                preferred_index = min(2, len(variants) - 1)
        elif chapter_type == "dialogue_pressure":
            if self._contains_any(text, ["夜谈"]):
                preferred_index = min(2, len(variants) - 1)
            elif self._contains_any(text, ["老友", "喝茶"]):
                preferred_index = min(1, len(variants) - 1)
            elif self._contains_any(text, ["欧洲局"]):
                preferred_index = min(2, len(variants) - 1)
        elif chapter_type == "conflict_turn":
            if self._contains_any(text, ["选择", "反冲"]):
                preferred_index = min(1, len(variants) - 1)
        elif chapter_type == "wonder_contact":
            if chapter_number == 1:
                preferred_index = 0
            elif self._contains_any(text, ["灰廊"]):
                preferred_index = min(1, len(variants) - 1)

        roles = list(variants[preferred_index])
        key_scene_count = len(getattr(outline, "key_scenes", []) or [])
        if key_scene_count >= 4:
            roles.insert(-2, "conflict_turn")
        if chapter_number <= 2 and "mechanism_drop" not in roles:
            roles.insert(2, "mechanism_drop")
        seen_prefixes = {sig.rsplit(":", 1)[0] for sig in recent_signatures}
        current_prefix = f"{chapter_type}:{'-'.join(roles)}"
        if current_prefix in seen_prefixes:
            for candidate in variants:
                candidate_prefix = f"{chapter_type}:{'-'.join(candidate)}"
                if candidate_prefix not in seen_prefixes:
                    roles = list(candidate)
                    break
            else:
                if "conflict_turn" not in roles and chapter_type in {"procedure", "observation"}:
                    roles.insert(-2, "conflict_turn")
                elif roles.count("dialogue_pressure") < 2:
                    roles.insert(-2, "dialogue_pressure")
                else:
                    roles.insert(1, "observation")
        return self._compress_roles_for_elastic_plan(
            chapter_type,
            chapter_number,
            outline,
            roles[:9],
        )

    def _compress_roles_for_elastic_plan(
        self,
        chapter_type: str,
        chapter_number: int,
        outline: ChapterOutline | None,
        roles: list[str],
    ) -> list[str]:
        key_scene_count = len(getattr(outline, "key_scenes", []) or [])
        summary = str(getattr(outline, "summary", "") or "")
        complexity = "standard"
        if chapter_number <= 5 or key_scene_count <= 2:
            complexity = "compact"
        elif key_scene_count >= 4 or len(summary) >= 140 or chapter_type in {"conflict_turn", "mixed"}:
            complexity = "expanded"

        max_roles = {
            "compact": 4,
            "standard": 5,
            "expanded": 6,
        }[complexity]
        if chapter_number <= 5:
            max_roles = min(max_roles, 5)

        available = [role for role in roles if role]
        if len(available) <= max_roles:
            return available

        keep_order = {
            "procedure": ["hook", "procedure", "dialogue_pressure", "observation", "conflict_turn", "mechanism_drop", "aftertaste", "ending_hook"],
            "observation": ["hook", "observation", "mechanism_drop", "dialogue_pressure", "conflict_turn", "aftertaste", "ending_hook"],
            "dialogue_pressure": ["hook", "dialogue_pressure", "conflict_turn", "observation", "aftertaste", "ending_hook"],
            "conflict_turn": ["hook", "conflict_turn", "dialogue_pressure", "observation", "aftertaste", "ending_hook"],
            "wonder_contact": ["hook", "observation", "mechanism_drop", "dialogue_pressure", "aftertaste", "ending_hook"],
            "mixed": ["hook", "observation", "dialogue_pressure", "conflict_turn", "mechanism_drop", "aftertaste", "ending_hook"],
        }.get(chapter_type, ["hook", "observation", "dialogue_pressure", "conflict_turn", "mechanism_drop", "aftertaste", "ending_hook"])

        selected: list[str] = []
        if "hook" in available:
            selected.append("hook")
        for role in keep_order:
            if role in {"hook", "ending_hook"}:
                continue
            if role in available and role not in selected:
                selected.append(role)
            if len(selected) >= max_roles - 1:
                break
        if "ending_hook" in available and "ending_hook" not in selected:
            selected.append("ending_hook")

        if "ending_hook" not in selected:
            selected.append("ending_hook")

        compacted = [role for role in selected if role]
        if compacted.count("aftertaste") and len(compacted) <= 4:
            compacted = [role for role in compacted if role != "aftertaste"]
            if "ending_hook" not in compacted:
                compacted.append("ending_hook")
        return compacted[:max_roles]

    def _shape_over_exposition_risk(self, shape: dict[str, Any]) -> str | None:
        roles = [str(seg.get("segment_role") or "") for seg in shape.get("segment_plan") or []]
        explanatory_roles = sum(1 for role in roles if role in {"procedure", "observation", "mechanism_drop"})
        pressure_roles = sum(1 for role in roles if role in {"dialogue_pressure", "conflict_turn"})
        chapter_type = str(shape.get("chapter_type") or "")
        if chapter_type in {"procedure", "observation"} and explanatory_roles >= 4 and pressure_roles <= 1:
            return f"{chapter_type}章解释段偏多，容易滑向说明文"
        if chapter_type == "observation" and roles.count("observation") >= 2 and "dialogue_pressure" not in roles:
            return "观察段过密，缺少关系压力承托"
        if chapter_type == "procedure" and "conflict_turn" not in roles and pressure_roles <= 1:
            return "流程段缺少冲突转折，容易只剩规则说明"
        return None

    def _role_to_style_slot(self, role: str) -> str:
        mapping = {
            "hook": "cool_narration",
            "observation": "cool_narration",
            "procedure": "hard_procedure",
            "dialogue_pressure": "plain_dialogue",
            "conflict_turn": "pressure_turn",
            "mechanism_drop": "hard_procedure",
            "aftertaste": "aftertaste",
            "ending_hook": "aftertaste",
        }
        return mapping.get(role, "cool_narration")

    def _build_bridge_interface(
        self,
        chapter_number: int,
        outline: ChapterOutline | None,
        previous_summary: dict[str, Any] | None,
        previous_ending: str,
    ) -> dict[str, Any]:
        previous_hooks = (previous_summary or {}).get("cliffhangers") or []
        authoritative_hook = self._outline_hook(chapter_number - 1, fallback_to_summary=False) if chapter_number > 1 else ""
        must_answer = [authoritative_hook] if authoritative_hook else previous_hooks[:1]
        entry_state = authoritative_hook or (previous_hooks[0] if previous_hooks else "")
        return {
            "previous_state": entry_state,
            "entry_action": (outline.summary if outline else "").split("。")[0].strip() if outline else "",
            "must_answer_in_first_segment": must_answer,
        }

    def _build_transition_rules(self, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rules: list[dict[str, Any]] = []
        for current, nxt in zip(segments, segments[1:]):
            rules.append(
                ShapeTransitionRule(
                    from_segment_id=current["segment_id"],
                    to_segment_id=nxt["segment_id"],
                    carry_state=current.get("exit_state", ""),
                    must_answer=nxt.get("bridge_questions", []),
                    tone_shift=f"{current.get('style_slot', '')}->{nxt.get('style_slot', '')}",
                ).model_dump()
            )
        return rules

    def _compile_chapter_shape_payload(self, chapter_number: int) -> dict[str, Any]:
        assert self._storage is not None
        outline = self._get_outline(chapter_number)
        if outline is None:
            raise ValueError(f"No outline found for chapter {chapter_number}.")

        brief = self._load_brief_payload(chapter_number)
        reveal_rule = self._get_reveal_rule(chapter_number)
        previous_summary = (
            self._storage.load_summary(self._novel_id, f"ch_{chapter_number - 1:03d}")
            if chapter_number > 1 and self._previous_summary_trusted(chapter_number)
            else {}
        )
        previous_ending = ""
        if chapter_number > 1 and self._previous_chapter_accepted(chapter_number):
            prev_content, _ = self._storage.load_chapter(self._novel_id, f"ch_{chapter_number - 1:03d}")
            previous_ending = (prev_content or "")[-240:]

        chapter_type = self._infer_chapter_type(chapter_number, outline)
        stage_contract = self._get_stage_contract(chapter_number)
        recent_signatures = self._recent_shape_signatures(chapter_number)
        roles = self._pick_segment_roles(chapter_type, chapter_number, outline, recent_signatures)
        density_requirements = brief.get("density_requirements") or {}
        total_target = int(
            brief.get("target_word_count")
            or density_requirements.get("target_word_count")
            or 3400
        )
        total_target = max(3000, min(4000, total_target))
        bridge_interface = self._build_bridge_interface(chapter_number, outline, previous_summary, previous_ending)
        detail_ledger = self._build_detail_ledger(
            chapter_number,
            outline,
            reveal_rule,
            bridge_interface,
            roles,
        )
        fixed_budget = 0
        fixed_targets: dict[int, int] = {}
        for idx, role in enumerate(roles, start=1):
            if role == "ending_hook":
                target = 260 if stage_contract.get("hard_stop_at_outline_hook") else 340
            elif role == "aftertaste":
                target = 320
            else:
                continue
            fixed_targets[idx] = target
            fixed_budget += target

        flexible_indices = [idx for idx in range(1, len(roles) + 1) if idx not in fixed_targets]
        remaining_budget = max(0, total_target - fixed_budget)
        flexible_base = remaining_budget // max(1, len(flexible_indices)) if flexible_indices else 0
        flexible_remainder = remaining_budget - (flexible_base * len(flexible_indices))

        segments: list[dict[str, Any]] = []
        for idx, role in enumerate(roles, start=1):
            goal = ""
            if role == "hook":
                goal = "承接上章状态，迅速建立本章第一压力面。"
            elif role == "observation":
                goal = "让人物在观察中获取信息，但不要把观察写成说明书。"
            elif role == "procedure":
                goal = "把制度、流程、岗位、权限或规则落到现场。"
            elif role == "dialogue_pressure":
                goal = "通过对白推进关系压力和信息不对称。"
            elif role == "conflict_turn":
                goal = "让当前冲突真正转弯，不要只加一句解释。"
            elif role == "mechanism_drop":
                goal = "只投放本章必须知道的机制，不提前讲远期结论。"
            elif role == "aftertaste":
                goal = "留短余味，不做长反思。"
            elif role == "ending_hook":
                goal = "明确交出下一章接口。"
            entry_state = bridge_interface["previous_state"] if idx == 1 else segments[-1]["exit_state"]
            exit_state = f"{role}_done_{idx}"
            must_answer = bridge_interface["must_answer_in_first_segment"] if idx == 1 else []
            segment_id = f"seg_{idx:02d}"
            detail_focus = [
                item.get("detail_key", "")
                for item in detail_ledger.get("segment_details", {}).get(segment_id, [])
                if isinstance(item, dict) and item.get("detail_key")
            ]
            if idx in fixed_targets:
                target_words = fixed_targets[idx]
            else:
                target_words = max(680, flexible_base)
                if flexible_remainder > 0:
                    bump = min(80, flexible_remainder)
                    target_words += bump
                    flexible_remainder -= bump
            segments.append(
                SegmentPlan(
                    segment_id=segment_id,
                    segment_role=role,
                    segment_goal=goal,
                    conflict_payload=self._compact_packet_text(
                        reveal_rule.get("chapter_mission") or outline.summary or "",
                        max_chunks=1,
                        max_chars=28,
                    ),
                    allowed_exposition=(reveal_rule.get("allowed_reveals") or [])[:1],
                    forbidden_moves=[
                        "不要总结主题",
                        "不要提前解释远期设定",
                    ] + (["不要写成模板开场"] if idx == 1 else []),
                    style_slot=self._role_to_style_slot(role),
                    target_words=target_words,
                    entry_state=entry_state,
                    exit_state=exit_state,
                    bridge_questions=must_answer,
                    exposition_budget={
                        "max_explanation_lines": 1 if role in {"procedure", "mechanism_drop"} else 0,
                        "must_attach_to_action": True,
                    },
                    detail_focus=detail_focus,
                ).model_dump()
            )

        shape_signature = self._build_shape_signature(chapter_type, roles)
        anti_template_notes = []
        if recent_signatures:
            anti_template_notes.append("已对最近3章做节奏避重。")
        if len(set(roles[:3])) == 1:
            anti_template_notes.append("开头三段角色相同，需谨防模板感。")

        payload = ChapterShape(
            chapter_number=chapter_number,
            chapter_title=outline.title,
            chapter_type=chapter_type,
            shape_signature=shape_signature,
            true_conflict=reveal_rule.get("deep_contradiction") or reveal_rule.get("chapter_mission") or outline.summary,
            reveal_cap=max(1, len(reveal_rule.get("allowed_reveals") or [])),
            opening_interface=bridge_interface,
            ending_interface={
                "must_deliver_next_hook": True,
                "target_hook": self._minimal_hook_text(
                    self._outline_hook(chapter_number, fallback_to_summary=False)
                    or self._first_sentence(reveal_rule.get("chapter_mission") or outline.summary)
                ),
            },
            segment_plan=segments,
            transition_rules=self._build_transition_rules(segments),
            anti_template_notes=anti_template_notes,
            detail_ledger=detail_ledger,
        ).model_dump()
        self._storage.save_chapter_shape(self._novel_id, f"ch_{chapter_number:03d}", payload)
        return payload

    def _first_sentence(self, text: str) -> str:
        cleaned = str(text or "").strip()
        if not cleaned:
            return ""
        for sep in ("。", "\n", "！", "？"):
            if sep in cleaned:
                return cleaned.split(sep)[0].strip()
        return cleaned

    def _minimal_hook_text(self, text: str) -> str:
        cleaned = " ".join(str(text or "").split())
        if not cleaned:
            return ""
        return self._first_sentence(cleaned)

    def _minimal_bridge_contract(
        self,
        chapter_number: int,
        bridge_contract: dict[str, Any] | None,
        outline: ChapterOutline | None,
    ) -> dict[str, Any]:
        normalized = self._normalize_bridge_contract(chapter_number, bridge_contract)
        authoritative_hook = str(normalized.get("authoritative_previous_hook") or "").strip()
        entry_action = self._compact_packet_text(
            self._first_sentence(getattr(outline, "summary", "") or ""),
            max_chunks=1,
            max_chars=26,
        )
        payload: dict[str, Any] = {
            "authoritative_previous_hook": authoritative_hook,
            "must_answer": [authoritative_hook] if authoritative_hook else [],
            "entry_action": entry_action,
        }
        return payload

    def _slim_detail_ledger(
        self,
        detail_ledger: dict[str, Any],
        segment_plan: list[dict[str, Any]] | list[Any],
    ) -> dict[str, Any]:
        must_use = list(detail_ledger.get("must_use_details") or [])[:3]
        allowed = list(detail_ledger.get("allowed_details") or [])[:2]
        segment_details = detail_ledger.get("segment_details") or {}
        slim_segment_details: dict[str, list[Any]] = {}
        for segment in segment_plan or []:
            if not isinstance(segment, dict):
                continue
            segment_id = str(segment.get("segment_id") or "").strip()
            if not segment_id:
                continue
            slim_segment_details[segment_id] = list(segment_details.get(segment_id) or [])[:1]
        return {
            "must_use_details": must_use,
            "allowed_details": allowed,
            "forbidden_details": list(detail_ledger.get("forbidden_details") or []),
            "segment_details": slim_segment_details,
            "max_new_details_per_segment": int(detail_ledger.get("max_new_details_per_segment", 2) or 2),
            "max_new_named_nouns_per_segment": int(detail_ledger.get("max_new_named_nouns_per_segment", 1) or 1),
        }

    def _build_required_detail_list(self, detail_ledger: dict[str, Any]) -> list[dict[str, Any]]:
        required = list(detail_ledger.get("must_use_details") or [])
        allowed = list(detail_ledger.get("allowed_details") or [])
        kept: list[dict[str, Any]] = []
        seen_texts: set[str] = set()
        for item in required + allowed:
            if not isinstance(item, dict):
                continue
            content = self._compact_packet_text(str(item.get("content") or ""))
            normalized = re.sub(r"\s+", "", content)
            if not normalized or normalized in seen_texts:
                continue
            seen_texts.add(normalized)
            payload = dict(item)
            payload["content"] = content
            kept.append(payload)
            if len(kept) >= 5:
                break
        return kept

    def _compact_packet_text(self, text: str, max_chunks: int = 2, max_chars: int = 44) -> str:
        raw = str(text or "").strip()
        if not raw:
            return ""
        cleaned = (
            raw.replace("——", "，")
            .replace("—", "，")
            .replace("--", "，")
            .replace("……", "，")
        )
        parts = [
            piece.strip(" ，,。；;：:\n\r\t")
            for piece in re.split(r"[。！？；;：:\n\r]", cleaned)
            if piece.strip(" ，,。；;：:\n\r\t")
        ]
        if not parts:
            return raw[:max_chars].strip()
        compact = "，".join(parts[:max_chunks]).strip(" ，,。；;：:")
        if len(compact) > max_chars:
            compact = compact[:max_chars].rstrip(" ，,。；;：:")
        return compact

    def _split_outline_summary_bits(self, text: str, max_chunks: int = 4) -> list[str]:
        raw = str(text or "").strip()
        if not raw:
            return []
        normalized = (
            raw.replace("\r\n", "\n")
            .replace("——", "。")
            .replace("—", "。")
            .replace("……", "。")
        )
        pieces = [
            piece.strip(" ，,。；;：:\n\r\t")
            for piece in re.split(r"[。！？；;：:\n\r]+", normalized)
            if piece.strip(" ，,。；;：:\n\r\t")
        ]
        return pieces[:max_chunks]

    def _build_minimal_voice_anchor(
        self,
        chapter_number: int,
        brief: dict[str, Any],
        outline: ChapterOutline | None,
        voice_bible: dict[str, Any],
    ) -> dict[str, Any]:
        involved = list(getattr(outline, "involved_characters", []) or [])
        character_notes = brief.get("character_notes") or {}
        pov_name = "席德"
        if pov_name not in voice_bible and involved:
            pov_name = str(involved[0])
        counterparty = ""
        for name in involved:
            if str(name) != pov_name:
                counterparty = str(name)
                break
        reminders = (brief.get("novel_constraints") or {}).get("character_voice_reminders") or {}
        payload = {
            "pov_voice": {
                "name": pov_name,
                "speech_pattern": ((voice_bible.get(pov_name) or {}).get("speech_pattern") or ""),
                "sentence_length": ((voice_bible.get(pov_name) or {}).get("sentence_length") or ""),
                "emotional_expression": ((voice_bible.get(pov_name) or {}).get("emotional_expression") or ""),
            },
            "scene_voice_reminders": {
                pov_name: reminders.get(pov_name) or (character_notes.get(pov_name, {}) or {}).get("voice", ""),
            },
        }
        if counterparty:
            payload["active_counterparty_voice"] = {
                "name": counterparty,
                "speech_pattern": ((voice_bible.get(counterparty) or {}).get("speech_pattern") or ""),
                "sentence_length": ((voice_bible.get(counterparty) or {}).get("sentence_length") or ""),
                "emotional_expression": ((voice_bible.get(counterparty) or {}).get("emotional_expression") or ""),
            }
            if reminders.get(counterparty):
                payload["scene_voice_reminders"][counterparty] = reminders.get(counterparty)
        return payload

    def _choose_draft_mode(self, chapter_number: int, segment_plan: list[dict[str, Any]] | list[Any]) -> str:
        segment_count = len(segment_plan or [])
        if chapter_number <= 20 and segment_count >= 4:
            return "split_halves"
        return "single_pass"

    def _outline_hook(self, chapter_number: int, fallback_to_summary: bool = True) -> str:
        outline = self._get_outline(chapter_number)
        if outline is None:
            return ""
        hook = str(getattr(outline, "cliffhanger", "") or "").strip()
        if hook:
            return hook
        if fallback_to_summary:
            return self._first_sentence(getattr(outline, "summary", "") or "")
        return ""

    def _normalize_bridge_contract(
        self,
        chapter_number: int,
        bridge_contract: dict[str, Any] | None,
    ) -> dict[str, Any]:
        contract = dict(bridge_contract or {})
        constraints = self._get_director_constraints()
        source_mode = str(constraints.get("bridge_source_mode") or "outline_first").strip() or "outline_first"
        previous_outline_hook = self._outline_hook(chapter_number - 1, fallback_to_summary=False) if chapter_number > 1 else ""
        previous_hook = str(contract.get("previous_hook") or "").strip()
        summary_hook = str(contract.get("summary_hook") or "").strip()
        authoritative_hook = str(contract.get("authoritative_previous_hook") or "").strip()

        if source_mode == "outline_first":
            authoritative_hook = previous_outline_hook or authoritative_hook or previous_hook or summary_hook
        else:
            authoritative_hook = authoritative_hook or previous_hook or previous_outline_hook or summary_hook

        if authoritative_hook:
            contract["authoritative_previous_hook"] = authoritative_hook
        if previous_outline_hook:
            contract["previous_outline_hook"] = previous_outline_hook
        contract["bridge_source_mode"] = source_mode

        # In outline-first mode, do not trust generated previous-ending excerpts by default.
        if source_mode == "outline_first":
            contract["previous_end_excerpt"] = ""
        else:
            contract["previous_end_excerpt"] = str(contract.get("previous_end_excerpt") or "").strip()
        return contract

    def _render_bridge_contract(self, bridge_contract: dict[str, Any] | None) -> str:
        contract = bridge_contract or {}
        lines: list[str] = []
        authoritative_hook = str(contract.get("authoritative_previous_hook") or "").strip()
        if authoritative_hook:
            lines.append(f"上章权威接口：{authoritative_hook}")
        summary_hook = str(contract.get("summary_hook") or "").strip()
        if summary_hook and summary_hook != authoritative_hook:
            lines.append(f"读者当前挂点：{summary_hook}")
        excerpt = str(contract.get("previous_end_excerpt") or "").strip()
        if excerpt:
            lines.append(f"上章末态摘录：{excerpt}")
        enforcement = str(contract.get("enforcement_note") or "").strip()
        if enforcement:
            lines.append(f"执行要求：{enforcement}")
        if stage_contract.get("hard_stop_at_outline_hook") and segment_index == segment_count:
            lines.extend(
                [
                    "",
                    "FINAL SEGMENT HARD LOCK:",
                    "- Keep this segment short: 180-320 Chinese characters.",
                    "- Only compress the current dying scene into the outline hook.",
                    "- Do not introduce any second-stage space, system window, institution, recruitment flow, observer identity, grid, preload, or afterlife process.",
                    "- The moment the screen-tree lights up, stop immediately.",
                ]
            )
        return "\n".join(lines)
        return payload

    async def compile_chapter_shape(self, chapter_number: int) -> SkillResult:
        self._ensure_init()
        assert self._storage is not None
        payload = self._compile_chapter_shape_payload(chapter_number)
        self._storage.save_chapter_shape(self._novel_id, f"ch_{chapter_number:03d}", payload)
        return SkillResult(success=True, content=json.dumps(payload, ensure_ascii=False, indent=2), data=payload)

    def _load_chapter_shape(self, chapter_number: int) -> dict[str, Any]:
        assert self._storage is not None
        chapter_id = f"ch_{chapter_number:03d}"
        payload = self._storage.load_chapter_shape(self._novel_id, chapter_id) or {}
        if payload and payload.get("detail_ledger"):
            return payload
        payload = self._compile_chapter_shape_payload(chapter_number)
        self._storage.save_chapter_shape(self._novel_id, chapter_id, payload)
        return payload

    def _brief_staleness_report(
        self,
        chapter_number: int,
        brief_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        outline = self._get_outline(chapter_number)
        brief = brief_payload or self._load_brief_payload(chapter_number)
        freeze = self._load_generation_freeze()
        reveal_rule = self._get_reveal_rule(chapter_number)
        reasons: list[str] = []

        if not brief:
            reasons.append("brief_missing")
        if freeze.get("stale_all_briefs"):
            reasons.append("restart_freeze_active")
        stale_chapters = {int(item) for item in freeze.get("stale_chapters") or [] if str(item).isdigit()}
        if chapter_number in stale_chapters:
            reasons.append("chapter_marked_stale")
        if brief and outline is not None:
            brief_title = str(brief.get("chapter_title") or brief.get("title") or "").strip()
            if brief_title and brief_title != outline.title:
                reasons.append("outline_title_changed")
            mission = str(brief.get("chapter_mission") or "").strip()
            reveal_mission = str(reveal_rule.get("chapter_mission") or "").strip()
            if mission and reveal_mission and mission != reveal_mission:
                reasons.append("chapter_mission_changed")
            allowed = list(brief.get("allowed_reveals") or [])
            if allowed != list(reveal_rule.get("allowed_reveals") or allowed):
                reasons.append("reveal_rule_changed")
            if outline.summary and mission and mission not in outline.summary and outline.summary[:12] not in mission:
                reasons.append("outline_summary_drift")

        return {
            "stale": bool(reasons),
            "reasons": reasons,
        }

    async def get_generation_readiness(self, chapter_number: int) -> SkillResult:
        self._ensure_init()
        assert self._storage is not None
        outline = self._get_outline(chapter_number)
        brief = self._load_brief_payload(chapter_number)
        shape_payload = self._storage.load_chapter_shape(self._novel_id, f"ch_{chapter_number:03d}") or {}
        profile = self._ensure_director_profile()
        reveal_rule = self._get_reveal_rule(chapter_number)
        stale = self._brief_staleness_report(chapter_number, brief)
        previous_status = self._load_chapter_status(chapter_number - 1) if chapter_number > 1 else {
            "status": "accepted",
            "trusted_summary": True,
        }
        previous_summary_trusted = self._previous_summary_trusted(chapter_number)

        checks = {
            "outline_present": outline is not None,
            "brief_present": bool(brief),
            "brief_not_stale": not stale["stale"],
            "reveal_rule_present": bool(reveal_rule),
            "chapter_shape_present": bool(shape_payload),
            "voice_bible_present": bool(profile.get("voice_bible")),
            "style_canon_present": bool(profile.get("style_canon")),
            "previous_chapter_accepted": self._previous_chapter_accepted(chapter_number),
            "previous_summary_trusted": previous_summary_trusted,
        }
        blocking_reasons = [name for name, passed in checks.items() if not passed]
        if stale["reasons"]:
            blocking_reasons.extend(stale["reasons"])
        report = GenerationReadinessReport(
            chapter_number=chapter_number,
            ready=all(checks.values()),
            checks=checks,
            blocking_reasons=blocking_reasons,
            stale_brief_reasons=stale["reasons"],
            previous_chapter_status=str(previous_status.get("status") or ""),
            previous_summary_trusted=previous_summary_trusted,
            recommended_actions=[
                "讨论并锁定章节细节后重编 brief",
                "重编 reveal ladder",
                "重新编译 chapter shape 和 runtime packet",
            ] if blocking_reasons else [],
        ).model_dump()
        self._storage.save_generation_readiness(self._novel_id, f"ch_{chapter_number:03d}", report)
        return SkillResult(success=True, content=json.dumps(report, ensure_ascii=False, indent=2), data=report)

    def _audit_template_repetition(self, start_chapter: int, end_chapter: int) -> dict[str, Any]:
        signatures: dict[str, list[int]] = {}
        opening_roles: dict[str, list[int]] = {}
        for chapter_number in range(start_chapter, end_chapter + 1):
            shape = self._load_chapter_shape(chapter_number)
            signature = str(shape.get("shape_signature") or "")
            if signature:
                signatures.setdefault(signature, []).append(chapter_number)
            first_role = ""
            segment_plan = shape.get("segment_plan") or []
            if segment_plan:
                first_role = str(segment_plan[0].get("segment_role") or "")
            if first_role:
                opening_roles.setdefault(first_role, []).append(chapter_number)
        repeated_signatures = [
            {"shape_signature": key, "chapters": value}
            for key, value in signatures.items()
            if len(value) >= 2
        ]
        repeated_openings = [
            {"opening_role": key, "chapters": value}
            for key, value in opening_roles.items()
            if len(value) >= 3
        ]
        return {
            "repeated_signatures": repeated_signatures,
            "repeated_openings": repeated_openings,
            "flagged": bool(repeated_signatures or repeated_openings),
        }

    async def build_outline_discussion_packet(
        self,
        start_chapter: int = 1,
        end_chapter: int = 20,
    ) -> SkillResult:
        self._ensure_init()
        assert self._storage is not None
        if end_chapter < start_chapter:
            start_chapter, end_chapter = end_chapter, start_chapter

        chapters: list[dict[str, Any]] = []
        compression_candidates: list[int] = []
        over_exposition_risks: list[dict[str, Any]] = []
        for chapter_number in range(start_chapter, end_chapter + 1):
            outline = self._get_outline(chapter_number)
            if outline is None:
                continue
            shape = self._compile_chapter_shape_payload(chapter_number)
            self._storage.save_chapter_shape(self._novel_id, f"ch_{chapter_number:03d}", shape)
            if len(shape.get("segment_plan") or []) >= 7:
                compression_candidates.append(chapter_number)
            exposition_risk = self._shape_over_exposition_risk(shape)
            if exposition_risk:
                over_exposition_risks.append(
                    {
                        "chapter_number": chapter_number,
                        "reason": exposition_risk,
                    }
                )
            chapters.append(
                {
                    "chapter_number": chapter_number,
                    "chapter_title": outline.title,
                    "true_conflict": shape.get("true_conflict", ""),
                    "chapter_type": shape.get("chapter_type", ""),
                    "shape_signature": shape.get("shape_signature", ""),
                    "reveal_cap": shape.get("reveal_cap", 1),
                    "ending_interface": shape.get("ending_interface", {}),
                    "segment_roles": [seg.get("segment_role", "") for seg in shape.get("segment_plan") or []],
                    "easy_to_over_explain": bool(exposition_risk),
                    "should_compress": chapter_number in compression_candidates,
                }
            )

        anti_template = self._audit_template_repetition(start_chapter, end_chapter)
        packet = OutlineDiscussionPacket(
            novel_id=self._novel_id,
            chapter_range=[start_chapter, end_chapter],
            chapters=chapters,
            repeated_shape_risks=anti_template.get("repeated_signatures", []),
            over_exposition_risks=over_exposition_risks,
            compression_candidates=compression_candidates,
        ).model_dump()
        self._storage.save_outline_discussion_packet(self._novel_id, packet)
        return SkillResult(success=True, content=json.dumps(packet, ensure_ascii=False, indent=2), data=packet)

    async def preview_restart_cleanup(self) -> SkillResult:
        self._ensure_init()
        assert self._storage is not None
        novel_dir = self._storage._novel_dir(self._novel_id)
        chapters = sorted((novel_dir / "chapters").glob("ch_*.md"))
        chapter_meta = sorted((novel_dir / "chapters").glob("ch_*.meta.json"))
        summaries = sorted((novel_dir / "summaries").glob("ch_*.json"))
        runtime = sorted((novel_dir / "briefs").glob("ch_*.runtime.json"))
        preserved = [
            str(novel_dir / "chapters_1_40_outline.json"),
            str(novel_dir / "outline.json"),
            str(novel_dir / "director_profile.json"),
        ]
        manifest = {
            "novel_id": self._novel_id,
            "delete": {
                "chapters": [str(path) for path in chapters],
                "chapter_meta": [str(path) for path in chapter_meta],
                "summaries": [str(path) for path in summaries],
                "runtime_packets": [str(path) for path in runtime],
            },
            "preserve": preserved,
            "counts": {
                "chapters": len(chapters),
                "chapter_meta": len(chapter_meta),
                "summaries": len(summaries),
                "runtime_packets": len(runtime),
            },
        }
        self._storage.save_cleanup_dry_run(self._novel_id, manifest)
        return SkillResult(success=True, content=json.dumps(manifest, ensure_ascii=False, indent=2), data=manifest)

    def _load_runtime_packet(self, chapter_number: int) -> dict[str, Any]:
        assert self._storage is not None
        chapter_id = f"ch_{chapter_number:03d}"
        packet = self._storage.load_runtime_brief(self._novel_id, chapter_id) or {}
        if packet and not packet.get("brief_stale"):
            return packet
        # fallback to compile from brief payload when runtime packet is missing
        brief_payload = self._load_brief_payload(chapter_number)
        if not brief_payload:
            return {}
        stale_report = self._brief_staleness_report(chapter_number, brief_payload)
        if stale_report.get("stale"):
            return {}
        packet = self._compile_runtime_brief_payload(chapter_number, brief_payload)
        self._storage.save_runtime_brief(self._novel_id, chapter_id, packet)
        return packet

    def _load_ai_trace_contract(self, chapter_number: int | None = None) -> dict[str, Any]:
        """Load anti-AI style constraints from genre config and optional chapter brief."""
        contract: dict[str, Any] = {
            "max_counts": {},
            "line_level_rewrite_rules": [],
            "extra_patterns": [],
        }

        if self._storage is not None and self._novel_id:
            novel_dir = self._storage._novel_dir(self._novel_id)
            genre_config_path = novel_dir / "novel_genre_config.json"
            if genre_config_path.exists():
                try:
                    genre_config = json.loads(genre_config_path.read_text(encoding="utf-8-sig"))
                    genre_contract = genre_config.get("anti_ai_contract") or {}
                    contract["max_counts"].update(genre_contract.get("max_counts") or {})
                    contract["line_level_rewrite_rules"].extend(
                        genre_contract.get("line_level_rewrite_rules") or []
                    )
                    contract["extra_patterns"].extend(genre_contract.get("extra_patterns") or [])
                except Exception as exc:
                    logger.warning("Failed to load anti_ai_contract from genre config: %s", exc)

        if chapter_number is not None and self._storage is not None and self._novel_id:
            brief_path = (
                self._storage._novel_dir(self._novel_id)
                / "briefs"
                / f"ch_{chapter_number:03d}.brief.json"
            )
            if brief_path.exists():
                try:
                    brief = json.loads(brief_path.read_text(encoding="utf-8-sig"))
                    brief_contract = brief.get("anti_ai_contract") or {}
                    contract["max_counts"].update(brief_contract.get("max_counts") or {})
                    contract["line_level_rewrite_rules"].extend(
                        brief_contract.get("line_level_rewrite_rules") or []
                    )
                    contract["extra_patterns"].extend(brief_contract.get("extra_patterns") or [])
                except Exception as exc:
                    logger.warning("Failed to load anti_ai_contract from brief: %s", exc)

        return contract

    def _build_writing_mode_note(self) -> str:
        """Describe the active writing mode in prose for the writer model."""
        if self._config is None:
            return ""

        writing_mode = self._config.get_writing_mode()
        mode_config = self._config.get_writing_mode_config()
        chapter_min = mode_config.get("chapter_word_min")
        chapter_max = mode_config.get("chapter_word_max")
        word_hint = ""
        if chapter_min and chapter_max:
            word_hint = f"字数控制在 {chapter_min}-{chapter_max} 字。"

        mode_notes = {
            "quality": (
                "当前为 quality 模式。面向番茄读者，但落点是历史正剧。"
                "优先保证历史感、人物逻辑、连续性和场景压迫感；要有钩子，"
                "但不要机械地每段打脸、不要靠反派降智制造爽感。"
            ),
            "volume": (
                "当前为 volume 模式。面向番茄快节奏读者，推进要快，冲突要清晰，"
                "每章都要有明显的情绪回报和强钩子。"
            ),
            "hybrid": (
                "当前为 hybrid 模式。既要有番茄读者需要的推进与钩子，"
                "也要保留历史小说的质感、分寸和人物层次。"
            ),
        }
        note = mode_notes.get(writing_mode, "")
        if word_hint:
            note = f"{note}{word_hint}"
        return note.strip()

    def _count_story_chars(self, content: str) -> int:
        if not content:
            return 0
        body = re.sub(r"^#.*(?:\r?\n|$)", "", content, count=1).strip()
        return len(re.sub(r"\s+", "", body))

    def _load_brief_payload(
        self,
        chapter_number: int,
        brief_path: str | None = None,
    ) -> dict[str, Any]:
        if self._storage is None:
            return {}

        brief_file: Path | None = None
        if brief_path:
            candidate = Path(brief_path)
            if candidate.exists():
                brief_file = candidate
        if brief_file is None:
            candidate = self._storage._novel_dir(self._novel_id) / "briefs" / f"ch_{chapter_number:03d}.brief.json"
            if candidate.exists():
                brief_file = candidate
        if brief_file is None:
            return {}

        try:
            return json.loads(brief_file.read_text(encoding="utf-8-sig"))
        except Exception:
            return {}

    def _resolve_density_contract(
        self,
        chapter_number: int,
        brief_path: str | None = None,
    ) -> dict[str, Any]:
        brief = self._load_brief_payload(chapter_number, brief_path=brief_path)
        density_requirements = brief.get("density_requirements") or {}
        chapter_shape = self._storage.load_chapter_shape(self._novel_id, f"ch_{chapter_number:03d}") if self._storage else {}
        segment_count = len((chapter_shape or {}).get("segment_plan") or [])
        target_word_count = int(
            brief.get("target_word_count")
            or density_requirements.get("target_word_count")
            or 3400
        )
        min_word_count = int(
            brief.get("min_word_count")
            or density_requirements.get("min_word_count")
            or max(3000, target_word_count - 250)
        )
        max_word_count = int(
            brief.get("max_word_count")
            or density_requirements.get("max_word_count")
            or max(4000, target_word_count + 400)
        )
        underflow_tolerance = int(density_requirements.get("underflow_tolerance") or 80)
        overflow_tolerance = int(density_requirements.get("overflow_tolerance") or 1200)
        minimum_scene_count = int(
            density_requirements.get("minimum_scene_count")
            or max(2, segment_count or len(brief.get("scene_plan") or []))
        )
        required_micro_layers = int(density_requirements.get("required_micro_layers_per_scene") or 3)
        minimum_scene_layers = density_requirements.get("minimum_scene_layers") or [
            "动作推进",
            "物件或环境承托",
            "人物反应、对话空拍或流程阻碍",
        ]
        expansion_targets = brief.get("expansion_targets") or [
            "每个场景至少补一层可见承托物，不要只剩结论。",
            "信息段后必须跟动作、视线、纸张、屏幕、权限、日志或对话空拍中的至少一种。",
            "场景切换要写桥，角色判断要落在具体操作或身体反应上。",
        ]
        return {
            "target_word_count": target_word_count,
            "min_word_count": min_word_count,
            "max_word_count": max_word_count,
            "underflow_tolerance": underflow_tolerance,
            "overflow_tolerance": overflow_tolerance,
            "minimum_scene_count": minimum_scene_count,
            "required_micro_layers_per_scene": required_micro_layers,
            "minimum_scene_layers": minimum_scene_layers,
            "expansion_targets": expansion_targets,
            "density_requirements": density_requirements,
        }

    def _audit_density(
        self,
        content: str,
        chapter_number: int,
        brief_path: str | None = None,
    ) -> dict[str, Any]:
        contract = self._resolve_density_contract(chapter_number, brief_path=brief_path)
        word_count = self._count_story_chars(content)
        paragraphs = [p.strip() for p in re.split(r"\r?\n\r?\n", content) if p.strip()]
        body_paragraphs = [p for p in paragraphs if not p.startswith("#")]
        paragraph_lengths = [len(re.sub(r"\s+", "", p)) for p in body_paragraphs]
        short_paragraphs = [length for length in paragraph_lengths if length <= 30]
        short_ratio = (len(short_paragraphs) / len(paragraph_lengths)) if paragraph_lengths else 0.0
        avg_paragraph_length = (
            sum(paragraph_lengths) / len(paragraph_lengths) if paragraph_lengths else 0.0
        )

        findings: list[dict[str, Any]] = []
        min_effective = max(contract["min_word_count"] - contract.get("underflow_tolerance", 0), 0)
        max_effective = contract["max_word_count"] + contract.get("overflow_tolerance", 0)
        if word_count < min_effective:
            findings.append(
                {
                    "name": "word_count_underflow",
                    "description": "正文长度低于导演要求，容易只剩剧情骨架。",
                    "current": word_count,
                    "target": contract["target_word_count"],
                    "minimum": contract["min_word_count"],
                    "effective_minimum": min_effective,
                    "gap": min_effective - word_count,
                }
            )
        if word_count > max_effective:
            findings.append(
                {
                    "name": "word_count_overflow",
                    "description": "正文长度超过导演上限，节奏可能拖沓。",
                    "current": word_count,
                    "maximum": contract["max_word_count"],
                    "effective_maximum": max_effective,
                    "excess": word_count - max_effective,
                }
            )
        if (
            word_count < min_effective
            and paragraph_lengths
            and short_ratio > 0.38
        ):
            findings.append(
                {
                    "name": "short_paragraph_swarm",
                    "description": "碎段比例过高，像骨架提纲被切成镜头条目，现场承托不足。",
                    "short_ratio": round(short_ratio, 3),
                    "average_paragraph_length": round(avg_paragraph_length, 1),
                    "paragraph_count": len(body_paragraphs),
                }
            )
        minimum_paragraph_budget = max(contract["minimum_scene_count"] * 6, 18)
        if (
            word_count < min_effective
            and len(body_paragraphs) < minimum_paragraph_budget
        ):
            findings.append(
                {
                    "name": "scene_density_underflow",
                    "description": "场景承托段数偏少，每场缺少动作、物件、反应的补层。",
                    "paragraph_count": len(body_paragraphs),
                    "minimum_expected": minimum_paragraph_budget,
                }
            )

        return {
            "flagged": bool(findings),
            "word_count": word_count,
            "paragraph_count": len(body_paragraphs),
            "short_paragraph_ratio": round(short_ratio, 3),
            "average_paragraph_length": round(avg_paragraph_length, 1),
            "contract": contract,
            "findings": findings,
        }

    def _build_density_revision_feedback(self, audit: dict[str, Any]) -> str:
        contract = audit.get("contract") or {}
        lines = [
            "执行一次定向扩写，只补厚度，不改剧情顺序、不加新设定、不提前抛后文秘密。",
            (
                f"当前正文约 {audit.get('word_count', 0)} 字，导演要求成稿区间 "
                f"{contract.get('min_word_count', 3000)}-{contract.get('max_word_count', 4000)} 字，"
                f"目标值约 {contract.get('target_word_count', 3200)} 字。"
            ),
            "禁止用解释句、总结句、抒情空转凑字数。",
            "扩写优先级：动作桥接 > 物件/环境承托 > 人物反应与对话空拍 > 流程细节。",
            "保留现有章节结构与事件顺序，只在已有场景内部补层。",
        ]
        scene_layers = contract.get("minimum_scene_layers") or []
        if scene_layers:
            lines.append("每个主要场景至少补足这些层次：")
            for item in scene_layers:
                lines.append(f"- {item}")
        expansion_targets = contract.get("expansion_targets") or []
        if expansion_targets:
            lines.append("重点补写：")
            for item in expansion_targets:
                lines.append(f"- {item}")
        if audit.get("findings"):
            lines.append("本次命中的问题：")
            for finding in audit["findings"]:
                lines.append(f"- {finding.get('description', finding.get('name', ''))}")
        lines.append("返回完整修订后的章节 Markdown。")
        return "\n".join(lines)

    def _match_chapter_meta_line(self, line: str) -> str | None:
        stripped = line.strip()
        if not stripped:
            return None
        if re.fullmatch(r"\*\*第\s*\d+\s*章 完\*\*", stripped):
            return "chapter_end"

        marker_prefixes = {
            "**下章预告": "next_chapter_preview",
            "**作者有话说": "author_note",
            "**润色说明": "polish_note",
            "**修改说明": "revision_note",
            "=== 导演写作简报": "director_prompt_leak",
            "```": "fenced_block",
        }
        for prefix, marker in marker_prefixes.items():
            if stripped.startswith(prefix):
                return marker
        return None

    def _strip_chapter_meta_tail(self, content: str) -> tuple[str, list[str]]:
        lines = content.splitlines()
        cut_idx: int | None = None
        markers: list[str] = []

        for idx, line in enumerate(lines):
            marker = self._match_chapter_meta_line(line)
            if marker:
                cut_idx = idx
                markers.append(marker)
                break

        if cut_idx is None:
            return content, markers

        cleaned_lines = lines[:cut_idx]
        while cleaned_lines and not cleaned_lines[-1].strip():
            cleaned_lines.pop()
        if cleaned_lines and cleaned_lines[-1].strip() == "---":
            cleaned_lines.pop()
            while cleaned_lines and not cleaned_lines[-1].strip():
                cleaned_lines.pop()

        cleaned = "\n".join(cleaned_lines).rstrip()
        if content.endswith("\n") and cleaned:
            cleaned += "\n"
        return cleaned, markers

    def _strip_inline_director_artifacts(self, content: str) -> tuple[str, list[str]]:
        lines = content.splitlines()
        cleaned_lines: list[str] = []
        markers: list[str] = []

        for line in lines:
            stripped = line.strip()
            if re.fullmatch(r"\*\*\\\[\d+字\s+micro-hook：.*\\\]\*\*", stripped):
                markers.append("micro_hook_marker")
                continue
            cleaned_lines.append(line)

        cleaned = "\n".join(cleaned_lines).rstrip()
        if content.endswith("\n") and cleaned:
            cleaned += "\n"
        return cleaned, markers

    def _sanitize_saved_chapter(self, chapter_number: int) -> dict[str, Any]:
        assert self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, meta = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return {"changed": False, "removed_markers": []}

        cleaned, markers = self._strip_chapter_meta_tail(content)
        cleaned, inline_markers = self._strip_inline_director_artifacts(cleaned)
        markers.extend(inline_markers)
        if cleaned == content:
            return {"changed": False, "removed_markers": []}

        meta_to_save = dict(meta or {})
        meta_to_save["word_count"] = len(re.sub(r"\s+", "", cleaned))
        self._storage.save_chapter(self._novel_id, chapter_id, cleaned, meta_to_save)
        logger.warning("Removed chapter meta artifacts from %s: %s", chapter_id, markers)
        return {"changed": True, "removed_markers": markers}

    def _audit_ai_traces(
        self,
        content: str,
        contract: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Heuristically detect common AI-sounding narrative templates."""
        narrative_lines = [
            line.strip()
            for line in content.splitlines()
            if line.strip() and "“" not in line and "”" not in line
        ]
        narrative_text = "\n".join(narrative_lines)

        merged_contract = contract or {}
        max_counts = merged_contract.get("max_counts") or {}

        pattern_specs: list[dict[str, Any]] = [
            {
                "name": "explanatory_tone",
                "pattern": r"这意味着|换句话说|也就是说|简单来说|说白了|准确地说|更准确地说",
                "description": "解释腔过重，像作者在替读者翻译",
                "max_allowed": max_counts.get("explanatory_tone", 0),
            },
            {
                "name": "template_tone",
                "pattern": r"不是[^。！？\n]{0,30}[，,]?(?:而)?是|所以问题在这里|原来这个|问题重新定义|本质是|核心是|这只是原因之一",
                "description": "模板腔过重，像套用了固定论证骨架",
                "max_allowed": max_counts.get("template_tone", 0),
            },
            {
                "name": "author_summary",
                "pattern": r"他意识到|他忽然意识到|他明白了|此刻他明白|他终于知道|他终于明白|他知道|他不禁|他感到|他觉得|内心|五味杂陈|眼神复杂",
                "description": "作者替人物或读者总结，画面自己没站住",
                "max_allowed": max_counts.get("author_summary", 0),
            },
        ]

        for extra in merged_contract.get("extra_patterns") or []:
            pattern = extra.get("pattern")
            if not pattern:
                continue
            pattern_specs.append(
                {
                    "name": extra.get("name", "custom_pattern"),
                    "pattern": pattern,
                    "description": extra.get("description", "自定义AI痕迹模式"),
                    "max_allowed": extra.get("max_allowed", 0),
                }
            )

        findings: list[dict[str, Any]] = []
        for item in pattern_specs:
            matches = list(re.finditer(item["pattern"], narrative_text, flags=re.IGNORECASE))
            allowed = int(item.get("max_allowed", 0))
            if len(matches) <= allowed:
                continue
            examples = []
            for match in matches[:3]:
                snippet = match.group(0)
                start = max(0, match.start() - 14)
                end = min(len(narrative_text), match.end() + 18)
                context = narrative_text[start:end].replace("\n", " ")
                examples.append({"match": snippet, "context": context})
            findings.append(
                {
                    "name": item["name"],
                    "description": item["description"],
                    "count": len(matches),
                    "max_allowed": allowed,
                    "examples": examples,
                }
            )

        return {
            "flagged": bool(findings),
            "finding_count": sum(max(item["count"] - item.get("max_allowed", 0), 0) for item in findings),
            "findings": findings,
        }

    def _audit_opening_bridge(self, chapter_number: int, content: str) -> dict[str, Any]:
        """Detect chapters whose opening likely fails to visibly inherit the prior beat."""
        if chapter_number <= 1 or self._storage is None:
            return {"flagged": False, "reason": "", "opening_excerpt": "", "previous_excerpt": ""}

        chapter_id = f"ch_{chapter_number - 1:03d}"
        previous_content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not previous_content:
            return {"flagged": False, "reason": "", "opening_excerpt": "", "previous_excerpt": ""}

        opening_excerpt = re.sub(r"\s+", " ", content[:420]).strip()
        early_excerpt = re.sub(r"\s+", " ", content[:180]).strip()
        previous_excerpt = re.sub(r"\s+", " ", previous_content[-180:]).strip()

        bridge_markers = (
            "上一秒",
            "下一秒",
            "醒",
            "睁开",
            "回过神",
            "还亮着",
            "还停在",
            "带到",
            "被带",
            "被领",
            "跟着",
            "去看",
            "话音",
            "命令",
            "档案",
            "规则书",
            "屏幕",
        )
        if any(marker in early_excerpt for marker in bridge_markers):
            return {
                "flagged": False,
                "reason": "",
                "opening_excerpt": opening_excerpt,
                "previous_excerpt": previous_excerpt,
            }

        if any(marker in opening_excerpt for marker in bridge_markers):
            return {
                "flagged": True,
                "reason": "桥接动作出现得太晚。它在开头里，但没顶到前120-180字。",
                "opening_excerpt": opening_excerpt,
                "previous_excerpt": previous_excerpt,
            }

        return {
            "flagged": True,
            "reason": "开头缺少显性的承接动作，像直接换了一个更漂亮的新场。",
            "opening_excerpt": opening_excerpt,
            "previous_excerpt": previous_excerpt,
        }

    def _build_ai_trace_cleanup_instructions(
        self,
        audit: dict[str, Any],
        opening_bridge: dict[str, Any] | None = None,
        contract: dict[str, Any] | None = None,
    ) -> str:
        """Build targeted polish instructions from AI-trace audit findings."""
        findings = audit.get("findings", [])
        bridge_issue = opening_bridge or {}
        if not findings and not bridge_issue.get("flagged"):
            return ""

        lines = [
            "执行一次AI痕迹定向清洗，只改句法，不改剧情、不改事实。",
            "只处理三类问题：解释腔、模板腔、作者替读者总结。",
            "少比喻，少破折号，少解释，多写主角动作、旁白推进、物件和阻碍。",
            "如果一句话在下判断、再自我纠正、再总结，拆掉它，只留最具体的一层。",
            "允许信息还在，但必须把解释句改成画面句、动作句、物件句或对白。",
        ]

        if bridge_issue.get("flagged"):
            lines.extend(
                [
                    "本章开场还要补一次桥接修正：前300字先承接上章最后一个状态，再起新场。",
                    "桥接动作必须顶到前120-180字，不要先讲UI、环境或抽象判断，再回头补过桥。",
                    f"上一章尾部摘录：{bridge_issue.get('previous_excerpt', '')}",
                    f"当前开头摘录：{bridge_issue.get('opening_excerpt', '')}",
                    "请补出醒来、被带到、继续上一动作、接住上一句命令/问题之一，不要直接换一个更漂亮的新起句。",
                ]
            )

        if findings:
            lines.append("以下模式本章命中较多，优先清理：")

        for item in findings:
            allowed = item.get("max_allowed", 0)
            lines.append(f"- {item['description']}：命中 {item['count']} 次（允许 {allowed} 次）")
            for example in item.get("examples", [])[:2]:
                lines.append(f"  例：{example['context']}")

        if contract and contract.get("line_level_rewrite_rules"):
            lines.append("额外硬约束：")
            for item in contract["line_level_rewrite_rules"]:
                lines.append(f"- {item}")

        return "\n".join(lines)

    async def _enforce_ai_trace_cleanup(self, chapter_number: int) -> dict[str, Any]:
        """Run a targeted extra polish pass when heuristic AI traces are detected."""
        assert self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return {"ran": False, "flagged": False, "finding_count": 0, "findings": []}

        contract = self._load_ai_trace_contract(chapter_number)
        current_content = content
        initial_audit = self._audit_ai_traces(current_content, contract)
        opening_bridge = self._audit_opening_bridge(chapter_number, content)
        if not initial_audit["flagged"] and not opening_bridge["flagged"]:
            return {"ran": False, "opening_bridge": opening_bridge, **initial_audit}

        latest_audit = initial_audit
        latest_bridge = opening_bridge
        passes = 0
        while passes < 2 and (latest_audit["flagged"] or latest_bridge["flagged"]):
            instructions = self._build_ai_trace_cleanup_instructions(latest_audit, latest_bridge, contract)
            repolish = await self.polish_chapter(chapter_number, instructions=instructions)
            passes += 1
            if not repolish.success:
                return {
                    "ran": True,
                    "passes": passes,
                    "repolish_failed": True,
                    "opening_bridge": latest_bridge,
                    **latest_audit,
                }
            refreshed_content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
            current_content = refreshed_content or repolish.content
            latest_audit = self._audit_ai_traces(current_content, contract)
            latest_bridge = self._audit_opening_bridge(chapter_number, current_content)

        return {
            "ran": True,
            "passes": passes,
            "before": initial_audit,
            "after": latest_audit,
            "opening_bridge_before": opening_bridge,
            "opening_bridge_after": latest_bridge,
            "flagged": latest_audit["flagged"] or latest_bridge["flagged"],
            "finding_count": latest_audit["finding_count"],
            "findings": latest_audit["findings"],
        }

    async def _enforce_density_requirements(
        self,
        chapter_number: int,
        brief_path: str | None = None,
    ) -> dict[str, Any]:
        """Expand chapters that fall below director density requirements."""
        assert self._storage is not None and self._writer is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, meta = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return {"ran": False, "flagged": False, "findings": []}

        initial_audit = self._audit_density(content, chapter_number, brief_path=brief_path)
        if not initial_audit["flagged"]:
            return {"ran": False, **initial_audit}

        outline = self._get_outline(chapter_number)
        current_content = content
        current_meta = meta or {}
        latest_audit = initial_audit
        passes = 0
        while passes < 2 and latest_audit["flagged"]:
            feedback = self._build_density_revision_feedback(latest_audit)
            rewrite = await self._writer.revise(current_content, feedback, outline)
            passes += 1
            if not rewrite.success:
                return {
                    "ran": True,
                    "passes": passes,
                    "rewrite_failed": True,
                    "before": initial_audit,
                    "after": latest_audit,
                }
            self._storage.save_chapter(
                self._novel_id,
                chapter_id,
                rewrite.content,
                current_meta or rewrite.metadata or {},
            )
            self._sanitize_saved_chapter(chapter_number)
            current_content, current_meta = self._storage.load_chapter(self._novel_id, chapter_id)
            latest_audit = self._audit_density(
                current_content or rewrite.content,
                chapter_number,
                brief_path=brief_path,
            )

        return {
            "ran": True,
            "passes": passes,
            "before": initial_audit,
            "after": latest_audit,
            "flagged": latest_audit["flagged"],
        }

    async def lint_ai_traces(self, chapter_number: int) -> SkillResult:
        """Return the current anti-AI lint report for a saved chapter."""
        self._ensure_init()
        assert self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")

        contract = self._load_ai_trace_contract(chapter_number)
        audit = self._audit_ai_traces(content, contract)
        bridge = self._audit_opening_bridge(chapter_number, content)
        return SkillResult(
            success=True,
            content=json.dumps(
                {
                    "chapter_number": chapter_number,
                    "audit": audit,
                    "opening_bridge": bridge,
                },
                ensure_ascii=False,
                indent=2,
            ),
            data={
                "chapter_number": chapter_number,
                "audit": audit,
                "opening_bridge": bridge,
                "anti_ai_contract": contract,
            },
        )

    async def audit_density(self, chapter_number: int, brief_path: str | None = None) -> SkillResult:
        """Return the current density audit report for a saved chapter."""
        self._ensure_init()
        assert self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")

        audit = self._audit_density(content, chapter_number, brief_path=brief_path)
        return SkillResult(
            success=True,
            content=json.dumps(
                {
                    "chapter_number": chapter_number,
                    "density_audit": audit,
                },
                ensure_ascii=False,
                indent=2,
            ),
            data={
                "chapter_number": chapter_number,
                "density_audit": audit,
            },
        )

    def _audit_reveal(self, content: str, chapter_number: int) -> dict[str, Any]:
        runtime_packet = self._load_runtime_packet(chapter_number) if self._storage is not None else {}
        forbidden = runtime_packet.get("forbidden_reveals") or []
        allowed = runtime_packet.get("allowed_reveals") or []
        findings: list[dict[str, Any]] = []
        for term in forbidden:
            if term and term in content:
                findings.append(
                    {
                        "name": "forbidden_reveal_hit",
                        "term": term,
                        "description": f"命中本章禁止提前露出的概念：{term}",
                    }
                )

        allowed_hits = [term for term in allowed if term and term in content]
        if len(set(allowed_hits)) > 1 and chapter_number <= 20:
            findings.append(
                {
                    "name": "multi_macro_reveal",
                    "description": "前20章同章命中多个宏观概念，可能超出强压露出预算。",
                    "hits": sorted(set(allowed_hits)),
                }
            )

        return {
            "flagged": bool(findings),
            "chapter_number": chapter_number,
            "allowed_reveals": allowed,
            "forbidden_reveals": forbidden,
            "findings": findings,
        }

    def _audit_economy(self, content: str, chapter_number: int) -> dict[str, Any]:
        paragraphs = [p.strip() for p in re.split(r"\r?\n\r?\n", content) if p.strip() and not p.strip().startswith("#")]
        explanatory_markers = [
            "这意味着",
            "换句话说",
            "也就是说",
            "本质上",
            "本质是",
            "可以理解为",
            "从这个意义上",
        ]
        findings: list[dict[str, Any]] = []
        explanatory_paras = [
            p for p in paragraphs
            if sum(1 for marker in explanatory_markers if marker in p) >= 1
        ]
        if explanatory_paras:
            findings.append(
                {
                    "name": "explanatory_paragraphs",
                    "description": "存在解释性段落，可能是“为了设定而设定”。",
                    "count": len(explanatory_paras),
                }
            )

        repeated_phrases = re.findall(r"(文明|系统|结构|逻辑|机制)[^。]{0,10}(文明|系统|结构|逻辑|机制)", content)
        if len(repeated_phrases) >= 8:
            findings.append(
                {
                    "name": "concept_stack_density",
                    "description": "概念词堆叠密度偏高，建议压缩概念连说段。",
                    "count": len(repeated_phrases),
                }
            )

        if chapter_number <= 20 and len(explanatory_paras) >= 3:
            findings.append(
                {
                    "name": "early_chapter_over_explain",
                    "description": "前20章解释段偏多，偏离强压露出策略。",
                    "count": len(explanatory_paras),
                }
            )

        return {
            "flagged": bool(findings),
            "chapter_number": chapter_number,
            "paragraph_count": len(paragraphs),
            "findings": findings,
        }

    def _audit_depth(self, content: str, chapter_number: int) -> dict[str, Any]:
        runtime_packet = self._load_runtime_packet(chapter_number) if self._storage is not None else {}
        unsaid_truth = str(runtime_packet.get("unsaid_truth") or "").strip()
        findings: list[dict[str, Any]] = []
        if unsaid_truth and unsaid_truth in content:
            findings.append(
                {
                    "name": "unsaid_truth_explicit",
                    "description": "本章“不能直说”的真相被直接写出，深意悬空。",
                    "unsaid_truth": unsaid_truth,
                }
            )

        summary_tail_patterns = [
            r"他意识到",
            r"他明白了",
            r"他终于知道",
            r"这意味着",
        ]
        summary_hits = sum(len(re.findall(pattern, content)) for pattern in summary_tail_patterns)
        if summary_hits > 0:
            findings.append(
                {
                    "name": "explicit_depth_summary",
                    "description": "存在显式总结深意的语句，建议改成冲突或动作承载。",
                    "count": summary_hits,
                }
            )

        return {
            "flagged": bool(findings),
            "chapter_number": chapter_number,
            "findings": findings,
        }

    def _extract_dialogues(self, content: str) -> list[dict[str, Any]]:
        dialogues: list[dict[str, Any]] = []
        for match in re.finditer(r"(席德|林|上级|阿尔方斯|叶落|监察司使者)?[^“”\n]{0,10}[：:，,]?[“\"]([^”\"\n]{2,140})[”\"]", content):
            speaker = match.group(1) or ""
            quote = match.group(2).strip()
            if quote:
                dialogues.append({"speaker": speaker, "quote": quote, "length": len(quote)})
        return dialogues

    def _audit_voice(self, content: str, chapter_number: int) -> dict[str, Any]:
        runtime_packet = self._load_runtime_packet(chapter_number) if self._storage is not None else {}
        voice_bible = (runtime_packet.get("voice_anchor") or {}).get("voice_bible") or self._build_voice_bible()
        dialogues = self._extract_dialogues(content)
        findings: list[dict[str, Any]] = []
        if not dialogues:
            return {
                "flagged": False,
                "chapter_number": chapter_number,
                "dialogue_count": 0,
                "findings": [],
            }

        speaker_lengths: dict[str, list[int]] = {}
        for item in dialogues:
            speaker = item["speaker"] or "unknown"
            speaker_lengths.setdefault(speaker, []).append(item["length"])
            profile = voice_bible.get(speaker) or {}
            forbidden_phrases = profile.get("forbidden_phrases") or []
            for phrase in forbidden_phrases:
                if phrase and phrase in item["quote"]:
                    findings.append(
                        {
                            "name": "voice_forbidden_phrase",
                            "description": f"{speaker} 命中禁用口吻：{phrase}",
                            "speaker": speaker,
                            "quote": item["quote"],
                        }
                    )

        for speaker, lengths in speaker_lengths.items():
            profile = voice_bible.get(speaker) or {}
            length_policy = profile.get("sentence_length")
            avg_length = sum(lengths) / len(lengths)
            if length_policy == "very_short" and avg_length > 18:
                findings.append(
                    {
                        "name": "voice_length_drift",
                        "description": f"{speaker} 应该更短句，但当前平均句长偏高。",
                        "speaker": speaker,
                        "avg_length": round(avg_length, 1),
                    }
                )
            elif length_policy == "short" and avg_length > 28:
                findings.append(
                    {
                        "name": "voice_length_drift",
                        "description": f"{speaker} 句长偏长，角色声线有串音风险。",
                        "speaker": speaker,
                        "avg_length": round(avg_length, 1),
                    }
                )

        if len(speaker_lengths) >= 2:
            averages = [sum(v) / len(v) for v in speaker_lengths.values()]
            if max(averages) - min(averages) < 3:
                findings.append(
                    {
                        "name": "dialogue_voice_homogenized",
                        "description": "多角色对白句长差异过小，可能出现统一腔。",
                        "speakers": sorted(speaker_lengths.keys()),
                    }
                )

        return {
            "flagged": bool(findings),
            "chapter_number": chapter_number,
            "dialogue_count": len(dialogues),
            "findings": findings,
        }

    def _audit_humanness(self, content: str, chapter_number: int) -> dict[str, Any]:
        paragraphs = [p.strip() for p in re.split(r"\r?\n\r?\n", content) if p.strip() and not p.strip().startswith("#")]
        findings: list[dict[str, Any]] = []

        em_dash_count = content.count("——")
        if em_dash_count > 6:
            findings.append(
                {
                    "name": "emdash_overuse",
                    "description": "破折号使用偏多，容易带出解释腔。",
                    "count": em_dash_count,
                }
            )

        metaphor_count = len(re.findall(r"像", content))
        if metaphor_count > 8:
            findings.append(
                {
                    "name": "metaphor_overuse",
                    "description": "“像”类比喻密度偏高，人话落地不足。",
                    "count": metaphor_count,
                }
            )

        contrast_formula_count = len(re.findall(r"不是[^。！？\n]{0,20}而是", content))
        if contrast_formula_count > 2:
            findings.append(
                {
                    "name": "contrast_formula_overuse",
                    "description": "“不是X，而是Y”句式反复出现，模板感偏重。",
                    "count": contrast_formula_count,
                }
            )

        dialogue_para_count = len([p for p in paragraphs if "“" in p or "\"" in p])
        if paragraphs and (dialogue_para_count / len(paragraphs)) < 0.08:
            findings.append(
                {
                    "name": "low_dialogue_presence",
                    "description": "对白比例偏低，章节人味可能不足。",
                    "dialogue_ratio": round(dialogue_para_count / len(paragraphs), 3),
                }
            )

        report_terms = ["参数", "指标", "模型", "策略", "框架", "系统性"]
        report_hits = sum(content.count(term) for term in report_terms)
        if report_hits >= 12:
            findings.append(
                {
                    "name": "report_tone_density",
                    "description": "报告腔术语密度偏高，建议回到动作和关系现场。",
                    "count": report_hits,
                }
            )

        return {
            "flagged": bool(findings),
            "chapter_number": chapter_number,
            "findings": findings,
        }

    def _build_humanness_cleanup_instructions(self, audit: dict[str, Any]) -> str:
        findings = audit.get("findings") or []
        targeted = [
            item
            for item in findings
            if str(item.get("name") or "") in {"emdash_overuse", "metaphor_overuse", "contrast_formula_overuse"}
        ]
        if not targeted:
            return ""

        lines = [
            "执行一次很窄的去AI味清稿，只处理破折号、弱比喻和重复对照句。",
            "不改剧情，不改顺序，不改事实，不新增设定。",
            "保住章节结尾钩子，保住当前章边界，不要把下一章内容带进来。",
            "优先删除解释性破折号后半句，把信息改落到动作、视线、物件和停顿里。",
            "只选择性删减弱比喻，强异常场面的关键比喻可以保留。",
            "看到“不是X，而是Y”时，尽量直接改写成具体动作或直接判断，不要保留句式骨架。",
            "不要把正文压薄，默认缩减不超过5%。",
        ]
        for item in targeted:
            name = str(item.get("name") or "")
            count = item.get("count")
            if name == "emdash_overuse":
                lines.append(f"当前问题：破折号偏多（{count}处左右），优先删解释腔的那部分，尽量压到6处以内。")
            elif name == "metaphor_overuse":
                lines.append(f"当前问题：比喻偏多（{count}处左右），从最弱、最日常的一批开始删，尽量压到8处以内。")
            elif name == "contrast_formula_overuse":
                lines.append(f"当前问题：'不是X，而是Y'句式偏多（{count}处左右），直接改成白话动作句，尽量压到2处以内。")
        return "\n".join(lines)

    async def _enforce_selective_humanness_cleanup(
        self,
        chapter_number: int,
        current_content: str,
        runtime_packet: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert self._storage is not None

        before = self._audit_humanness(current_content, chapter_number)
        instructions = self._build_humanness_cleanup_instructions(before)
        if not instructions:
            return {"ran": False, "before": before, "after": before, "flagged": before.get("flagged", False)}

        chapter_id = f"ch_{chapter_number:03d}"
        latest = before
        final_content = current_content
        passes = 0
        while passes < 2 and self._build_humanness_cleanup_instructions(latest):
            repolish = await self.polish_chapter(chapter_number, instructions=self._build_humanness_cleanup_instructions(latest))
            passes += 1
            if not repolish.success:
                return {
                    "ran": True,
                    "passes": passes,
                    "repolish_failed": True,
                    "before": before,
                    "after": latest,
                    "flagged": latest.get("flagged", False),
                }

            refreshed_content, meta = self._storage.load_chapter(self._novel_id, chapter_id)
            final_content = self._clamp_to_outline_hook(chapter_number, refreshed_content or repolish.content, runtime_packet)
            if final_content != (refreshed_content or repolish.content):
                self._storage.save_chapter(self._novel_id, chapter_id, final_content, meta or {})
            latest = self._audit_humanness(final_content, chapter_number)

        return {
            "ran": True,
            "before": before,
            "after": latest,
            "flagged": latest.get("flagged", False),
            "repolish_failed": False,
            "passes": passes,
        }

    def _audit_style_canon(self, content: str, chapter_number: int) -> dict[str, Any]:
        profile = self._ensure_director_profile() if self._storage is not None else {}
        style_canon = profile.get("style_canon") or self._default_style_canon()
        findings: list[dict[str, Any]] = []

        if style_canon.get("narrative_temperature") == "cool":
            hot_markers = ["热血", "燃起来", "怒吼", "咆哮", "泪如雨下"]
            hot_hits = [marker for marker in hot_markers if marker in content]
            if hot_hits:
                findings.append(
                    {
                        "name": "temperature_drift",
                        "description": "叙述温度偏热，偏离项目冷静基调。",
                        "hits": hot_hits,
                    }
                )

        spectacle_words = ["光脉", "异界", "虚空", "宏大", "奇观"]
        concrete_words = ["工位", "日志", "权限", "档案", "流程", "命令", "风险", "代价"]
        spectacle_hits = sum(content.count(word) for word in spectacle_words)
        concrete_hits = sum(content.count(word) for word in concrete_words)
        if spectacle_hits > 0 and concrete_hits == 0:
            findings.append(
                {
                    "name": "missing_scenic_return",
                    "description": "奇观信息未回落到机制/流程/工位等承托物。",
                }
            )

        return {
            "flagged": bool(findings),
            "chapter_number": chapter_number,
            "style_canon": style_canon,
            "findings": findings,
        }

    async def lint_reveal(self, chapter_number: int) -> SkillResult:
        self._ensure_init()
        assert self._storage is not None
        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")
        audit = self._audit_reveal(content, chapter_number)
        return SkillResult(success=True, content=json.dumps(audit, ensure_ascii=False, indent=2), data=audit)

    async def lint_economy(self, chapter_number: int) -> SkillResult:
        self._ensure_init()
        assert self._storage is not None
        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")
        audit = self._audit_economy(content, chapter_number)
        return SkillResult(success=True, content=json.dumps(audit, ensure_ascii=False, indent=2), data=audit)

    async def lint_depth(self, chapter_number: int) -> SkillResult:
        self._ensure_init()
        assert self._storage is not None
        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")
        rule_audit = self._audit_depth(content, chapter_number)
        reviewer = await self.review_depth(chapter_number)
        payload = {
            "rule_audit": rule_audit,
            "reviewer": reviewer.data.get("review", {}) if reviewer.success else {},
        }
        payload["flagged"] = bool(
            rule_audit.get("flagged")
            or (isinstance(payload["reviewer"], dict) and payload["reviewer"].get("flagged"))
        )
        return SkillResult(success=True, content=json.dumps(payload, ensure_ascii=False, indent=2), data=payload)

    async def lint_voice(self, chapter_number: int) -> SkillResult:
        self._ensure_init()
        assert self._storage is not None
        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")
        audit = self._audit_voice(content, chapter_number)
        return SkillResult(success=True, content=json.dumps(audit, ensure_ascii=False, indent=2), data=audit)

    async def lint_humanness(self, chapter_number: int) -> SkillResult:
        self._ensure_init()
        assert self._storage is not None
        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")
        audit = self._audit_humanness(content, chapter_number)
        return SkillResult(success=True, content=json.dumps(audit, ensure_ascii=False, indent=2), data=audit)

    async def lint_style_canon(self, chapter_number: int) -> SkillResult:
        self._ensure_init()
        assert self._storage is not None
        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")
        audit = self._audit_style_canon(content, chapter_number)
        return SkillResult(success=True, content=json.dumps(audit, ensure_ascii=False, indent=2), data=audit)

    # ── status ─────────────────────────────────────────────────────────

    async def status(self) -> SkillResult:
        """Return current project status: world, outline, chapters written."""
        self._ensure_init()
        assert self._storage is not None

        novel_dir = self._storage._novel_dir(self._novel_id)
        has_world = (novel_dir / "world_setting.json").exists()

        outline_count = len(self._outlines)

        chapters_dir = novel_dir / "chapters"
        written = sorted(p.stem for p in chapters_dir.glob("ch_*.md")) if chapters_dir.exists() else []

        info = {
            "novel_id": self._novel_id,
            "has_world_setting": has_world,
            "outline_chapters": outline_count,
            "chapters_written": len(written),
            "written_ids": written,
            "next_chapter": len(written) + 1,
        }

        lines = [
            f"Novel: {self._novel_id}",
            f"World setting: {'yes' if has_world else 'no'}",
            f"Outline: {outline_count} chapters",
            f"Written: {len(written)} chapters",
        ]
        if written:
            lines.append(f"Latest: {written[-1]}")
            lines.append(f"Next: ch_{len(written)+1:03d}")

        return SkillResult(success=True, content="\n".join(lines), data=info)

    # ── world building ─────────────────────────────────────────────────

    async def build_world(self, description: str) -> SkillResult:
        """Generate world setting from a free-form description."""
        self._ensure_init()
        assert self._world_builder is not None and self._storage is not None

        result = await self._world_builder.process(
            AgentInput(task_type="world_building", instruction=description)
        )

        # Accept even if success=False (may be JSON parse issue in agent)
        if not result.content:
            return SkillResult(success=False, error=result.error or "World building returned empty content.")

        # persist - handle markdown code fences
        content = result.content.strip()
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            # Fallback: try to extract JSON with regex
            import re
            match = re.search(r'\{[\s\S]*\}', content)
            if match:
                try:
                    data = json.loads(match.group(0))
                except json.JSONDecodeError:
                    data = {"raw": result.content}
            else:
                data = {"raw": result.content}

        self._storage.save_world_setting(self._novel_id, data)

        return SkillResult(
            success=True,
            content=result.content,
            data={"token_usage": result.token_usage, "cost": result.cost},
        )

    async def refine_world(self, feedback: str) -> SkillResult:
        """Refine the existing world setting based on feedback."""
        self._ensure_init()
        assert self._world_builder is not None and self._storage is not None

        raw = self._storage.load_world_setting(self._novel_id)
        if not raw:
            return SkillResult(success=False, error="No world setting found. Run build_world first.")

        world = WorldSetting(**raw)
        result = await self._world_builder.refine(world, feedback)

        if result.success:
            try:
                data = json.loads(result.content)
            except json.JSONDecodeError:
                data = {"raw": result.content}
            self._storage.save_world_setting(self._novel_id, data)

        return SkillResult(
            success=result.success,
            content=result.content,
            error=result.error,
        )

    # ── outline design ─────────────────────────────────────────────────

    async def design_outline(self, instruction: str = "") -> SkillResult:
        """Design full novel outline based on world setting."""
        self._ensure_init()
        assert self._plot_designer is not None and self._storage is not None

        world_raw = self._storage.load_world_setting(self._novel_id)
        if not world_raw:
            return SkillResult(success=False, error="No world setting. Run build_world first.")

        world = WorldSetting(**world_raw)
        context = world.model_dump_json(indent=2)
        prompt = instruction or "请根据世界观设定设计完整的小说大纲。"

        result = await self._plot_designer.process(
            AgentInput(
                task_type="outline_design",
                context=context,
                instruction=prompt,
            )
        )

        if result.success:
            try:
                data = json.loads(result.content)
            except json.JSONDecodeError:
                data = {"raw": result.content}
            self._storage.save_outline(self._novel_id, data)
            # reload outlines
            novel_dir = self._storage._novel_dir(self._novel_id)
            self._outlines = load_outlines_for_novel(novel_dir)

        return SkillResult(
            success=result.success,
            content=result.content,
            data={"chapters": len(self._outlines)},
            error=result.error,
        )

    # ── chapter writing (full pipeline, mode-aware) ────────────────────────────────

    async def _run_post_draft_pipeline(
        self,
        chapter_number: int,
        draft_content: str,
        max_consistency_retries: int = 1,
        brief_path: str | None = None,
    ) -> SkillResult:
        """Run canonical post-draft acceptance: hard-gate first, then optional audits."""
        assert self._storage is not None
        writing_mode = self._config.get_writing_mode()
        mode_config = self._config.get_writing_mode_config()
        director_constraints = self._get_director_constraints()
        chapter_id = f"ch_{chapter_number:03d}"
        runtime_packet = self._storage.load_runtime_brief(self._novel_id, chapter_id) or {}
        has_segment_runtime = bool(runtime_packet.get("segment_plan"))
        draft_content = self._clamp_to_outline_hook(chapter_number, draft_content, runtime_packet)
        audit_only_postprocess = (
            has_segment_runtime
            and bool(director_constraints.get("preserve_segment_boundaries", False))
            and str(director_constraints.get("postprocess_mode", "full")) == "audit_only"
        )
        stage_contract = runtime_packet.get("stage_contract") or self._get_stage_contract(chapter_number)

        check = None
        if writing_mode != "volume":
            check = await self._check_consistency_on_content(chapter_number, draft_content)

        consistency_issues = (check.data or {}).get("issues", []) if check and isinstance(check.data, dict) else []
        hard_fail_codes = self._outline_boundary_fail_codes(draft_content, runtime_packet)
        hard_fail_codes.extend(
            self._infer_hard_fail_codes(
                chapter_number,
                draft_content,
                consistency_issues,
                stage_contract=stage_contract,
            )
        )
        if check and not (check.data or {}).get("passed", True) and self._consistency_has_blocking_issues(check.data):
            hard_fail_codes.append("consistency_failed")
        hard_fail_codes = list(dict.fromkeys(code for code in hard_fail_codes if code))

        if hard_fail_codes:
            rejected_payload = {
                "chapter_id": chapter_id,
                "chapter_number": chapter_number,
                "status": "rejected",
                "hard_fail_codes": hard_fail_codes,
                "consistency": check.data if check else {},
                "stage_contract": stage_contract,
                "writer_packet_path": f"briefs/{chapter_id}.runtime.json",
                "attempt_content": draft_content,
            }
            rejected_path = self._storage.save_rejected_attempt(self._novel_id, chapter_id, rejected_payload)
            status_payload = self._save_chapter_status(
                chapter_number,
                "rejected",
                hard_fail_codes=hard_fail_codes,
                rejected_attempt_path=str(rejected_path),
                consistency=check.data if check else {},
            )
            return SkillResult(
                success=False,
                error=f"Hard gate rejected {chapter_id}: {', '.join(hard_fail_codes)}",
                data={
                    "chapter_number": chapter_number,
                    "hard_fail_codes": hard_fail_codes,
                    "consistency": check.data if check else {},
                    "chapter_status": status_payload,
                    "rejected_attempt_path": str(rejected_path),
                },
            )

        self._storage.save_chapter(
            self._novel_id,
            chapter_id,
            draft_content,
            {
                "generated_by": "director_5_canonical",
                "writing_mode": writing_mode,
                "stage_contract": stage_contract,
            },
        )
        cleanup = self._sanitize_saved_chapter(chapter_number)

        economy = None
        depth = None
        voice = None
        polish = None
        if audit_only_postprocess:
            logger.info(
                "Director canonical path active for ch_%03d: audit_only, no whole-chapter rewrite.",
                chapter_number,
            )
        elif not mode_config.get("skip_polish", False):
            economy = await self.apply_economy_edit(chapter_number)
            depth = await self.review_depth(chapter_number)
            voice_instructions = self._build_voice_fix_instructions(
                depth.data.get("review", {}) if depth and isinstance(depth.data, dict) else {}
            )
            voice = await self.apply_voice_keeper(chapter_number, instructions=voice_instructions)
            polish_instructions = ""
            if depth and depth.success and isinstance(depth.data, dict):
                review_data = depth.data.get("review", {})
                if isinstance(review_data, dict):
                    rewrite_lines = review_data.get("targeted_rewrite_instructions") or review_data.get("line_edits")
                    if isinstance(rewrite_lines, list) and rewrite_lines:
                        polish_instructions = "\n".join(str(item) for item in rewrite_lines[:8])
            polish = await self.polish_chapter(chapter_number, instructions=polish_instructions)

        ai_trace_cleanup = {"ran": False, "flagged": False, "finding_count": 0, "findings": []}
        density_cleanup = {"ran": False, "flagged": False, "findings": []}
        humanness_cleanup = {"ran": False, "flagged": False}
        if not audit_only_postprocess:
            ai_trace_cleanup = await self._enforce_ai_trace_cleanup(chapter_number)
            density_cleanup = await self._enforce_density_requirements(chapter_number, brief_path=brief_path)

        risk = await self.assess_risk(chapter_number)
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        final_content = self._clamp_to_outline_hook(chapter_number, content or draft_content, runtime_packet)
        if final_content != (content or draft_content):
            self._storage.save_chapter(
                self._novel_id,
                chapter_id,
                final_content,
                {
                    "generated_by": "director_5_canonical",
                    "writing_mode": writing_mode,
                    "stage_contract": stage_contract,
                },
            )
        final_boundary_fail_codes = self._outline_boundary_fail_codes(final_content, runtime_packet)
        if final_boundary_fail_codes:
            rejected_payload = {
                "chapter_id": chapter_id,
                "chapter_number": chapter_number,
                "status": "rejected",
                "hard_fail_codes": final_boundary_fail_codes,
                "consistency": check.data if check else {},
                "stage_contract": stage_contract,
                "writer_packet_path": f"briefs/{chapter_id}.runtime.json",
                "attempt_content": final_content,
            }
            rejected_path = self._storage.save_rejected_attempt(self._novel_id, chapter_id, rejected_payload)
            status_payload = self._save_chapter_status(
                chapter_number,
                "rejected",
                hard_fail_codes=final_boundary_fail_codes,
                rejected_attempt_path=str(rejected_path),
                consistency=check.data if check else {},
            )
            return SkillResult(
                success=False,
                error=f"Hard gate rejected {chapter_id}: {', '.join(final_boundary_fail_codes)}",
                data={
                    "chapter_number": chapter_number,
                    "hard_fail_codes": final_boundary_fail_codes,
                    "consistency": check.data if check else {},
                    "chapter_status": status_payload,
                    "rejected_attempt_path": str(rejected_path),
                },
            )
        humanness_cleanup = await self._enforce_selective_humanness_cleanup(
            chapter_number,
            final_content,
            runtime_packet=runtime_packet,
        )
        if humanness_cleanup.get("ran"):
            refreshed_content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
            final_content = self._clamp_to_outline_hook(chapter_number, refreshed_content or final_content, runtime_packet)
            if final_content != (refreshed_content or ""):
                self._storage.save_chapter(
                    self._novel_id,
                    chapter_id,
                    final_content,
                    {
                        "generated_by": "director_5_canonical",
                        "writing_mode": writing_mode,
                        "stage_contract": stage_contract,
                    },
                )
            final_boundary_fail_codes = self._outline_boundary_fail_codes(final_content, runtime_packet)
            if final_boundary_fail_codes:
                rejected_payload = {
                    "chapter_id": chapter_id,
                    "chapter_number": chapter_number,
                    "status": "rejected",
                    "hard_fail_codes": final_boundary_fail_codes,
                    "consistency": check.data if check else {},
                    "stage_contract": stage_contract,
                    "writer_packet_path": f"briefs/{chapter_id}.runtime.json",
                    "attempt_content": final_content,
                }
                rejected_path = self._storage.save_rejected_attempt(self._novel_id, chapter_id, rejected_payload)
                status_payload = self._save_chapter_status(
                    chapter_number,
                    "rejected",
                    hard_fail_codes=final_boundary_fail_codes,
                    rejected_attempt_path=str(rejected_path),
                    consistency=check.data if check else {},
                )
                return SkillResult(
                    success=False,
                    error=f"Hard gate rejected {chapter_id}: {', '.join(final_boundary_fail_codes)}",
                    data={
                        "chapter_number": chapter_number,
                        "hard_fail_codes": final_boundary_fail_codes,
                        "consistency": check.data if check else {},
                        "chapter_status": status_payload,
                        "rejected_attempt_path": str(rejected_path),
                    },
                )
        final_check = check
        if writing_mode != "volume":
            final_check = await self._check_consistency_on_content(chapter_number, final_content)
        if final_check and self._consistency_has_blocking_issues(final_check.data):
            blocking_codes = self._infer_hard_fail_codes(
                final_content,
                chapter_number,
                stage_contract,
                final_check.data,
            )
            if not blocking_codes:
                blocking_codes = ["blocking_consistency_error"]
            rejected_payload = {
                "chapter_id": chapter_id,
                "chapter_number": chapter_number,
                "status": "rejected",
                "hard_fail_codes": blocking_codes,
                "consistency": final_check.data,
                "stage_contract": stage_contract,
                "writer_packet_path": f"briefs/{chapter_id}.runtime.json",
                "attempt_content": final_content,
            }
            rejected_path = self._storage.save_rejected_attempt(self._novel_id, chapter_id, rejected_payload)
            status_payload = self._save_chapter_status(
                chapter_number,
                "rejected",
                hard_fail_codes=blocking_codes,
                rejected_attempt_path=str(rejected_path),
                consistency=final_check.data,
            )
            return SkillResult(
                success=False,
                error=f"Consistency gate rejected {chapter_id}: {', '.join(blocking_codes)}",
                data={
                    "chapter_number": chapter_number,
                    "hard_fail_codes": blocking_codes,
                    "consistency": final_check.data,
                    "chapter_status": status_payload,
                    "rejected_attempt_path": str(rejected_path),
                },
            )
        reveal_audit = self._audit_reveal(final_content, chapter_number)
        economy_audit = self._audit_economy(final_content, chapter_number)
        depth_rule_audit = self._audit_depth(final_content, chapter_number)
        voice_audit = self._audit_voice(final_content, chapter_number)
        humanness_audit = self._audit_humanness(final_content, chapter_number)
        style_canon_audit = self._audit_style_canon(final_content, chapter_number)

        await self.update_memory(chapter_number)
        status_payload = self._save_chapter_status(
            chapter_number,
            "accepted",
            hard_fail_codes=[],
            consistency=final_check.data if final_check else {},
            audit_only_postprocess=audit_only_postprocess,
        )

        result_data: dict[str, Any] = {
            "chapter_number": chapter_number,
            "writing_mode": writing_mode,
            "consistency": final_check.data if final_check else {},
            "risk": risk.data if risk else {},
            "word_count": self._count_story_chars(final_content),
            "artifact_cleanup": cleanup,
            "ai_trace_cleanup": ai_trace_cleanup,
            "density_cleanup": density_cleanup,
            "director_constraints": director_constraints,
            "audit_only_postprocess": audit_only_postprocess,
            "reveal_audit": reveal_audit,
            "economy_audit": economy_audit,
            "depth_audit": {
                "rule_audit": depth_rule_audit,
                "reviewer": depth.data.get("review", {}) if depth and isinstance(depth.data, dict) else {},
            },
            "voice_audit": voice_audit,
            "humanness_cleanup": humanness_cleanup,
            "humanness_audit": humanness_audit,
            "style_canon_audit": style_canon_audit,
            "chapter_status": status_payload,
        }
        if economy:
            result_data["economy_stage"] = {"success": economy.success, "error": economy.error}
        if depth:
            result_data["depth_stage"] = {"success": depth.success, "error": depth.error}
        if voice:
            result_data["voice_stage"] = {"success": voice.success, "error": voice.error}
        if polish:
            result_data["polish_stage"] = {"success": polish.success, "error": polish.error}
        return SkillResult(success=True, content=final_content, data=result_data)

    async def write_chapter(
        self,
        chapter_number: int,
        max_consistency_retries: int = 1,
        brief_path: str | None = None,
    ) -> SkillResult:
        """Write one chapter through the mode-aware post-draft pipeline."""
        self._ensure_init()

        draft = await self.draft_chapter(chapter_number, brief_path=brief_path)
        if not draft.success:
            return draft

        return await self._run_post_draft_pipeline(
            chapter_number,
            draft.content,
            max_consistency_retries=max_consistency_retries,
            brief_path=brief_path,
        )

    async def write_chapter_scene_mode(
        self,
        chapter_number: int,
        max_consistency_retries: int = 1,
    ) -> SkillResult:
        """Write one chapter through the scene-split draft path."""
        self._ensure_init()

        scene_result = await self.write_by_scenes(chapter_number)
        if not scene_result.success:
            return scene_result

        post_result = await self._run_post_draft_pipeline(
            chapter_number,
            scene_result.content,
            max_consistency_retries=max_consistency_retries,
        )
        if post_result.success:
            post_result.data["scene_data"] = scene_result.data
        return post_result

    # ── individual pipeline stages ─────────────────────────────────────

    async def draft_chapter(self, chapter_number: int, brief_path: str | None = None) -> SkillResult:
        """Generate a chapter draft (no quality checks).

        Args:
            chapter_number: 1-based chapter number.
            brief_path: Optional path to WritingBrief JSON file. If provided or auto-detected,
                        the brief will be injected into the instruction for the Writer LLM.
        """
        self._ensure_init()
        assert self._writer is not None and self._storage is not None and self._context is not None

        outline = self._get_outline(chapter_number)
        if outline is None:
            return SkillResult(success=False, error=f"No outline found for chapter {chapter_number}.")

        # Load WritingBrief if provided or auto-detect
        brief_content = ""
        runtime_packet: dict[str, Any] = {}
        if brief_path:
            brief_file = Path(brief_path)
            if brief_file.exists():
                brief_content = brief_file.read_text(encoding="utf-8")
                logger.info("WritingBrief loaded from: %s", brief_path)
        else:
            # Auto-detect brief file
            novel_dir = self._storage._novel_dir(self._novel_id)
            auto_brief = novel_dir / "briefs" / f"ch_{chapter_number:03d}.brief.json"
            if auto_brief.exists():
                brief_content = auto_brief.read_text(encoding="utf-8")
                logger.info("WritingBrief auto-detected: %s", auto_brief)

        has_brief = bool(brief_content.strip())
        mode_note = self._build_writing_mode_note()
        if has_brief:
            compile_result = await self.compile_runtime_brief(chapter_number)
            if compile_result.success:
                runtime_packet = compile_result.data

        # Assemble context. When a director brief exists, keep the context compact
        # so the writer focuses on the brief and immediate continuity instead of
        # drowning in raw JSON and redundant recap.
        messages = await self._context.assemble_writer(
            self._novel_id,
            outline,
            focused=has_brief,
            runtime_packet=runtime_packet if has_brief else None,
        )
        context_str = "\n\n".join(m["content"] for m in messages if m["role"] == "user")

        # Load genre config scene constraints as fallback when no Brief exists
        genre_constraints_note = ""
        if not has_brief:
            novel_dir = self._storage._novel_dir(self._novel_id)
            genre_config_path = novel_dir / "novel_genre_config.json"
            if genre_config_path.exists():
                try:
                    genre_cfg = json.loads(genre_config_path.read_text(encoding="utf-8"))
                    constraints = genre_cfg.get("scene_hard_constraints") or []
                    if constraints:
                        genre_constraints_note = "场景硬约束（来自小说类型配置，0容忍）:\n" + "\n".join(f"- {c}" for c in constraints)
                except Exception:
                    pass

        # Build instruction with optional brief injection
        instruction = f"Write chapter {chapter_number}: {outline.title}"
        if has_brief:
            runtime_packet_str = json.dumps(runtime_packet, ensure_ascii=False, indent=2) if runtime_packet else ""
            instruction = "\n\n".join(
                [
                    f"Write chapter {chapter_number}: {outline.title}",
                    "=== Current Mode ===\n" + (mode_note or "Stay aligned with the current project writing mode."),
                    "=== Writer Packet (single source of execution) ===\nFollow this packet strictly:\n\n"
                    + (runtime_packet_str or self._format_writing_brief(brief_content)),
                    "=== End Packet ===",
                ]
            )
        elif mode_note or genre_constraints_note:
            parts = [f"请创作第{chapter_number}章：{outline.title}"]
            if mode_note:
                parts.append(f"=== 当前写作模式 ===\n{mode_note}")
            if genre_constraints_note:
                parts.append(f"=== 场景约束 ===\n{genre_constraints_note}")
            instruction = "\n\n".join(parts)

        result = await self._writer.process(
            AgentInput(
                task_type="chapter_writing",
                context=context_str,
                instruction=instruction,
            )
        )

        if result.success:
            chapter_id = f"ch_{chapter_number:03d}"
            self._storage.save_chapter(
                self._novel_id,
                chapter_id,
                result.content,
                result.metadata or {},
            )

        return SkillResult(
            success=result.success,
            content=result.content,
            data={"token_usage": result.token_usage, "cost": result.cost},
            error=result.error,
        )

    async def _legacy_write_scene_only(
        self,
        chapter_number: int,
        scene_num: int,
        scene_brief_fragment: str,
        prev_scene_ending: str = "",
    ) -> SkillResult:
        """Write a single scene (~1000 chars) without awareness of other scenes.

        Args:
            chapter_number: Chapter number (for context assembly).
            scene_num: Scene index (1, 2, 3).
            scene_brief_fragment: Scene-specific instructions extracted from the full brief.
            prev_scene_ending: Last 200 chars of the previous scene (Scene 2+ only).
        """
        self._ensure_init()
        assert self._writer is not None and self._storage is not None and self._context is not None

        outline = self._get_outline(chapter_number)
        if outline is None:
            return SkillResult(success=False, error=f"No outline found for chapter {chapter_number}.")

        chapter_id = f"ch_{chapter_number:03d}"
        runtime_packet = self._storage.load_runtime_brief(self._novel_id, chapter_id)
        if not runtime_packet:
            compile_result = await self.compile_runtime_brief(chapter_number)
            if compile_result.success:
                runtime_packet = compile_result.data

        messages = await self._context.assemble_writer(
            self._novel_id,
            outline,
            focused=True,
            runtime_packet=runtime_packet or {},
        )
        context_str = "\n\n".join(m["content"] for m in messages if m["role"] == "user")

        bridge_note = ""
        if prev_scene_ending:
            bridge_note = f"\n\n前一场景结尾（你只看到这200字，看不到前面的场景整体）：\n{prev_scene_ending}"

        instruction = "\n\n".join(
            [
                f"Write only scene {scene_num} of chapter {chapter_number} (about 900-1100 chars).",
                f"{scene_brief_fragment}{bridge_note}".strip(),
                "Rules:\n"
                "- Write only this scene. Do not set up later scenes.\n"
                "- Let the scene stop on its own beat. Do not add transition or summary lines.\n"
                f"- You do not know what scene {scene_num + 1} will contain, so do not bridge into it.\n"
                "- Target length is about 900-1100 chars.\n"
                "- Output scene prose only. No title and no section marker.",
            ]
        )

        result = await self._writer.process(
            AgentInput(
                task_type="scene_writing",
                context=context_str,
                instruction=instruction,
            )
        )

        return SkillResult(
            success=result.success,
            content=result.content,
            data={"scene_num": scene_num, "token_usage": result.token_usage, "cost": result.cost},
            error=result.error,
        )

    async def _legacy_write_by_scenes(self, chapter_number: int) -> SkillResult:
        """Legacy path: compose three scenes, assemble them, then run Disruptor."""
        self._ensure_init()
        assert self._storage is not None and self._disruptor is not None

        novel_dir = self._storage._novel_dir(self._novel_id)
        brief_path = novel_dir / "briefs" / f"ch_{chapter_number:03d}.brief.json"
        if not brief_path.exists():
            return SkillResult(
                success=False,
                error=f"WritingBrief not found: {brief_path}. Run write_chapter instead.",
            )

        brief = json.loads(brief_path.read_text(encoding="utf-8-sig"))
        scene_plan = brief.get("scene_plan") or []
        disorder_anchors = brief.get("disorder_anchors") or []

        def _scene_fragment(scene_idx: int) -> str:
            """Extract per-scene instructions from the full brief."""
            lines: list[str] = []
            title = brief.get("chapter_title") or brief.get("title") or ""
            if title:
                lines.append(f"章节：{title}")

            if scene_plan and scene_idx <= len(scene_plan):
                scene = scene_plan[scene_idx - 1]
                lines.append(f"本场景（Scene {scene_idx}）说明：")
                lines.append(f"- 目的：{scene.get('purpose', '')}")
                lines.append(f"- 焦点：{scene.get('focus', '')}")
                if scene.get("length"):
                    lines.append(f"- 预期长度：{scene['length']}")

            # Include hard_constraints and opening (for scene 1 only)
            if scene_idx == 1:
                opening = brief.get("opening") or {}
                if opening.get("hook"):
                    lines.append(f"开场画面：{opening['hook']}")
                if opening.get("first_sentence_hint"):
                    lines.append(f"首句提示：{opening['first_sentence_hint']}")

            hard_constraints = brief.get("hard_constraints") or []
            if hard_constraints:
                lines.append("硬约束：")
                for c in hard_constraints:
                    lines.append(f"- {c}")

            # Anti-AI from brief or genre
            anti_ai = brief.get("anti_ai_contract") or {}
            if not anti_ai:
                genre_cfg_path = novel_dir / "novel_genre_config.json"
                if genre_cfg_path.exists():
                    try:
                        anti_ai = (
                            json.loads(genre_cfg_path.read_text(encoding="utf-8-sig"))
                            .get("anti_ai_contract") or {}
                        )
                    except Exception:
                        pass
            if anti_ai.get("line_level_rewrite_rules"):
                lines.append("反AI规则：")
                for r in anti_ai["line_level_rewrite_rules"]:
                    lines.append(f"- {r}")
            if anti_ai.get("structural_rewrite_rules"):
                for r in anti_ai["structural_rewrite_rules"]:
                    lines.append(f"- {r}")

            # Cliffhanger only for last scene
            if scene_idx == 3:
                cliffhanger = brief.get("cliffhanger") or {}
                if isinstance(cliffhanger, dict) and cliffhanger.get("content"):
                    lines.append(f"结尾卡点（本章最后收尾）：{cliffhanger['content']}")
                elif cliffhanger:
                    lines.append(f"结尾卡点：{cliffhanger}")

            return "\n".join(lines)

        # ── Scene 1 ──
        s1 = await self.write_scene_only(chapter_number, 1, _scene_fragment(1))
        if not s1.success:
            return SkillResult(success=False, error=f"Scene 1 failed: {s1.error}")

        # ── Scene 2 ──
        s1_ending = s1.content[-200:] if s1.content else ""
        s2 = await self.write_scene_only(chapter_number, 2, _scene_fragment(2), s1_ending)
        if not s2.success:
            return SkillResult(success=False, error=f"Scene 2 failed: {s2.error}")

        # ── Scene 3 ──
        s2_ending = s2.content[-200:] if s2.content else ""
        s3 = await self.write_scene_only(chapter_number, 3, _scene_fragment(3), s2_ending)
        if not s3.success:
            return SkillResult(success=False, error=f"Scene 3 failed: {s3.error}")

        # ── Assembly ──
        chapter_title = brief.get("chapter_title") or brief.get("title") or f"第{chapter_number}章"
        assembled = f"# {chapter_title}\n\n{s1.content.strip()}\n\n{s2.content.strip()}\n\n{s3.content.strip()}"

        # ── Disruptor Pass ──
        import json as _json
        disorder_anchors_str = _json.dumps(disorder_anchors, ensure_ascii=False) if disorder_anchors else ""
        disrupt_result = await self._disruptor.process(
            AgentInput(
                task_type="structural_disruption",
                context=assembled,
                instruction=disorder_anchors_str,
            )
        )

        final_content = disrupt_result.content if disrupt_result.success and disrupt_result.content else assembled
        if not disrupt_result.success:
            logger.warning("Disruptor pass failed (%s), using assembled draft.", disrupt_result.error)

        # ── Save ──
        chapter_id = f"ch_{chapter_number:03d}"
        self._storage.save_chapter(self._novel_id, chapter_id, final_content, {})

        return SkillResult(
            success=True,
            content=final_content,
            data={
                "chapter_number": chapter_number,
                "scene_word_counts": [
                    self._count_story_chars(s1.content),
                    self._count_story_chars(s2.content),
                    self._count_story_chars(s3.content),
                ],
                "total_word_count": self._count_story_chars(final_content),
                "disruptor_ran": disrupt_result.success,
            },
        )

    def _build_segment_packet(
        self,
        chapter_number: int,
        runtime_packet: dict[str, Any],
        segment_index: int,
        prev_segment_ending: str = "",
        extra_notes: str = "",
    ) -> dict[str, Any]:
        segment_plan = runtime_packet.get("segment_plan") or []
        if not segment_plan:
            raise ValueError(f"No segment plan compiled for chapter {chapter_number}.")
        if segment_index < 1 or segment_index > len(segment_plan):
            raise IndexError(
                f"Segment index {segment_index} is out of range for chapter {chapter_number}."
            )

        segment = dict(segment_plan[segment_index - 1] or {})
        style_slot = str(segment.get("style_slot") or "cool_narration")
        style_cards = runtime_packet.get("segment_style_cards") or {}
        style_card = dict(style_cards.get(style_slot) or {})
        next_segment = dict(segment_plan[segment_index] or {}) if segment_index < len(segment_plan) else {}
        constraints = runtime_packet.get("director_constraints") or {}
        detail_ledger = runtime_packet.get("detail_ledger") or {}
        segment_details = (detail_ledger.get("segment_details") or {}).get(segment.get("segment_id") or "", [])
        tail_chars = int(constraints.get("previous_segment_tail_chars", 220) or 220)

        return {
            "chapter_number": chapter_number,
            "chapter_title": runtime_packet.get("chapter_title") or "",
            "chapter_mission": runtime_packet.get("chapter_mission") or "",
            "chapter_boundary": runtime_packet.get("chapter_boundary") or "",
            "draft_mode": runtime_packet.get("draft_mode") or "single_pass",
            "primary_conflict": runtime_packet.get("primary_conflict") or "",
            "deep_contradiction": runtime_packet.get("deep_contradiction") or "",
            "segment_index": segment_index,
            "segment_count": len(segment_plan),
            "segment": segment,
            "style_card": style_card,
            "segment_details": segment_details,
            "next_segment_role": next_segment.get("segment_role") or "",
            "detail_ledger_summary": {
                "forbidden_details": detail_ledger.get("forbidden_details") or [],
                "max_new_details_per_segment": detail_ledger.get("max_new_details_per_segment", 2),
                "max_new_named_nouns_per_segment": detail_ledger.get("max_new_named_nouns_per_segment", 1),
            },
            "stage_contract": runtime_packet.get("stage_contract") or {},
            "director_constraints": constraints,
            "bridge_contract": (runtime_packet.get("bridge_contract") or {}) if segment_index == 1 else {},
            "previous_segment_ending": (prev_segment_ending or "")[-tail_chars:],
            "ending_hook": runtime_packet.get("ending_hook") or "",
            "voice_anchor": runtime_packet.get("voice_anchor") or {},
            "extra_notes": extra_notes.strip(),
        }

    def _segment_max_tokens(self, segment_packet: dict[str, Any]) -> int:
        segment = segment_packet.get("segment") or {}
        target_words = int(segment.get("target_words") or 0)
        segment_role = str(segment.get("segment_role") or "")
        if segment_role == "ending_hook":
            return min(1200, max(420, int(target_words * 1.5) if target_words else 520))
        if target_words:
            return min(3200, max(900, int(target_words * 1.6)))
        return 1600

    async def _build_segment_writer_context(
        self,
        chapter_number: int,
        runtime_packet: dict[str, Any],
        segment_packet: dict[str, Any],
    ) -> str:
        runtime_voice = runtime_packet.get("voice_anchor") or {}
        segment_voice = segment_packet.get("voice_anchor") or {}
        required_details = [
            {
                "detail_key": item.get("detail_key"),
                "content": item.get("content"),
            }
            for item in (runtime_packet.get("required_details") or [])[:4]
            if isinstance(item, dict)
        ]
        segment_details = [
            {
                "detail_key": item.get("detail_key"),
                "content": item.get("content"),
            }
            for item in (segment_packet.get("segment_details") or [])[:2]
            if isinstance(item, dict)
        ]
        payload = {
            "writer_packet": {
                "chapter_number": runtime_packet.get("chapter_number") or chapter_number,
                "chapter_title": runtime_packet.get("chapter_title") or "",
                "chapter_mission": runtime_packet.get("chapter_mission") or "",
                "chapter_boundary": runtime_packet.get("chapter_boundary") or "",
                "draft_mode": runtime_packet.get("draft_mode") or "single_pass",
                "primary_conflict": runtime_packet.get("primary_conflict") or "",
                "deep_contradiction": runtime_packet.get("deep_contradiction") or "",
                "bridge_contract": runtime_packet.get("bridge_contract") or {},
                "ending_hook": runtime_packet.get("ending_hook") or "",
                "stage_contract": runtime_packet.get("stage_contract") or {},
                "required_details": required_details,
                "voice_anchor": {
                    "pov_voice": runtime_voice.get("pov_voice") or {},
                    "active_counterparty_voice": runtime_voice.get("active_counterparty_voice") or {},
                    "scene_voice_reminders": runtime_voice.get("scene_voice_reminders") or {},
                },
            },
            "current_segment": {
                "segment_index": segment_packet.get("segment_index") or 1,
                "segment_count": segment_packet.get("segment_count") or 1,
                "segment": {
                    "segment_id": (segment_packet.get("segment") or {}).get("segment_id") or "",
                    "segment_role": (segment_packet.get("segment") or {}).get("segment_role") or "",
                    "segment_goal": (segment_packet.get("segment") or {}).get("segment_goal") or "",
                    "conflict_payload": (segment_packet.get("segment") or {}).get("conflict_payload") or "",
                    "target_words": (segment_packet.get("segment") or {}).get("target_words") or 0,
                },
                "style_card": {
                    "style_slot": (segment_packet.get("style_card") or {}).get("style_slot") or "",
                    "tone": (segment_packet.get("style_card") or {}).get("tone") or "",
                },
                "segment_details": segment_details,
                "detail_ledger_summary": segment_packet.get("detail_ledger_summary") or {},
                "bridge_contract": segment_packet.get("bridge_contract") or {},
                "voice_anchor": {
                    "pov_voice": segment_voice.get("pov_voice") or {},
                    "active_counterparty_voice": segment_voice.get("active_counterparty_voice") or {},
                    "scene_voice_reminders": segment_voice.get("scene_voice_reminders") or {},
                },
            },
            "visible_previous_segment_tail": segment_packet.get("previous_segment_ending") or "",
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _build_segment_instruction(self, segment_packet: dict[str, Any]) -> str:
        segment = segment_packet.get("segment") or {}
        style_card = segment_packet.get("style_card") or {}
        segment_index = int(segment_packet.get("segment_index") or 1)
        segment_count = int(segment_packet.get("segment_count") or 1)
        next_segment_role = str(segment_packet.get("next_segment_role") or "").strip()
        detail_summary = segment_packet.get("detail_ledger_summary") or {}
        stage_contract = segment_packet.get("stage_contract") or {}
        director_constraints = segment_packet.get("director_constraints") or {}

        lines = [
            f"???{segment_packet.get('chapter_number')}???{segment_index}/{segment_count}????",
            "?????????????????????????????",
            "?????????????????????",
            "",
            f"??????{segment.get('segment_role', '')}",
            f"??????{segment.get('segment_goal', '')}",
            f"?????{segment.get('conflict_payload', '')}",
            f"?????{segment.get('target_words', 0)}",
            f"???{style_card.get('tone', '') or style_card.get('style_slot', segment.get('style_slot', ''))}",
        ]
        if next_segment_role and segment_index < segment_count:
            lines.append(f"??????{next_segment_role}????????????????????????")

        if segment_packet.get("previous_segment_ending"):
            lines.extend(
                [
                    "",
                    "上一段只允许你看到下面这点结尾，用来接状态，不代表整章信息：",
                    segment_packet["previous_segment_ending"],
                ]
            )
        if segment_packet.get("extra_notes"):
            lines.extend(["", "补充导演备注：", str(segment_packet["extra_notes"])])
        if segment_packet.get("ending_hook") and int(segment_packet.get("segment_index") or 0) == int(segment_packet.get("segment_count") or 0):
            lines.extend(
                [
                    "",
                    "本段是最后一段。",
                    f"- 本章硬卡点：{segment_packet.get('ending_hook')}",
                    "- 你必须在这个卡点上收束，不能越过卡点继续展开下一章内容。",
                ]
            )
        elif stage_contract.get("hard_stop_at_outline_hook"):
            stop_cues = [str(item).strip() for item in (stage_contract.get("hard_stop_cues") or []) if str(item).strip()]
            if stop_cues:
                lines.extend(
                    [
                        "",
                        f"本段还没到章末状态，不要提前写到这些状态词：{', '.join(stop_cues[:4])}",
                        "一旦写到这些状态，就等于越段越章。",
                    ]
                )
        if segment_packet.get("segment_details"):
            lines.extend(["", "当前段优先只用这些细节："])
            for item in segment_packet["segment_details"]:
                if isinstance(item, dict):
                    lines.append(f"- {item.get('content', '')}")

        blocked_terms: list[str] = []
        for group in ("reveal_blacklist",):
            blocked_terms.extend(str(term).strip() for term in (stage_contract.get(group) or []) if str(term).strip())
        blocked_terms = list(dict.fromkeys(blocked_terms))

        lines.extend(
            [
                "",
                "硬约束：",
                "- 先写主角动作、视线、停顿和旁白推进，再考虑解释。",
                "- 少比喻，少破折号，少解释；能直接写动作和物件，就不要写抽象判断。",
                "- 不要写先否定后定义的对照句，不要用破折号补定义，不要替读者总结意义。",
                f"- 每段最多新增细节 {detail_summary.get('max_new_details_per_segment', 2)} 个，"
                f"最多新增具名名词 {detail_summary.get('max_new_named_nouns_per_segment', 1)} 个。",
                "- 新增细节必须能从当前包里找到来源。",
                "- 直接输出这一段正文，不要解释你的写法。",
            ]
        )
        if (
            segment_packet.get("stage_contract", {}).get("hard_stop_at_outline_hook")
            and int(segment_packet.get("segment_index") or 0) == int(segment_packet.get("segment_count") or 0)
        ):
            lines.extend(
                [
                    "- 收口区不要用比喻，不要用破折号，不要排比铺陈。",
                    "- 收口区只保留动作、感官结果和最后一句钩子。",
                ]
            )
        if blocked_terms:
            lines.append(f"- 本段禁区：{', '.join(blocked_terms[:8])}")
        if director_constraints.get("preserve_segment_boundaries", False):
            lines.append("- 不要替前后段补写内容。")
        return "\n".join(lines)

    async def draft_chapter(self, chapter_number: int, brief_path: str | None = None) -> SkillResult:
        """Generate a chapter draft (no quality checks)."""
        self._ensure_init()
        assert self._writer is not None and self._storage is not None and self._context is not None

        outline = self._get_outline(chapter_number)
        if outline is None:
            return SkillResult(success=False, error=f"No outline found for chapter {chapter_number}.")

        brief_content = ""
        runtime_packet: dict[str, Any] = {}
        if brief_path:
            brief_file = Path(brief_path)
            if brief_file.exists():
                brief_content = brief_file.read_text(encoding="utf-8")
                logger.info("WritingBrief loaded from: %s", brief_path)
        else:
            novel_dir = self._storage._novel_dir(self._novel_id)
            auto_brief = novel_dir / "briefs" / f"ch_{chapter_number:03d}.brief.json"
            if auto_brief.exists():
                brief_content = auto_brief.read_text(encoding="utf-8")
                logger.info("WritingBrief auto-detected: %s", auto_brief)

        has_brief = bool(brief_content.strip())
        mode_note = self._build_writing_mode_note()
        if has_brief:
            readiness = await self.get_generation_readiness(chapter_number)
            readiness_data = readiness.data or {}
            if not readiness_data.get("ready"):
                return SkillResult(
                    success=False,
                    error=(
                        f"Generation blocked for ch_{chapter_number:03d}: "
                        + ", ".join(readiness_data.get("blocking_reasons") or ["generation_not_ready"])
                    ),
                    data=readiness_data,
                )
            compile_result = await self.compile_runtime_brief(chapter_number)
            if not compile_result.success:
                return compile_result
            runtime_packet = compile_result.data or {}

        messages = await self._context.assemble_writer(
            self._novel_id,
            outline,
            focused=has_brief,
            runtime_packet=runtime_packet if has_brief else None,
        )
        context_str = "\n\n".join(m["content"] for m in messages if m["role"] == "user")

        genre_constraints_note = ""
        if not has_brief:
            novel_dir = self._storage._novel_dir(self._novel_id)
            genre_config_path = novel_dir / "novel_genre_config.json"
            if genre_config_path.exists():
                try:
                    genre_cfg = json.loads(genre_config_path.read_text(encoding="utf-8"))
                    constraints = genre_cfg.get("scene_hard_constraints") or []
                    if constraints:
                        genre_constraints_note = "场景硬约束：\n" + "\n".join(f"- {c}" for c in constraints)
                except Exception:
                    pass

        instruction = f"Write chapter {chapter_number}: {outline.title}"
        if has_brief:
            runtime_packet_str = json.dumps(runtime_packet, ensure_ascii=False, indent=2) if runtime_packet else ""
            instruction = "\n\n".join(
                [
                    f"Write chapter {chapter_number}: {outline.title}",
                    "=== Current Mode ===\n" + (mode_note or "Stay aligned with the current project writing mode."),
                    "=== Writer Packet (single source of execution) ===\nFollow this packet strictly:\n\n"
                    + (runtime_packet_str or self._format_writing_brief(brief_content)),
                ]
            )
        elif mode_note or genre_constraints_note:
            parts = [instruction]
            if mode_note:
                parts.append(f"=== 当前写作模式 ===\n{mode_note}")
            if genre_constraints_note:
                parts.append(f"=== 场景约束 ===\n{genre_constraints_note}")
            instruction = "\n\n".join(parts)

        result = await self._writer.process(
            AgentInput(
                task_type="chapter_writing",
                context=context_str,
                instruction=instruction,
            )
        )

        return SkillResult(
            success=result.success,
            content=result.content,
            data={"token_usage": result.token_usage, "cost": result.cost},
            error=result.error,
        )

    async def write_scene_only(
        self,
        chapter_number: int,
        scene_num: int,
        scene_brief_fragment: str = "",
        prev_scene_ending: str = "",
        runtime_packet: dict[str, Any] | None = None,
    ) -> SkillResult:
        """Write one dynamic segment with only local packet visibility."""
        self._ensure_init()
        assert self._writer is not None and self._storage is not None and self._context is not None

        outline = self._get_outline(chapter_number)
        if outline is None:
            return SkillResult(success=False, error=f"No outline found for chapter {chapter_number}.")

        readiness = await self.get_generation_readiness(chapter_number)
        readiness_data = readiness.data or {}
        if not readiness_data.get("ready"):
            return SkillResult(
                success=False,
                error=(
                    f"Generation blocked for ch_{chapter_number:03d}: "
                    + ", ".join(readiness_data.get("blocking_reasons") or ["generation_not_ready"])
                ),
                data=readiness_data,
            )

        chapter_id = f"ch_{chapter_number:03d}"
        runtime_packet = runtime_packet or self._storage.load_runtime_brief(self._novel_id, chapter_id)
        if not runtime_packet:
            compile_result = await self.compile_runtime_brief(chapter_number)
            if not compile_result.success:
                return compile_result
            runtime_packet = compile_result.data or {}

        try:
            segment_packet = self._build_segment_packet(
                chapter_number,
                runtime_packet,
                scene_num,
                prev_segment_ending=prev_scene_ending,
                extra_notes=scene_brief_fragment,
            )
        except (IndexError, ValueError) as exc:
            return SkillResult(success=False, error=str(exc))

        context_str = await self._build_segment_writer_context(
            chapter_number,
            runtime_packet,
            segment_packet,
        )
        instruction = self._build_segment_instruction(segment_packet)

        result = await self._writer.process(
            AgentInput(
                task_type="segment_writing",
                context=context_str,
                instruction=instruction,
                max_tokens_override=self._segment_max_tokens(segment_packet),
            )
        )
        is_final_segment = int(segment_packet.get("segment_index") or 0) == int(segment_packet.get("segment_count") or 0)
        if (
            result.success
            and is_final_segment
            and segment_packet.get("stage_contract", {}).get("hard_stop_at_outline_hook")
        ):
            clamped = self._clamp_to_outline_hook(chapter_number, result.content or "", runtime_packet)
            if clamped:
                result.content = clamped

        violation_terms = self._segment_hard_violations(segment_packet, result.content or "")
        if result.success and violation_terms:
            repair_instruction = (
                instruction
                + "\n\n你刚才这段踩了硬禁令，必须立刻重写这一段。"
                + f"\n命中的禁词/禁区：{', '.join(violation_terms)}"
                + "\n删除这些内容，保持当前段职责，不准展开下一章，不准补神界机构和流程界面。"
            )
            if "__segment_length_overrun__" in violation_terms:
                target_words = int((segment_packet.get("segment") or {}).get("target_words") or 0)
                repair_instruction += (
                    "\nThis segment is too long. Rewrite it tighter without adding new events."
                    f"\nHard length target: about {max(220, int(target_words * 0.75))}-{max(420, int(target_words * 1.15))} Chinese characters."
                )
            if "__premature_ending_hook__" in violation_terms:
                repair_instruction += (
                    "\nYou used the chapter-ending hook too early."
                    "\nRemove the ending beat from this segment and stop on the current segment task only."
                )
            if "__premature_boundary_cue__" in violation_terms:
                repair_instruction += (
                    "\nYou crossed into the chapter-ending state too early."
                    "\nRemove the ending-state cues from this segment and stop before the chapter boundary."
                )
            if "__missing_ending_hook__" in violation_terms or "__ending_hook_overrun__" in violation_terms:
                repair_instruction += (
                    "\nThis is the last segment. Rewrite it as a short closing beat only."
                    "\nHard length: 180-320 Chinese characters."
                    "\nYou must end exactly on the outline hook and stop there."
                )
            repair = await self._writer.process(
                AgentInput(
                    task_type="segment_writing_repair",
                    context=context_str,
                    instruction=repair_instruction,
                    max_tokens_override=self._segment_max_tokens(segment_packet),
                )
            )
            if repair.success:
                if (
                    is_final_segment
                    and segment_packet.get("stage_contract", {}).get("hard_stop_at_outline_hook")
                ):
                    clamped = self._clamp_to_outline_hook(chapter_number, repair.content or "", runtime_packet)
                    if clamped:
                        repair.content = clamped
                repair_hits = self._segment_hard_violations(segment_packet, repair.content or "")
                if not repair_hits:
                    result = repair
                else:
                    violation_terms = repair_hits

        if (
            result.success
            and is_final_segment
            and segment_packet.get("stage_contract", {}).get("hard_stop_at_outline_hook")
        ):
            forced_hook = str(segment_packet.get("ending_hook") or "").strip()
            current_hits = self._segment_hard_violations(segment_packet, result.content or "")
            if forced_hook and current_hits and set(current_hits).issubset({"__missing_ending_hook__", "outline_boundary_missing", "outline_boundary_overrun", "__segment_length_overrun__"}):
                forced_content = forced_hook
                forced_hits = self._segment_hard_violations(segment_packet, forced_content)
                if not forced_hits:
                    result.content = forced_content
                    violation_terms = []

        remaining_hits = self._segment_hard_violations(segment_packet, result.content or "") if result.success else []
        if (
            result.success
            and segment_packet.get("stage_contract", {}).get("hard_stop_at_outline_hook")
            and remaining_hits
            and set(remaining_hits).issubset(
                {
                    "__missing_ending_hook__",
                    "__ending_hook_overrun__",
                    "outline_boundary_missing",
                    "outline_boundary_overrun",
                    "__segment_length_overrun__",
                }
            )
        ):
            exact_hook = str(segment_packet.get("ending_hook") or "").strip()
            if exact_hook:
                result.content = exact_hook
                remaining_hits = self._segment_hard_violations(segment_packet, result.content or "")
        if result.success and remaining_hits:
            return SkillResult(
                success=False,
                error=f"Segment {scene_num} unresolved hard violations: {', '.join(remaining_hits)}",
                data={
                    "scene_num": scene_num,
                    "segment_id": (segment_packet.get("segment") or {}).get("segment_id"),
                    "segment_role": (segment_packet.get("segment") or {}).get("segment_role"),
                    "hard_violations": remaining_hits,
                },
            )

        return SkillResult(
            success=result.success,
            content=result.content,
            data={
                "scene_num": scene_num,
                "segment_id": (segment_packet.get("segment") or {}).get("segment_id"),
                "segment_role": (segment_packet.get("segment") or {}).get("segment_role"),
                "token_usage": result.token_usage,
                "cost": result.cost,
            },
            error=result.error,
        )

    def _build_draft_groups(self, segment_plan: list[dict[str, Any]], draft_mode: str) -> list[list[int]]:
        if draft_mode != "split_halves" or len(segment_plan) < 4:
            return [list(range(1, len(segment_plan) + 1))]
        split_at = max(2, len(segment_plan) // 2)
        return [
            list(range(1, split_at + 1)),
            list(range(split_at + 1, len(segment_plan) + 1)),
        ]

    def _stitch_draft_halves(self, half_outputs: list[str]) -> str:
        cleaned_halves = [part.strip() for part in half_outputs if str(part or "").strip()]
        if not cleaned_halves:
            return ""
        stitched = cleaned_halves[0]
        for nxt in cleaned_halves[1:]:
            next_part = nxt
            first_paragraph = next_part.split("\n\n", 1)[0].strip()
            if first_paragraph and first_paragraph in stitched[-120:]:
                next_part = next_part[len(first_paragraph):].lstrip()
            if next_part:
                stitched = stitched.rstrip() + "\n\n" + next_part.lstrip()
        return stitched.strip()

    async def write_by_scenes(self, chapter_number: int) -> SkillResult:
        """Write a chapter by dynamically composing compiled segments."""
        self._ensure_init()
        assert self._storage is not None and self._disruptor is not None

        readiness = await self.get_generation_readiness(chapter_number)
        readiness_data = readiness.data or {}
        chapter_id = f"ch_{chapter_number:03d}"
        if not readiness_data.get("ready"):
            return SkillResult(
                success=False,
                error=(
                    f"Generation blocked for ch_{chapter_number:03d}: "
                    + ", ".join(readiness_data.get("blocking_reasons") or ["generation_not_ready"])
                ),
                data=readiness_data,
            )

        compile_result = await self.compile_runtime_brief(chapter_number)
        if not compile_result.success:
            return compile_result
        runtime_packet = compile_result.data or {}
        segment_plan = runtime_packet.get("segment_plan") or []
        constraints = runtime_packet.get("director_constraints") or {}
        draft_mode = str(runtime_packet.get("draft_mode") or "single_pass")
        bridge_contract = runtime_packet.get("bridge_contract") or {}
        ending_hook = str(runtime_packet.get("ending_hook") or runtime_packet.get("chapter_boundary") or "").strip()
        stage_contract = runtime_packet.get("stage_contract") or {}
        if not segment_plan:
            return SkillResult(success=False, error=f"No segment plan compiled for ch_{chapter_number:03d}.")

        brief = self._load_brief_payload(chapter_number)
        disorder_anchors = brief.get("disorder_anchors") or []
        segment_outputs: list[str] = []
        half_outputs: list[str] = []
        segment_word_counts: list[int] = []
        segment_roles: list[str] = []
        previous_segment_ending = ""
        for half_index, group in enumerate(self._build_draft_groups(segment_plan, draft_mode), start=1):
            current_half_outputs: list[str] = []
            for idx in group:
                segment = segment_plan[idx - 1]
                extra_notes_parts = [
                    f"segment_role={segment.get('segment_role', '')}",
                    f"segment_goal={segment.get('segment_goal', '')}",
                    f"draft_half={half_index}/{2 if draft_mode == 'split_halves' else 1}",
                ]
                if idx == 1:
                    entry_action = str(bridge_contract.get("entry_action") or "").strip()
                    must_answer = str(bridge_contract.get("must_answer") or "").strip()
                    if entry_action:
                        extra_notes_parts.append(f"entry_action={entry_action}")
                    if must_answer:
                        extra_notes_parts.append(f"must_answer={must_answer}")
                if idx == len(segment_plan):
                    if ending_hook:
                        extra_notes_parts.append(f"ending_hook={ending_hook}")

                segment_result = await self.write_scene_only(
                    chapter_number,
                    idx,
                    "\n".join(extra_notes_parts),
                    previous_segment_ending,
                    runtime_packet=runtime_packet,
                )
                if not segment_result.success:
                    raw_error = str(segment_result.error or "")
                    parsed_codes: list[str] = []
                    if ":" in raw_error:
                        for code in raw_error.split(":", 1)[1].split(","):
                            normalized = code.strip()
                            if normalized and re.fullmatch(r"[A-Za-z0-9_]+", normalized):
                                parsed_codes.append(normalized)
                    hard_fail_codes = ["segment_generation_failed", *parsed_codes]
                    hard_fail_codes = list(dict.fromkeys(hard_fail_codes))
                    partial_content = "\n\n".join(segment_outputs).strip()
                    rejected_payload = {
                        "chapter_id": chapter_id,
                        "chapter_number": chapter_number,
                        "status": "rejected",
                        "hard_fail_codes": hard_fail_codes,
                        "consistency": {},
                        "stage_contract": stage_contract,
                        "writer_packet_path": f"briefs/{chapter_id}.runtime.json",
                        "attempt_content": partial_content,
                    }
                    rejected_path = self._storage.save_rejected_attempt(self._novel_id, chapter_id, rejected_payload)
                    status_payload = self._save_chapter_status(
                        chapter_number,
                        "rejected",
                        hard_fail_codes=hard_fail_codes,
                        rejected_attempt_path=str(rejected_path),
                        consistency={},
                    )
                    return SkillResult(
                        success=False,
                        error=f"Segment {idx} failed: {segment_result.error}",
                        data={
                            "chapter_number": chapter_number,
                            "hard_fail_codes": hard_fail_codes,
                            "chapter_status": status_payload,
                            "rejected_attempt_path": str(rejected_path),
                        },
                    )

                segment_text = (segment_result.content or "").strip()
                current_half_outputs.append(segment_text)
                segment_outputs.append(segment_text)
                segment_word_counts.append(self._count_story_chars(segment_text))
                segment_roles.append(str(segment.get("segment_role") or ""))
                previous_segment_ending = segment_text[-220:] if segment_text else ""
            half_outputs.append("\n\n".join(current_half_outputs).strip())

        chapter_title = (
            runtime_packet.get("chapter_title")
            or brief.get("chapter_title")
            or brief.get("title")
            or f"Chapter {chapter_number}"
        )
        body = (
            self._stitch_draft_halves(half_outputs)
            if draft_mode == "split_halves"
            else "\n\n".join(segment_outputs).strip()
        )
        assembled = "# " + chapter_title + "\n\n" + body

        disrupt_result = SkillResult(success=False, content="", data={}, error="skipped_by_constraint")
        final_content = assembled
        if not constraints.get("disable_disruptor_reflow", False):
            import json as _json
            disorder_anchors_payload = {
                "anchors": disorder_anchors,
                "micro_only": bool(constraints.get("preserve_segment_boundaries", False)),
                "forbidden": [
                    "不要打乱段落顺序",
                    "不要新增未授权细节",
                    "不要把局部段落洗成统一作者腔",
                ],
            }
            disorder_anchors_str = _json.dumps(disorder_anchors_payload, ensure_ascii=False)
            disrupt_result = await self._disruptor.process(
                AgentInput(
                    task_type="structural_disruption",
                    context=assembled,
                    instruction=disorder_anchors_str,
                )
            )
            final_content = disrupt_result.content if disrupt_result.success and disrupt_result.content else assembled
            if not disrupt_result.success:
                logger.warning("Disruptor pass failed (%s), using assembled draft.", disrupt_result.error)

        return SkillResult(
            success=True,
            content=final_content,
            data={
                "chapter_number": chapter_number,
                "segment_count": len(segment_plan),
                "segment_roles": segment_roles,
                "segment_word_counts": segment_word_counts,
                "scene_word_counts": segment_word_counts,
                "draft_mode": draft_mode,
                "half_count": len(half_outputs),
                "shape_signature": runtime_packet.get("shape_signature") or "",
                "total_word_count": self._count_story_chars(final_content),
                "disruptor_ran": disrupt_result.success,
                "preserve_segment_boundaries": bool(constraints.get("preserve_segment_boundaries", False)),
                "postprocess_mode": constraints.get("postprocess_mode", "full"),
            },
        )

    async def _check_consistency_on_content(
        self,
        chapter_number: int,
        content: str,
    ) -> SkillResult:
        self._ensure_init()
        assert (
            self._checker is not None
            and self._storage is not None
            and self._memory is not None
            and self._context is not None
        )
        outline = self._get_outline(chapter_number)
        if outline is None:
            return SkillResult(success=False, error=f"No outline for chapter {chapter_number}.")

        ctx = self._memory.get_writer_context(outline)
        world_raw = self._storage.load_world_setting(self._novel_id)
        if world_raw:
            ctx["world_setting"] = world_raw
        ctx["fact_lock"] = await self._context.build_fact_lock(
            self._novel_id,
            outline,
            lookback=5,
        )

        report = await self._checker.check_with_retry(content, outline, ctx)

        issues_list = []
        for issue in report.issues:
            if isinstance(issue, dict):
                issues_list.append(issue)
            else:
                issues_list.append(issue.model_dump() if hasattr(issue, "model_dump") else vars(issue))

        return SkillResult(
            success=True,
            content=f"Consistency: {'PASS' if report.passed else 'FAIL'} ({len(report.issues)} issues)",
            data={"passed": report.passed, "issues": issues_list},
        )

    async def check_consistency(self, chapter_number: int) -> SkillResult:
        """Run consistency check on a written chapter."""
        self._ensure_init()
        assert self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")

        return await self._check_consistency_on_content(chapter_number, content)

    async def polish_chapter(
        self,
        chapter_number: int,
        instructions: str = "",
    ) -> SkillResult:
        """Polish a written chapter for style and prose quality."""
        self._ensure_init()
        assert self._polisher is not None and self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, meta = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")

        result = await self._polisher.polish(content, instructions)
        final_content = result.content

        if result.success and result.content:
            self._storage.save_chapter(
                self._novel_id, chapter_id, result.content, meta or {}
            )
            cleanup = self._sanitize_saved_chapter(chapter_number)
            saved_content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
            final_content = saved_content or result.content
        else:
            cleanup = {"changed": False, "removed_markers": []}

        return SkillResult(
            success=result.success,
            content=final_content,
            data={
                "token_usage": result.token_usage,
                "cost": result.cost,
                "artifact_cleanup": cleanup,
            },
            error=result.error,
        )

    async def apply_economy_edit(
        self,
        chapter_number: int,
        instructions: str = "",
    ) -> SkillResult:
        """Run economy editor pass to trim redundant exposition."""
        self._ensure_init()
        assert self._economy_editor is not None and self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, meta = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")

        result = await self._economy_editor.edit(content, instructions)
        final_content = result.content
        if result.success and result.content:
            self._storage.save_chapter(self._novel_id, chapter_id, result.content, meta or {})
            cleanup = self._sanitize_saved_chapter(chapter_number)
            saved_content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
            final_content = saved_content or result.content
        else:
            cleanup = {"changed": False, "removed_markers": []}

        return SkillResult(
            success=result.success,
            content=final_content,
            data={
                "token_usage": result.token_usage,
                "cost": result.cost,
                "artifact_cleanup": cleanup,
            },
            error=result.error,
        )

    async def review_depth(
        self,
        chapter_number: int,
        instructions: str = "",
    ) -> SkillResult:
        """Run depth reviewer and return structured JSON report."""
        self._ensure_init()
        assert self._depth_reviewer is not None and self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")

        runtime_packet = self._load_runtime_packet(chapter_number)
        if not instructions:
            instructions = json.dumps(
                {
                    "required_checks": [
                        "depth_from_conflict",
                        "avoid_exposition_lecturing",
                        "voice_consistency",
                        "humanness_dialogue",
                    ],
                    "runtime_packet": runtime_packet,
                },
                ensure_ascii=False,
                indent=2,
            )

        result = await self._depth_reviewer.review(content, instructions)
        parsed = result.metadata.get("parsed") if isinstance(result.metadata, dict) else {}
        if not parsed and result.content:
            try:
                parsed = json.loads(result.content)
            except Exception:
                parsed = {}
        return SkillResult(
            success=result.success,
            content=result.content,
            data={"review": parsed},
            error=result.error,
        )

    def _build_voice_fix_instructions(self, depth_review: dict[str, Any] | None = None) -> str:
        lines = [
            "优先保住对白的人味和角色差分，避免说明器口吻。",
            "把功能性解释对白压短，改成带立场和关系张力的说话方式。",
            "叙述可冷静，但不能落回报告腔。",
        ]
        if depth_review:
            findings = depth_review.get("findings") or depth_review.get("issues") or []
            if findings:
                lines.append("本轮重点修复：")
                for item in findings[:6]:
                    if isinstance(item, dict):
                        msg = item.get("description") or item.get("issue") or item.get("name")
                        if msg:
                            lines.append(f"- {msg}")
                    elif isinstance(item, str):
                        lines.append(f"- {item}")
        return "\n".join(lines)

    async def apply_voice_keeper(
        self,
        chapter_number: int,
        instructions: str = "",
    ) -> SkillResult:
        """Run voice keeper pass to stabilize narrative and dialogue voice."""
        self._ensure_init()
        assert self._voice_keeper is not None and self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, meta = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")

        result = await self._voice_keeper.keep_voice(content, instructions)
        final_content = result.content
        if result.success and result.content:
            self._storage.save_chapter(self._novel_id, chapter_id, result.content, meta or {})
            cleanup = self._sanitize_saved_chapter(chapter_number)
            saved_content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
            final_content = saved_content or result.content
        else:
            cleanup = {"changed": False, "removed_markers": []}

        return SkillResult(
            success=result.success,
            content=final_content,
            data={
                "token_usage": result.token_usage,
                "cost": result.cost,
                "artifact_cleanup": cleanup,
            },
            error=result.error,
        )

    async def assess_risk(self, chapter_number: int) -> SkillResult:
        """Run emotion/risk assessment on a chapter."""
        self._ensure_init()
        assert self._risk is not None and self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")

        outline = self._get_outline(chapter_number)
        if outline is None:
            return SkillResult(success=False, error=f"No outline for chapter {chapter_number}.")

        report = await self._risk.assess(content, outline)

        return SkillResult(
            success=True,
            content=(
                f"Risk: tension={report.tension_score} villain_iq={report.villain_iq} "
                f"difficulty={report.protagonist_difficulty} arc={report.arc_match} "
                f"rewrite={'YES' if report.rewrite_required else 'no'}"
            ),
            data={
                "tension_score": report.tension_score,
                "villain_iq": report.villain_iq,
                "protagonist_difficulty": report.protagonist_difficulty,
                "arc_match": report.arc_match,
                "rewrite_required": report.rewrite_required,
                "suggestions": report.suggestions,
            },
        )

    async def update_memory(self, chapter_number: int) -> SkillResult:
        """Update memory systems after a chapter is finalized."""
        self._ensure_init()
        assert self._memory is not None and self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")

        outline = self._get_outline(chapter_number)
        if outline is None:
            return SkillResult(success=False, error=f"No outline for chapter {chapter_number}.")

        await self._memory.update_after_chapter(content, outline)
        ledger_stats = self._memory.continuity_ledger.load(self._novel_id).get("stats", {})

        return SkillResult(
            success=True,
            content=f"Memory updated for {chapter_id}.",
            data={"continuity_ledger": ledger_stats},
        )

    async def rebuild_continuity_ledger(self) -> SkillResult:
        """Rebuild the continuity ledger from persisted summaries."""
        self._ensure_init()
        assert self._continuity_ledger is not None

        ledger = self._continuity_ledger.rebuild(self._novel_id, self._outlines)
        stats = ledger.get("stats", {})
        return SkillResult(
            success=True,
            content=(
                "Continuity ledger rebuilt: "
                f"{stats.get('chapter_count', 0)} chapters indexed."
            ),
            data=stats,
        )

    async def get_continuity_ledger(
        self,
        chapter_number: int | None = None,
    ) -> SkillResult:
        """Inspect the continuity ledger or build a chapter-specific fact lock."""
        self._ensure_init()
        assert self._continuity_ledger is not None

        ledger = self._continuity_ledger.load(self._novel_id)
        if chapter_number is None:
            return SkillResult(
                success=True,
                content=json.dumps(ledger, ensure_ascii=False, indent=2),
                data=ledger,
            )

        assert self._context is not None
        outline = self._get_outline(chapter_number)
        if outline is None:
            return SkillResult(success=False, error=f"No outline for chapter {chapter_number}.")

        fact_lock = await self._context.build_fact_lock(
            self._novel_id,
            outline,
            lookback=5,
        )
        related = self._continuity_ledger.find_related_records(
            self._novel_id,
            outline,
            limit=3,
        )
        return SkillResult(
            success=True,
            content=fact_lock,
            data={
                "stats": ledger.get("stats", {}),
                "related_records": related,
                "fact_lock": fact_lock,
            },
        )

    # ── debate ─────────────────────────────────────────────────────────

    async def run_debate(
        self,
        topic: str,
        npcs: list[dict[str, str]],
        context: str = "",
        max_rounds: int = 5,
    ) -> SkillResult:
        """Run a sandbox debate between NPCs.

        Args:
            topic: The debate topic / question.
            npcs: List of NPC dicts, each with at least ``name`` and ``stance``.
            context: Background context for the debate.
            max_rounds: Maximum debate rounds.
        """
        self._ensure_init()
        assert self._debater is not None

        result = await self._debater.run_debate(topic, npcs, context, max_rounds)

        transcript_text = "\n".join(
            f"[{s.speaker}] {s.content}" for s in result.transcript
        )

        return SkillResult(
            success=True,
            content=transcript_text,
            data={
                "rounds": result.rounds,
                "outcome": result.outcome,
                "character_changes": result.character_changes,
            },
        )

    # ── revision ───────────────────────────────────────────────────────

    async def revise_chapter(
        self, chapter_number: int, feedback: str
    ) -> SkillResult:
        """Revise a chapter based on free-form feedback."""
        self._ensure_init()
        assert self._writer is not None and self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, meta = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")

        outline = self._get_outline(chapter_number)
        result = await self._writer.revise(content, feedback, outline)
        final_content = result.content

        if result.success and result.content:
            self._storage.save_chapter(
                self._novel_id, chapter_id, result.content, meta or {}
            )
            cleanup = self._sanitize_saved_chapter(chapter_number)
            saved_content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
            final_content = saved_content or result.content
        else:
            cleanup = {"changed": False, "removed_markers": []}

        return SkillResult(
            success=result.success,
            content=final_content,
            data={"artifact_cleanup": cleanup},
            error=result.error,
        )

    # ── read helpers (for Director reasoning) ──────────────────────────

    async def get_world_setting(self) -> SkillResult:
        """Load and return the current world setting."""
        self._ensure_init()
        assert self._storage is not None

        data = self._storage.load_world_setting(self._novel_id)
        if not data:
            return SkillResult(success=False, error="No world setting found.")

        return SkillResult(
            success=True,
            content=json.dumps(data, ensure_ascii=False, indent=2),
            data=data,
        )

    async def get_outline(self, chapter_number: int | None = None) -> SkillResult:
        """Get outline — full or for a specific chapter."""
        self._ensure_init()

        if chapter_number is not None:
            outline = self._get_outline(chapter_number)
            if outline is None:
                return SkillResult(success=False, error=f"No outline for chapter {chapter_number}.")
            return SkillResult(
                success=True,
                content=outline.model_dump_json(indent=2),
                data=outline.model_dump(),
            )

        if not self._outlines:
            return SkillResult(success=False, error="No outline loaded.")

        summaries = [
            f"Ch{o.chapter_number}: {o.title} — {o.summary[:80]}"
            for o in self._outlines
        ]
        return SkillResult(
            success=True,
            content="\n".join(summaries),
            data={"total": len(self._outlines)},
        )

    async def get_chapter(self, chapter_number: int) -> SkillResult:
        """Load a written chapter's content."""
        self._ensure_init()
        assert self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, meta = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")

        return SkillResult(success=True, content=content, data=meta or {})

    async def get_memory_context(self, chapter_number: int) -> SkillResult:
        """Get assembled memory context for a chapter (what Writer would see)."""
        self._ensure_init()
        assert self._memory is not None

        outline = self._get_outline(chapter_number)
        if outline is None:
            return SkillResult(success=False, error=f"No outline for chapter {chapter_number}.")

        ctx = self._memory.get_writer_context(outline)
        return SkillResult(
            success=True,
            content=json.dumps(ctx, ensure_ascii=False, indent=2, default=str),
            data=ctx,
        )

    # ── batch writing (mode-aware) ────────────────────────────────────────────────

    async def batch_write(
        self,
        start_chapter: int,
        count: int,
    ) -> SkillResult:
        """批量写作 - 根据当前写作模式自动调整 pipeline.

        Args:
            start_chapter: Starting chapter number.
            count: Number of chapters to write.

        Returns:
            SkillResult with batch writing summary.
        """
        self._ensure_init()

        writing_mode = self._config.get_writing_mode()
        logger.info("Batch write: mode=%s, start=%d, count=%d", writing_mode, start_chapter, count)

        results = []
        failed = []

        for i in range(count):
            chapter_num = start_chapter + i
            logger.info("Writing chapter %d/%d: chapter %d", i + 1, count, chapter_num)

            result = await self.write_chapter(chapter_num)
            if result.success:
                results.append({
                    "chapter_number": chapter_num,
                    "word_count": result.data.get("word_count", 0),
                    "writing_mode": writing_mode,
                })
            else:
                failed.append({
                    "chapter_number": chapter_num,
                    "error": result.error,
                })

        total_words = sum(r.get("word_count", 0) for r in results)

        return SkillResult(
            success=len(results) > 0,
            content=f"Batch write done ({writing_mode}): {len(results)} chapters written, {len(failed)} failed. Total: {total_words} words",
            data={
                "writing_mode": writing_mode,
                "written_count": len(results),
                "failed_count": len(failed),
                "total_words": total_words,
                "results": results,
                "failed_chapters": failed,
            },
        )

    async def extend_story(
        self,
        add_chapters: int,
        new_arc_theme: str = "",
    ) -> SkillResult:
        """无限续写 - 修改全局提示词引入新地图/新反派.

        Args:
            add_chapters: Number of chapters to add to outline.
            new_arc_theme: 新篇章主题.

        Returns:
            SkillResult with new outline chapters.
        """
        self._ensure_init()
        assert self._plot_designer is not None and self._storage is not None

        if not self._outlines:
            return SkillResult(success=False, error="No existing outline. Run design_outline first.")

        last_chapter = self._outlines[-1]
        next_chapter_num = last_chapter.chapter_number + 1

        extension_prompt = f"""请为小说续写大纲，增加{add_chapters}章（第{next_chapter_num}章 - 第{next_chapter_num + add_chapters - 1}章）。

## 前情提要
- 最新章节：第{last_chapter.chapter_number}章 {last_chapter.title}
- 最新章节摘要：{last_chapter.summary[:200]}

## 新篇章要求
"""
        if new_arc_theme:
            extension_prompt += f"- **新篇章主题**: {new_arc_theme}\n"

        extension_prompt += """- 保持与已有大纲的连贯性
- 每章必须有明确的冲突和爽点
"""

        result = await self._plot_designer.process(
            AgentInput(
                task_type="outline_extension",
                context=extension_prompt,
                instruction="请生成新的章节大纲，JSON 格式，与已有大纲格式保持一致。",
            )
        )

        if not result.success:
            return SkillResult(success=False, error=result.error)

        try:
            new_outline_data = json.loads(result.content)
            self._storage.save_outline(self._novel_id, new_outline_data)
            novel_dir = self._storage._novel_dir(self._novel_id)
            self._outlines = load_outlines_for_novel(novel_dir)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning("Failed to parse new outline data: %s", e)
            return SkillResult(success=False, error=f"Failed to parse outline JSON: {e}")

        return SkillResult(
            success=True,
            content=f"Outline extended: added {add_chapters} chapters. Total chapters now: {len(self._outlines)}",
            data={
                "added_chapters": add_chapters,
                "total_chapters": len(self._outlines),
                "new_chapter_range": f"{next_chapter_num}-{next_chapter_num + add_chapters - 1}",
            },
        )

    # ── private helpers ────────────────────────────────────────────────

    def _get_outline(self, chapter_number: int) -> ChapterOutline | None:
        for o in self._outlines:
            if o.chapter_number == chapter_number:
                return o
        return None

    async def _rewrite_for_consistency(
        self, chapter_number: int, issues: list[dict]
    ) -> SkillResult:
        """Internal: rewrite chapter to fix consistency issues."""
        assert self._writer is not None and self._storage is not None

        chapter_id = f"ch_{chapter_number:03d}"
        content, meta = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")

        from src.models.data_models import ConsistencyIssue

        issue_objects = []
        for iss in issues:
            issue_objects.append(ConsistencyIssue(
                issue_type=iss.get("issue_type", "unknown"),
                severity=iss.get("severity", "warning"),
                description=iss.get("description", ""),
                suggestion=iss.get("suggestion", ""),
            ))

        result = await self._writer.revise_for_consistency(content, issue_objects)

        if result.success and result.content:
            self._storage.save_chapter(
                self._novel_id, chapter_id, result.content, meta or {}
            )

        return SkillResult(
            success=result.success,
            content=result.content,
            error=result.error,
        )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

session = NovelSession()
