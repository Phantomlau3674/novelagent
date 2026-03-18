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

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agents.base_agent import AgentInput
from src.agents.consistency_checker import ConsistencyCheckerAgent
from src.agents.disruptor import DisruptorAgent
from src.agents.emotion_risk_control import EmotionRiskControlAgent
from src.agents.pacing_optimizer import PacingOptimizerAgent
from src.agents.plot_designer import PlotDesignerAgent
from src.agents.sandbox_debater import SandboxDebaterAgent
from src.agents.style_polisher import StylePolisherAgent
from src.agents.world_builder import WorldBuilderAgent
from src.agents.writer import WriterAgent
from src.config import AppConfig, load_config, get_config
from src.context_assembler import ContextAssembler
from src.memory.memory_manager import MemoryManager
from src.models.data_models import ChapterOutline, WorldSetting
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
        target_word_count = int(
            brief.get("target_word_count")
            or density_requirements.get("target_word_count")
            or 3200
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
            or max(3, len(brief.get("scene_plan") or []))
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
                "name": "self_correcting_contrast",
                "pattern": r"不是[^。！？\n]{0,30}[，,]?(?:而)?是",
                "description": "自我纠正式叙述句，如‘不是X，而是Y’",
                "max_allowed": max_counts.get("self_correcting_contrast", 0),
            },
            {
                "name": "explanatory_bridge",
                "pattern": r"这意味着|换句话说|也就是说|简单来说|说白了|准确地说|更准确地说",
                "description": "解释型桥接词，像作者在替读者翻译",
                "max_allowed": max_counts.get("explanatory_bridge", 0),
            },
            {
                "name": "realization_summary",
                "pattern": r"他意识到|他忽然意识到|他明白了|此刻他明白|他终于知道|他终于明白|他知道",
                "description": "总结式收束，像在替画面下结论",
                "max_allowed": max_counts.get("realization_summary", 0),
            },
            {
                "name": "thesis_lead_in",
                "pattern": r"所以问题在这里|原来这个|问题重新定义|本质是|核心是|这只是原因之一",
                "description": "论点领句过重，像作者在写提纲结论",
                "max_allowed": max_counts.get("thesis_lead_in", 0),
            },
            {
                "name": "emotion_naming",
                "pattern": r"他不禁|他感到|他觉得|内心|五味杂陈|心头一紧|眼神复杂",
                "description": "情绪命名过直，像作者替人物报感受",
                "max_allowed": max_counts.get("emotion_naming", 0),
            },
            {
                "name": "dense_metaphor",
                "pattern": r"像[^。！？\n]{0,16}像[^。！？\n]{0,16}(?:像|又像)",
                "description": "连续比喻堆叠，容易显得像模型在抖机灵",
                "max_allowed": max_counts.get("dense_metaphor", 0),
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
            "重点：把作者替读者解释的句子改成现场动作、感官、阻碍或对白。",
            "如果一句话在下判断、再自我纠正、再总结，拆掉它，只留最具体的一层。",
            "零容忍句式：‘不是……而是……’、‘换句话说/也就是说’、‘他意识到/他明白了/他知道’。",
            "允许信息还在，但必须把解释句改成画面句、动作句、物件句或人物口头禅。",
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
        """Run the post-draft quality pipeline (consistency, polish, cleanup, risk, memory).

        Called by both write_chapter (after draft_chapter) and write_chapter_scene_mode
        (after write_by_scenes). Assumes the draft is already saved to disk.
        """
        writing_mode = self._config.get_writing_mode()
        mode_config = self._config.get_writing_mode_config()

        check = None
        pacing = None

        if writing_mode == "volume":
            if self._pacing_optimizer and not mode_config.get("skip_polish", True):
                pacing = await self._pacing_optimizer.optimize(
                    draft_content, chapter_number, writing_mode
                )
                if pacing.success and pacing.content:
                    chapter_id = f"ch_{chapter_number:03d}"
                    self._storage.save_chapter(
                        self._novel_id, chapter_id, pacing.content, pacing.metadata or {}
                    )
        else:
            for attempt in range(max_consistency_retries + 1):
                check = await self.check_consistency(chapter_number)
                if check.success and check.data.get("passed", True):
                    break
                if attempt < max_consistency_retries:
                    logger.info("Consistency failed, rewriting (attempt %d)...", attempt + 1)
                    issues = check.data.get("issues", [])
                    rewrite = await self._rewrite_for_consistency(chapter_number, issues)
                    if not rewrite.success:
                        return rewrite

            if writing_mode == "hybrid" and self._pacing_optimizer:
                pacing = await self._pacing_optimizer.analyze(
                    draft_content, chapter_number, writing_mode
                )

        polish = None
        if not mode_config.get("skip_polish", False):
            polish = await self.polish_chapter(chapter_number)
            if not polish.success:
                logger.warning("Polish failed, continuing with unpolished draft.")

        cleanup = self._sanitize_saved_chapter(chapter_number)
        ai_trace_cleanup = await self._enforce_ai_trace_cleanup(chapter_number)
        density_cleanup = await self._enforce_density_requirements(chapter_number, brief_path=brief_path)
        if density_cleanup.get("ran"):
            ai_trace_cleanup = await self._enforce_ai_trace_cleanup(chapter_number)

        risk = await self.assess_risk(chapter_number)
        if risk.data.get("rewrite_required"):
            logger.warning("Risk control flagged rewrite: %s", risk.data.get("suggestions"))

        await self.update_memory(chapter_number)

        content, _ = self._storage.load_chapter(self._novel_id, f"ch_{chapter_number:03d}")

        result_data: dict[str, Any] = {
            "chapter_number": chapter_number,
            "writing_mode": writing_mode,
            "consistency": check.data if check else {},
            "risk": risk.data if risk else {},
            "word_count": self._count_story_chars(content or ""),
            "artifact_cleanup": cleanup,
            "ai_trace_cleanup": ai_trace_cleanup,
            "density_cleanup": density_cleanup,
        }
        if pacing:
            result_data["pacing"] = pacing.metadata

        return SkillResult(success=True, content=content or "", data=result_data)

    async def write_chapter(
        self,
        chapter_number: int,
        max_consistency_retries: int = 1,
        brief_path: str | None = None,
    ) -> SkillResult:
        """Write a chapter through the full pipeline (mode-aware).

        Pipeline varies by writing mode:
        - quality: draft → consistency_check → polish → risk_assess → memory_update
        - volume: draft → pacing_optimize → risk_assess → memory_update
        - hybrid: draft → consistency_check → pacing_analyze → risk_assess → memory_update

        Args:
            chapter_number: 1-based chapter number.
            max_consistency_retries: Max times to rewrite on consistency failure.
            brief_path: Optional path to WritingBrief JSON file.
        """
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
        """Write a chapter using scene-split pipeline + post-draft quality passes.

        Pipeline:
          write_by_scenes (3×scene draft + Disruptor)
          → consistency_check → polish → AI cleanup → density → risk → memory
        """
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
        formatted_brief = self._format_writing_brief(brief_content) if has_brief else ""
        mode_note = self._build_writing_mode_note()

        # Assemble context. When a director brief exists, keep the context compact
        # so the writer focuses on the brief and immediate continuity instead of
        # drowning in raw JSON and redundant recap.
        messages = await self._context.assemble_writer(
            self._novel_id,
            outline,
            focused=has_brief,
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
        instruction = f"请创作第{chapter_number}章：{outline.title}"
        if has_brief:
            instruction = f"""请创作第{chapter_number}章：{outline.title}

=== 当前写作模式 ===
{mode_note or "请保持与项目当前写作模式一致。"}

=== 导演写作简报（WritingBrief）===
以下是本章的详细写作指令，请严格遵循：

{formatted_brief}

=== 写作简报结束 ==="""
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

    async def write_scene_only(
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

        messages = await self._context.assemble_writer(
            self._novel_id, outline, focused=True
        )
        context_str = "\n\n".join(m["content"] for m in messages if m["role"] == "user")

        bridge_note = ""
        if prev_scene_ending:
            bridge_note = f"\n\n前一场景结尾（你只看到这200字，看不到前面的场景整体）：\n{prev_scene_ending}"

        instruction = f"""请只写第{chapter_number}章的第{scene_num}个场景（约900-1100字）。

{scene_brief_fragment}{bridge_note}

重要约束：
- 你现在只写这一个场景。不要展望后续场景。不要为全章弧线服务。
- 场景自身结束即可收尾，不要写"过渡句"或"总结句"
- 你不知道第{scene_num + 1}个场景（如果有）会写什么——不要为它铺垫或制造呼应
- 目标字数约 900-1100 字
- 直接输出场景正文，不要标题，不要分节标记"""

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

    async def write_by_scenes(self, chapter_number: int) -> SkillResult:
        """Write a chapter by composing 3 independent scenes + Disruptor pass.

        Pipeline:
          Scene 1 (no prior context)
          Scene 2 (only sees Scene 1's last 200 chars)
          Scene 3 (only sees Scene 2's last 200 chars)
          Assembly
          Disruptor Pass (breaks cross-scene symmetry, plants noise details)
          Save assembled draft

        Reads the chapter brief to extract per-scene fragments.
        """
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

    async def check_consistency(self, chapter_number: int) -> SkillResult:
        """Run consistency check on a written chapter."""
        self._ensure_init()
        assert (
            self._checker is not None
            and self._storage is not None
            and self._memory is not None
            and self._context is not None
        )

        chapter_id = f"ch_{chapter_number:03d}"
        content, _ = self._storage.load_chapter(self._novel_id, chapter_id)
        if not content:
            return SkillResult(success=False, error=f"Chapter {chapter_id} not found.")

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
