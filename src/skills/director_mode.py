"""Director mode command adapter for brief-driven novel writing pipelines.

This module keeps a stable CLI for chapter operations while delegating heavy
work to ``src.skills_core.NovelSession``.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.utils.outline_loader import load_outline_payload_for_novel


@dataclass
class DirectorReport:
    """Global status report returned by Director mode."""

    novel_id: str
    current_chapter: int
    written_chapters: list[int]
    outline_chapters: int
    rhythm_analysis: str = ""
    foreshadowing_status: list[dict[str, Any]] = field(default_factory=list)
    character_arcs: list[dict[str, Any]] = field(default_factory=list)


class DirectorMode:
    """Entry point for context collection and pipeline execution."""

    def __init__(self) -> None:
        self._novel_id: str = ""
        self._novel_dir: Path | None = None
        self._outline: dict[str, Any] | None = None
        self._world_setting: dict[str, Any] | None = None
        self._characters: dict[str, Any] | None = None
        self._session: Any = None
        self._initialized: bool = False
        self._written_chapters: list[int] = []

    async def activate(self, novel_id: str) -> DirectorReport:
        """Initialize one novel project session for director operations."""
        self._novel_id = novel_id
        self._novel_dir = Path(f"data/novels/{novel_id}")

        self._outline = load_outline_payload_for_novel(self._novel_dir)
        self._world_setting = self._load_json("world_setting.json")
        self._characters = self._load_json("characters.json")

        from src.config import load_config
        load_config("config/settings.yaml")

        from src.skills_core import session as main_session
        await main_session.init(novel_id)
        self._session = main_session
        self._written_chapters = self._get_written_chapters()
        self._initialized = True
        return await self._generate_director_report()

    def _ensure_init(self) -> None:
        if not self._initialized:
            raise RuntimeError("Director mode is not activated. Call activate() first.")

    def _load_json(self, filename: str) -> dict[str, Any] | None:
        path = self._novel_dir / filename if self._novel_dir else Path(filename)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8-sig"))

    def _load_chapter(self, chapter_num: int) -> str | None:
        path = self._novel_dir / "chapters" / f"ch_{chapter_num:03d}.md"
        if path.exists():
            return path.read_text(encoding="utf-8")
        return None

    def _load_summary(self, chapter_num: int) -> dict[str, Any] | None:
        path = self._novel_dir / "summaries" / f"ch_{chapter_num:03d}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8-sig"))
        return None

    def _load_brief(self, chapter_num: int) -> dict[str, Any] | None:
        path = self._novel_dir / "briefs" / f"ch_{chapter_num:03d}.brief.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8-sig"))
        return None

    def _load_chapter_status(self, chapter_num: int) -> dict[str, Any] | None:
        path = self._novel_dir / "reviews" / "status" / f"ch_{chapter_num:03d}.status.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8-sig"))
        return None

    def _get_stage_contract(self, chapter_num: int) -> dict[str, Any]:
        profile = self._load_json("director_profile.json") or {}
        contracts = profile.get("stage_contracts") or {}
        default_contract = dict(contracts.get("default") or {})
        chapter_overrides = contracts.get("chapter_overrides") or {}
        override = dict(chapter_overrides.get(str(chapter_num)) or chapter_overrides.get(chapter_num) or {})
        merged = dict(default_contract)
        merged.update(override)
        for key in (
            "allowed_spaces",
            "forbidden_spaces",
            "allowed_interactions",
            "forbidden_actions",
            "allowed_institutions",
            "forbidden_institutions",
            "reveal_blacklist",
        ):
            merged[key] = list(merged.get(key) or [])
        return merged

    def _load_chapter_shape(self, chapter_num: int) -> dict[str, Any] | None:
        path = self._novel_dir / "briefs" / f"ch_{chapter_num:03d}.shape.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8-sig"))
        return None

    def _load_outline_discussion_packet(self) -> dict[str, Any] | None:
        path = self._novel_dir / "outline_discussion_packet.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8-sig"))
        return None

    def _get_written_chapters(self) -> list[int]:
        chapters_dir = self._novel_dir / "chapters"
        if not chapters_dir.exists():
            return []
        chapters: list[int] = []
        for p in chapters_dir.glob("ch_*.md"):
            try:
                chapters.append(int(p.stem.split("_")[1]))
            except Exception:
                continue
        return sorted(chapters)

    def _get_chapter_outline(self, chapter_num: int) -> dict[str, Any] | None:
        if not self._outline:
            return None
        chapters = self._outline.get("chapters")
        if isinstance(chapters, list):
            for chapter in chapters:
                if chapter.get("chapter_number") == chapter_num:
                    return chapter
            return None
        for volume in self._outline.get("volumes", []):
            for chapter in volume.get("chapters", []):
                if chapter.get("chapter_number") == chapter_num:
                    return chapter
        return None

    def _get_outline_chapter_count(self) -> int:
        if not self._outline:
            return 0
        chapters = self._outline.get("chapters")
        if isinstance(chapters, list):
            return len(chapters)
        total = 0
        for volume in self._outline.get("volumes", []):
            total += len(volume.get("chapters", []))
        return total

    def _analyze_rhythm(self) -> str:
        if not self._session or not getattr(self._session, "_memory", None):
            return "memory_not_initialized"
        try:
            analysis = self._session._memory.long_term.get_rhythm_analysis()
            return str(analysis.get("suggestion", "insufficient_data"))
        except Exception:
            return "insufficient_data"

    def _get_foreshadowing_status(self) -> list[dict[str, Any]]:
        if not self._session or not getattr(self._session, "_memory", None):
            return []
        try:
            return self._session._memory.long_term.get_foreshadowing_status()
        except Exception:
            return []

    def _get_character_arcs(self) -> list[dict[str, Any]]:
        if not self._characters:
            return []
        arcs: list[dict[str, Any]] = []
        for name, char_data in self._characters.get("characters", {}).items():
            arcs.append(
                {
                    "name": name,
                    "current_status": char_data.get("current_status", {}),
                    "goals": char_data.get("goals", []),
                }
            )
        return arcs

    async def _generate_director_report(self) -> DirectorReport:
        self._ensure_init()
        return DirectorReport(
            novel_id=self._novel_id,
            current_chapter=max(self._written_chapters, default=0) + 1,
            written_chapters=self._written_chapters,
            outline_chapters=self._get_outline_chapter_count(),
            rhythm_analysis=self._analyze_rhythm(),
            foreshadowing_status=self._get_foreshadowing_status(),
            character_arcs=self._get_character_arcs(),
        )

    def _default_forbidden_reveals(self, chapter_num: int) -> list[str]:
        if chapter_num > 20:
            return []
        return [
            "1793",
            "鸦片战争",
            "明初海禁",
            "共同虚构",
            "路径依赖",
            "文明基因",
            "历史决定论",
        ]

    def _build_default_density_requirements(
        self,
        chapter_num: int,
        brief: dict[str, Any],
        outline: dict[str, Any] | None,
    ) -> dict[str, Any]:
        target_word_count = int(brief.get("target_word_count") or 3200)
        min_word_count = int(brief.get("min_word_count") or max(3000, target_word_count - 250))
        max_word_count = int(brief.get("max_word_count") or max(4000, target_word_count + 400))
        scene_plan = brief.get("scene_plan") or []
        minimum_scene_count = max(3, len(scene_plan) if isinstance(scene_plan, list) else 0)
        chapter_title = brief.get("title") or (outline or {}).get("title") or f"Chapter {chapter_num}"
        return {
            "chapter_title": chapter_title,
            "target_word_count": target_word_count,
            "min_word_count": min_word_count,
            "max_word_count": max_word_count,
            "underflow_tolerance": 80,
            "overflow_tolerance": 1200,
            "minimum_scene_count": minimum_scene_count,
            "required_micro_layers_per_scene": 3,
            "minimum_scene_layers": [
                "action progression",
                "object or environment anchor",
                "reaction or dialogue pressure",
            ],
            "expansion_policy": "Expand existing scenes instead of adding new events when chapter is thin.",
            "short_paragraph_guardrail": "Avoid too many consecutive micro fragments.",
        }

    def _build_bridge_contract(
        self,
        chapter_num: int,
        outline: dict[str, Any] | None,
        previous_ending: str,
        previous_summary: dict[str, Any] | None,
        previous_brief: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if chapter_num <= 1:
            return {"required": False, "note": "Chapter 1 does not need a previous-episode bridge."}
        previous_outline = self._get_chapter_outline(chapter_num - 1)
        previous_outline_hook = str((previous_outline or {}).get("cliffhanger") or "").strip()
        prev_hook = ""
        cliffhanger = (previous_brief or {}).get("cliffhanger") or {}
        if isinstance(cliffhanger, dict):
            prev_hook = str(cliffhanger.get("next_chapter_hook") or cliffhanger.get("content") or "").strip()
        elif cliffhanger:
            prev_hook = str(cliffhanger).strip()
        summary_hook = ""
        hooks = (previous_summary or {}).get("cliffhangers") or []
        if hooks:
            summary_hook = str(hooks[0]).strip()
        authoritative_hook = previous_outline_hook or prev_hook or summary_hook
        return {
            "required": True,
            "bridge_source_mode": "outline_first",
            "previous_end_excerpt": "",
            "previous_outline_hook": previous_outline_hook,
            "previous_hook": authoritative_hook,
            "authoritative_previous_hook": authoritative_hook,
            "previous_brief_hook": prev_hook,
            "summary_hook": summary_hook,
            "current_outline_focus": (outline or {}).get("summary", ""),
            "opening_questions": [
                "How does the opening inherit previous-ending state?",
                "If scene/time jumps, what action bridges the jump?",
                "Which prior hook is answered in the first 120-180 chars?",
            ],
            "enforcement_note": "Bridge first, then rise.",
        }

    def _normalize_brief(self, chapter_num: int, brief: dict[str, Any]) -> dict[str, Any]:
        outline = self._get_chapter_outline(chapter_num)
        normalized = dict(brief or {})
        normalized.setdefault("chapter_number", chapter_num)
        if outline and not normalized.get("title"):
            normalized["title"] = outline.get("title", "")

        defaults = self._build_default_density_requirements(chapter_num, normalized, outline)
        normalized["target_word_count"] = int(normalized.get("target_word_count") or defaults["target_word_count"])
        normalized["min_word_count"] = int(normalized.get("min_word_count") or defaults["min_word_count"])
        normalized["max_word_count"] = int(normalized.get("max_word_count") or defaults["max_word_count"])

        merged_density = dict(defaults)
        merged_density.update(normalized.get("density_requirements") or {})
        normalized["density_requirements"] = merged_density

        if not normalized.get("expansion_targets"):
            normalized["expansion_targets"] = [
                "Add one concrete object anchor per major scene.",
                "Follow explanation with action or dialogue pressure.",
                "Use visible transition actions on scene/time/location shift.",
            ]

        if not normalized.get("anti_ai_contract"):
            genre_contract = (self._load_json("novel_genre_config.json") or {}).get("anti_ai_contract") or {}
            if genre_contract:
                normalized["anti_ai_contract"] = genre_contract

        if not normalized.get("disorder_anchors"):
            normalized["disorder_anchors"] = [
                {
                    "anchor_type": "paragraph_length_break",
                    "scene_hint": "after any long paragraph",
                    "instruction": "insert one short concrete action line (4-8 chars)",
                },
                {
                    "anchor_type": "unanswered_line",
                    "scene_hint": "dialogue scene",
                    "instruction": "leave one key line unanswered and cut to action",
                },
            ]

        outline_summary = str((outline or {}).get("summary") or "").strip()
        normalized.setdefault("chapter_mission", outline_summary.split("。")[0].strip() if outline_summary else "")
        normalized.setdefault("surface_conflict", "")
        normalized.setdefault("deep_contradiction", "")
        normalized.setdefault("unsaid_truth", "")
        normalized.setdefault("depth_carrier", "conflict")
        normalized.setdefault("allowed_reveals", [])

        forbidden = list(normalized.get("forbidden_reveals") or [])
        for term in self._default_forbidden_reveals(chapter_num):
            if term not in forbidden:
                forbidden.append(term)
        normalized["forbidden_reveals"] = forbidden

        if not normalized.get("reflection_budget"):
            normalized["reflection_budget"] = {
                "max_points": 2 if chapter_num <= 20 else 3,
                "max_chars_per_point": 90 if chapter_num <= 20 else 120,
                "must_attach_to_scene": True,
            }
        normalized.setdefault("cutlist", [])
        normalized.setdefault("scene_question", [])
        normalized.setdefault("scene_block", [])
        normalized.setdefault("scene_turn", [])
        normalized.setdefault("scene_aftertaste", [])
        return normalized

    def _get_reveal_rule(self, chapter_num: int) -> dict[str, Any]:
        profile = self._load_json("director_profile.json") or {}
        for item in profile.get("reveal_ladder", []):
            if int(item.get("chapter_number", -1)) == chapter_num:
                return item
        return {}

    def _get_discussion_entry(self, chapter_num: int) -> dict[str, Any]:
        packet = self._load_outline_discussion_packet() or {}
        for item in packet.get("chapters", []):
            if int(item.get("chapter_number", -1)) == chapter_num:
                return item
        return {}

    def _infer_depth_bundle(
        self,
        chapter_num: int,
        outline: dict[str, Any] | None,
        discussion: dict[str, Any],
        shape: dict[str, Any],
    ) -> tuple[str, str, str, str]:
        summary = str((outline or {}).get("summary") or "").strip()
        chapter_type = str(shape.get("chapter_type") or discussion.get("chapter_type") or "").strip()

        project_overrides: dict[int, tuple[str, str, str, str]] = {
            1: (
                "让读者先信席德是能在极端状态下仍维持系统判断的人。",
                "身体正在掉线，职业判断却还在硬撑。",
                "有人比席德更早知道，他会在这一刻被系统接走。",
                "死亡压力",
            ),
            2: (
                "第一次亮出神界与光脉，但重心落在席德认出那道旧伤。",
                "奇观先砸下来，真正抓住席德的却是中华脉上的暗纹。",
                "那条暗纹不是自然噪点，它指向一段人人都知道却没人当场说破的历史伤口。",
                "旧伤识别",
            ),
            3: (
                "把录用流程写成冷测压，不写成说明会。",
                "席德以为自己在看系统，系统也在看他配不配被放进来。",
                "系统录用他，不等于系统愿意让他碰那道真正的伤口。",
                "流程压力",
            ),
            4: (
                "让林站成制度幸存者，把席德挡在权限墙外。",
                "席德刚想动，制度先把他的手按住。",
                "在这里活下来的人，往往不是知道得最多的人，而是最懂边界的人。",
                "权限阻隔",
            ),
            5: (
                "把七脉格局立起来，但收束在中华脉受压与全球对照的刺痛感上。",
                "中华脉最粗却带伤，放到全球对照里反而更显出结构压力。",
                "大陆不等于文明谱系，真正危险的是读者和席德都太容易把眼前强国看成原生脉的延续。",
                "全球对照",
            ),
        }
        if chapter_num in project_overrides:
            return project_overrides[chapter_num]

        mission = summary.split("。")[0].strip() if summary else ""
        if chapter_type == "procedure":
            return (
                mission or "推进制度流程，同时压住解释冲动。",
                discussion.get("true_conflict") or mission,
                "系统给出的入口，总带着它不肯明说的代价。",
                "制度压力",
            )
        if chapter_type == "observation":
            return (
                mission or "通过观察推进认知，不把观察写成讲义。",
                discussion.get("true_conflict") or mission,
                "看见得越多，越会发现表面秩序下面并不均衡。",
                "观察落差",
            )
        return (
            mission or "推进本章主事并留下下一章接口。",
            discussion.get("true_conflict") or mission,
            "真正关键的信息还没有被明说。",
            "冲突承压",
        )

    def _infer_word_contract(self, chapter_num: int, shape: dict[str, Any]) -> tuple[int, int, int]:
        segment_count = len(shape.get("segment_plan") or [])
        if chapter_num == 1:
            return 3200, 3000, 3600
        target = 3200 + max(segment_count - 5, 0) * 120
        if chapter_num <= 5:
            target = max(target, 3300)
        target = min(target, 3900)
        minimum = max(3000, target - 250)
        maximum = max(4000, target + 450)
        return target, minimum, maximum

    def _build_scene_plan_from_shape(
        self,
        chapter_num: int,
        outline: dict[str, Any] | None,
        shape: dict[str, Any],
    ) -> list[dict[str, Any]]:
        summary = str((outline or {}).get("summary") or "").strip()
        segments = shape.get("segment_plan") or []
        scene_plan: list[dict[str, Any]] = []
        for idx, segment in enumerate(segments, start=1):
            role = str(segment.get("segment_role") or f"segment_{idx}")
            purpose = str(segment.get("segment_goal") or "").strip()
            focus = str(segment.get("conflict_payload") or summary).strip()
            if len(focus) > 90:
                focus = f"{focus[:90].rstrip('，。；、 ')}……"
            constraint_parts = list(segment.get("forbidden_moves") or [])
            if segment.get("allowed_exposition"):
                constraint_parts.append(f"只允许这些解释：{', '.join(segment.get('allowed_exposition') or [])}")
            scene_plan.append(
                {
                    "scene_number": idx,
                    "scene_type": role,
                    "purpose": purpose,
                    "length_hint": f"{int(segment.get('target_words') or 450)} 字左右",
                    "focus": focus,
                    "constraint_check": "；".join(constraint_parts[:3]) if constraint_parts else "按本段职责推进，不额外解释。",
                }
            )
        return scene_plan

    def _build_character_notes(
        self,
        chapter_num: int,
        involved_characters: list[str],
        character_states: dict[str, Any],
    ) -> dict[str, Any]:
        notes: dict[str, Any] = {}
        for name in involved_characters:
            state = character_states.get(name) or {}
            voice = state.get("voice") or {}
            current_status = state.get("current_status") or {}
            goals = state.get("goals") or []
            current_summary = current_status if isinstance(current_status, str) else "；".join(
                f"{key}:{value}" for key, value in current_status.items() if value
            )
            voice_summary = ""
            if isinstance(voice, dict):
                voice_summary = "；".join(str(value) for value in voice.values() if value)[:120]
            elif voice:
                voice_summary = str(voice)
            notes[name] = {
                "current_state": current_summary or f"第 {chapter_num} 章出场角色",
                "voice_reminder": voice_summary or "对白按关系和压力走，不替作者解释意义。",
                "goal_this_chapter": goals[0] if goals else "推动本章冲突。",
            }
        return notes

    def _build_brief_payload(self, chapter_num: int) -> dict[str, Any]:
        outline = self._get_chapter_outline(chapter_num) or {}
        context = self.collect_context(chapter_num)
        shape = self._load_chapter_shape(chapter_num) or {}
        discussion = self._get_discussion_entry(chapter_num)
        reveal_rule = self._get_reveal_rule(chapter_num)
        existing = self._load_brief(chapter_num) or {}
        title = str(outline.get("title") or existing.get("title") or f"Chapter {chapter_num}")
        summary = str(outline.get("summary") or "").strip()
        involved_characters = list(outline.get("involved_characters") or [])
        chapter_mission, surface_conflict, deep_contradiction, depth_carrier = self._infer_depth_bundle(
            chapter_num=chapter_num,
            outline=outline,
            discussion=discussion,
            shape=shape,
        )
        unsaid_truth = deep_contradiction
        if chapter_num <= 5:
            unsaid_truth = {
                1: "有人提前知道席德会在这一刻掉线。",
                2: "那道暗纹背后的年份，席德心里已经认出来了。",
                3: "被录用不代表被信任。",
                4: "林没有在教他，而是在先保住他别犯大错。",
                5: "中华的伤放到全球文明对照里，会显得更刺眼。",
            }[chapter_num]
        target_word_count, min_word_count, max_word_count = self._infer_word_contract(chapter_num, shape)
        scene_plan = self._build_scene_plan_from_shape(chapter_num, outline, shape)
        chapter_type = str(shape.get("chapter_type") or discussion.get("chapter_type") or "")
        opening_interface = shape.get("opening_interface") or {}
        ending_interface = shape.get("ending_interface") or {}
        first_segment = (shape.get("segment_plan") or [{}])[0]
        last_segment = (shape.get("segment_plan") or [{}])[-1]
        genre_config = context.get("genre_config") or {}
        anti_ai_contract = genre_config.get("anti_ai_contract") or existing.get("anti_ai_contract") or {}
        novel_constraints = dict(existing.get("novel_constraints") or {})
        if not novel_constraints:
            novel_constraints = {
                "genre": genre_config.get("genre") or "director_runtime",
                "scene_hard_constraints": genre_config.get("scene_hard_constraints") or [],
                "character_voice_reminders": genre_config.get("character_voice_reminders") or {},
            }
        opening_hook = str(opening_interface.get("entry_action") or first_segment.get("conflict_payload") or summary).strip()
        if len(opening_hook) > 72:
            opening_hook = f"{opening_hook[:72].rstrip('，。；、 ')}……"
        current_outline_hook = str(outline.get("cliffhanger") or ending_interface.get("target_hook") or "").strip()
        next_outline = self._get_chapter_outline(chapter_num + 1)
        next_hook = str(
            (next_outline or {}).get("cliffhanger")
            or (next_outline or {}).get("summary")
            or (next_outline or {}).get("title")
            or summary
        ).strip()

        style_label = ((self._load_json("director_profile.json") or {}).get("style_canon") or {}).get("label") or "director_4_runtime"
        bridge_contract = context.get("bridge_contract") or {}
        stage_contract = context.get("stage_contract") or self._get_stage_contract(chapter_num)
        previous_hook = str(
            bridge_contract.get("authoritative_previous_hook")
            or bridge_contract.get("previous_hook")
            or context.get("previous_brief_hook")
            or ""
        ).strip()

        brief = dict(existing)
        brief.update(
            {
                "chapter_number": chapter_num,
                "title": title,
                "chapter_title": title,
                "target_word_count": target_word_count,
                "min_word_count": min_word_count,
                "max_word_count": max_word_count,
                "chapter_mission": reveal_rule.get("chapter_mission") or chapter_mission,
                "surface_conflict": discussion.get("true_conflict") or surface_conflict,
                "deep_contradiction": reveal_rule.get("deep_contradiction") or deep_contradiction,
                "unsaid_truth": reveal_rule.get("unsaid_truth") or unsaid_truth,
                "depth_carrier": reveal_rule.get("depth_carrier") or depth_carrier,
                "allowed_reveals": reveal_rule.get("allowed_reveals") or [],
                "forbidden_reveals": reveal_rule.get("forbidden_reveals") or [],
                "target_tension": 7 if chapter_num <= 5 else 6,
                "narrative_rhythm": {
                    "chapter_type": chapter_type or "dynamic",
                    "shape_signature": shape.get("shape_signature") or "",
                    "segment_roles": discussion.get("segment_roles") or [scene.get("scene_type") for scene in scene_plan],
                    "reasoning": discussion.get("true_conflict") or summary,
                },
                "opening": {
                    "style": first_segment.get("style_slot") or "cool_narration",
                    "hook": opening_hook,
                    "first_sentence_hint": bridge_contract.get("enforcement_note") or "首段先接住前态，再立当前压力。",
                },
                "shuangdian_nodes": [
                    {
                        "position_hint": "前段",
                        "type": first_segment.get("segment_role") or "hook",
                        "description": first_segment.get("segment_goal") or opening_hook,
                        "intensity": 6,
                    },
                    {
                        "position_hint": "中段",
                        "type": "pressure_turn",
                        "description": "把本章必须知道的机制或关系压力落到现场。",
                        "intensity": 7,
                    },
                    {
                        "position_hint": "结尾",
                        "type": last_segment.get("segment_role") or "ending_hook",
                        "description": last_segment.get("segment_goal") or next_hook,
                        "intensity": 8,
                    },
                ],
                "dopamine_cycle": {
                    "suppress": previous_hook or "先让当前困境压住人物。",
                    "explosion": discussion.get("true_conflict") or summary,
                    "harvest": next_hook,
                },
                "cliffhanger": {
                    "type": "ending_hook",
                    "content": current_outline_hook or last_segment.get("segment_goal") or next_hook,
                    "scene_location": "",
                    "next_chapter_hook": next_hook,
                },
                "scene_plan": scene_plan,
                "stage_contract": stage_contract,
                "information_asymmetry": [
                    {
                        "who_knows": involved_characters[1] if len(involved_characters) > 1 else "系统",
                        "who_doesnt": involved_characters[0] if involved_characters else "主角",
                        "what": reveal_rule.get("forbidden_reveals") or [unsaid_truth],
                        "tension_effect": "信息差通过流程、对白和权限差压出来，不靠旁白解释。",
                    }
                ],
                "sensory_focus": {
                    "primary": "让感知跟着现场承托物走，不要空讲意义。",
                    "secondary": "奇观之后 1-2 段内必须落回动作、物件、制度或风险。",
                    "tactile": "关键认知通过动作中断、视线停顿、权限受阻来体现。",
                },
                "dialogue_tension": {
                    "core_confrontation": discussion.get("true_conflict") or summary,
                    "subtext": unsaid_truth,
                    "bystander_reactions": [],
                },
                "character_notes": self._build_character_notes(
                    chapter_num,
                    involved_characters,
                    context.get("character_states") or {},
                ),
                "foreshadowing": {
                    "plant": [unsaid_truth],
                    "payoff": [],
                },
                "bridge_contract": bridge_contract,
                "reflection_budget": {
                    "max_points": 2 if chapter_num <= 20 else 3,
                    "max_chars_per_point": 90 if chapter_num <= 20 else 120,
                    "must_attach_to_scene": True,
                },
                "cutlist": [
                    "不要把本章写成设定导览。",
                    "不要用长段自我解释补充深意。",
                    "不要把角色对白写成作者讲义。",
                ],
                "scene_question": [str(scene.get("segment_goal") or "") for scene in (shape.get("segment_plan") or []) if scene.get("segment_goal")],
                "scene_block": [str(scene.get("conflict_payload") or "") for scene in (shape.get("segment_plan") or []) if scene.get("conflict_payload")],
                "scene_turn": [str(rule.get("tone_shift") or "") for rule in (shape.get("transition_rules") or []) if rule.get("tone_shift")],
                "scene_aftertaste": [str(last_segment.get("segment_goal") or next_hook)],
                "novel_constraints": novel_constraints,
                "anti_ai_contract": anti_ai_contract,
                "ai_trace_avoidance": [
                    "不要使用“不是……而是……”式修正句。",
                    "不要用破折号后接整段定义解释。",
                    "解释句后面必须跟动作、物件、权限或对话承托。",
                ],
                "style_anchor": style_label,
                "context_control": {
                    "runtime_only": True,
                    "writer_forbidden_sources": ["docs/new_civilization_novel_handoff.md"],
                    "preferred_packet": ["writer_packet"],
                },
                "micro_hooks": [
                    opening_hook,
                    previous_hook or unsaid_truth,
                    next_hook,
                ],
                "mechanics_plan": {
                    "chapter_shape": chapter_type or "dynamic",
                    "segment_count": len(shape.get("segment_plan") or []),
                    "reveal_cap": shape.get("reveal_cap") or 1,
                },
            }
        )
        return brief

    def _refresh_generation_freeze_after_rebuild(
        self,
        rebuilt_chapters: list[int],
    ) -> dict[str, Any]:
        freeze = self._session._load_generation_freeze()
        outline_count = self._get_outline_chapter_count()
        if freeze.get("stale_all_briefs"):
            stale_chapters = set(range(1, outline_count + 1))
        else:
            stale_chapters = {int(item) for item in freeze.get("stale_chapters", [])}
        stale_chapters.difference_update(rebuilt_chapters)
        freeze.update(
            {
                "active": bool(stale_chapters),
                "stale_all_briefs": False,
                "stale_chapters": sorted(stale_chapters),
                "locked_after_outline_discussion": True,
            }
        )
        self._session._save_generation_freeze(freeze)
        return freeze

    async def rebuild_briefs(
        self,
        start_chapter: int,
        end_chapter: int | None = None,
        compile_runtime: bool = True,
    ) -> dict[str, Any]:
        self._ensure_init()
        if end_chapter is None:
            end_chapter = start_chapter
        if end_chapter < start_chapter:
            start_chapter, end_chapter = end_chapter, start_chapter

        rebuilt: list[dict[str, Any]] = []
        for chapter_num in range(start_chapter, end_chapter + 1):
            shape_result = await self.compile_chapter_shape(chapter_num)
            if not shape_result.get("success"):
                return {
                    "success": False,
                    "range": [start_chapter, end_chapter],
                    "error": f"Failed to compile chapter shape for ch_{chapter_num:03d}: {shape_result.get('error') or 'unknown_error'}",
                    "rebuilt": rebuilt,
                }
            brief_payload = self._build_brief_payload(chapter_num)
            brief_path = self.save_brief(chapter_num, brief_payload)
            rebuilt.append(
                {
                    "chapter_number": chapter_num,
                    "brief_path": str(brief_path),
                    "runtime_compiled": False,
                    "runtime_error": "",
                }
            )

        freeze = self._refresh_generation_freeze_after_rebuild([item["chapter_number"] for item in rebuilt])
        if compile_runtime:
            for item in rebuilt:
                runtime_result = await self.compile_runtime_brief(int(item["chapter_number"]))
                item["runtime_compiled"] = bool(runtime_result.get("success"))
                item["runtime_error"] = runtime_result.get("error") or ""
        return {
            "success": True,
            "range": [start_chapter, end_chapter],
            "rebuilt": rebuilt,
            "generation_freeze": freeze,
        }

    def _analyze_recent_openings(self, chapter_num: int) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for i in range(max(1, chapter_num - 3), chapter_num):
            content = self._load_chapter(i)
            if not content:
                continue
            opening_text = content[:300].lower()
            style = "introspection"
            if any(token in opening_text for token in ['"', "“", "”", "：", ":"]):
                style = "dialogue"
            elif any(token in opening_text for token in ["突然", "猛地", "一下", "冲", "跑", "砸"]):
                style = "action"
            elif any(token in opening_text for token in ["想起", "回忆", "那时", "从前"]):
                style = "flashback"
            elif any(token in opening_text for token in ["夜", "晨", "风", "雨", "雪", "雾", "天"]):
                style = "atmosphere"
            elif any(token in opening_text for token in ["为什么", "如何", "难道", "？", "?"]):
                style = "mystery"
            results.append({"chapter": i, "style": style, "first_100_chars": content[:100]})
        return results

    def collect_context(self, chapter_num: int) -> dict[str, Any]:
        """Collect director context for one chapter."""
        self._ensure_init()
        outline = self._get_chapter_outline(chapter_num)

        recent_summaries: list[dict[str, Any]] = []
        for i in range(max(1, chapter_num - 3), chapter_num):
            status = self._load_chapter_status(i) or {}
            summary = self._load_summary(i)
            if summary and str(status.get("status") or "") == "accepted":
                recent_summaries.append(summary)

        previous_ending = ""
        if chapter_num > 1:
            prev_status = self._load_chapter_status(chapter_num - 1) or {}
            prev_content = self._load_chapter(chapter_num - 1)
            if prev_content and str(prev_status.get("status") or "") == "accepted":
                previous_ending = prev_content[-500:]

        character_states: dict[str, Any] = {}
        involved = (outline or {}).get("involved_characters", []) if outline else []
        if self._characters and isinstance(involved, list):
            for char_name in involved:
                char_data = self._characters.get("characters", {}).get(char_name, {})
                character_states[char_name] = {
                    "current_status": char_data.get("current_status", {}),
                    "voice": char_data.get("voice", {}),
                    "goals": char_data.get("goals", []),
                }

        world_setting_brief = ""
        if self._world_setting:
            world_setting_brief = json.dumps(
                {
                    "era": self._world_setting.get("era", ""),
                    "timeline": self._world_setting.get("timeline", [])[:5],
                    "factions": self._world_setting.get("factions", [])[:5],
                },
                ensure_ascii=False,
                indent=2,
            )

        previous_summary = recent_summaries[-1] if recent_summaries else None
        previous_brief = self._load_brief(chapter_num - 1) if chapter_num > 1 else None
        bridge_contract = self._build_bridge_contract(
            chapter_num=chapter_num,
            outline=outline,
            previous_ending=previous_ending,
            previous_summary=previous_summary,
            previous_brief=previous_brief,
        )
        stage_contract = self._get_stage_contract(chapter_num)

        return {
            "chapter_number": chapter_num,
            "outline": outline,
            "recent_summaries": recent_summaries,
            "previous_ending": previous_ending,
            "previous_brief_hook": bridge_contract.get("previous_hook", ""),
            "bridge_contract": bridge_contract,
            "stage_contract": stage_contract,
            "character_states": character_states,
            "world_setting_brief": world_setting_brief,
            "recent_openings": self._analyze_recent_openings(chapter_num),
            "genre_config": self._load_json("novel_genre_config.json"),
        }

    async def get_director_report(self) -> DirectorReport:
        self._ensure_init()
        return await self._generate_director_report()

    async def write_with_brief(self, chapter_num: int, scene_mode: bool = True) -> dict[str, Any]:
        self._ensure_init()
        brief_path = self._novel_dir / "briefs" / f"ch_{chapter_num:03d}.brief.json"
        if not brief_path.exists():
            return {"success": False, "error": f"WritingBrief not found: {brief_path}"}
        if scene_mode:
            result = await self._session.write_chapter_scene_mode(chapter_num)
        else:
            result = await self._session.write_chapter(chapter_num)
        if not result.success:
            return {"success": False, "error": result.error}
        return {
            "success": True,
            "chapter": chapter_num,
            "word_count": len(result.content),
            "brief_path": str(brief_path),
            "scene_mode": scene_mode,
            "data": result.data,
        }

    async def revise_with_feedback(self, chapter_num: int, feedback: str) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.revise_chapter(chapter_num, feedback)
        return {
            "success": result.success,
            "chapter": chapter_num,
            "word_count": len(result.content) if result.content else 0,
            "error": result.error,
        }

    async def lint_ai_traces(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.lint_ai_traces(chapter_num)
        return {
            "success": result.success,
            "chapter": chapter_num,
            "content": result.content,
            "data": result.data,
            "error": result.error,
        }

    async def lint_density(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.audit_density(chapter_num)
        return {
            "success": result.success,
            "chapter": chapter_num,
            "content": result.content,
            "data": result.data,
            "error": result.error,
        }

    async def plan_reveal_ladder(self, start_chapter: int = 1, end_chapter: int = 20) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.plan_reveal_ladder(start_chapter, end_chapter)
        return {"success": result.success, "content": result.content, "data": result.data, "error": result.error}

    async def compile_runtime_brief(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.compile_runtime_brief(chapter_num)
        return {"success": result.success, "chapter": chapter_num, "content": result.content, "data": result.data, "error": result.error}

    async def activate_restart_freeze(self, reason: str = "director_4_restart") -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.activate_restart_freeze(reason)
        return {"success": result.success, "content": result.content, "data": result.data, "error": result.error}

    async def compile_chapter_shape(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.compile_chapter_shape(chapter_num)
        return {"success": result.success, "chapter": chapter_num, "content": result.content, "data": result.data, "error": result.error}

    async def build_outline_discussion_packet(
        self,
        start_chapter: int = 1,
        end_chapter: int = 20,
    ) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.build_outline_discussion_packet(start_chapter, end_chapter)
        return {
            "success": result.success,
            "range": [start_chapter, end_chapter],
            "content": result.content,
            "data": result.data,
            "error": result.error,
        }

    async def get_generation_readiness(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.get_generation_readiness(chapter_num)
        return {"success": result.success, "chapter": chapter_num, "content": result.content, "data": result.data, "error": result.error}

    async def preview_restart_cleanup(self) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.preview_restart_cleanup()
        return {"success": result.success, "content": result.content, "data": result.data, "error": result.error}

    async def lint_reveal(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.lint_reveal(chapter_num)
        return {"success": result.success, "chapter": chapter_num, "content": result.content, "data": result.data, "error": result.error}

    async def lint_economy(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.lint_economy(chapter_num)
        return {"success": result.success, "chapter": chapter_num, "content": result.content, "data": result.data, "error": result.error}

    async def lint_depth(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.lint_depth(chapter_num)
        return {"success": result.success, "chapter": chapter_num, "content": result.content, "data": result.data, "error": result.error}

    async def lint_voice(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.lint_voice(chapter_num)
        return {"success": result.success, "chapter": chapter_num, "content": result.content, "data": result.data, "error": result.error}

    async def lint_humanness(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.lint_humanness(chapter_num)
        return {"success": result.success, "chapter": chapter_num, "content": result.content, "data": result.data, "error": result.error}

    async def lint_style_canon(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.lint_style_canon(chapter_num)
        return {"success": result.success, "chapter": chapter_num, "content": result.content, "data": result.data, "error": result.error}

    async def update_memory(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.update_memory(chapter_num)
        return {"success": result.success, "chapter": chapter_num, "error": result.error}

    async def rebuild_continuity_ledger(self) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.rebuild_continuity_ledger()
        return {"success": result.success, "content": result.content, "data": result.data, "error": result.error}

    async def get_fact_lock(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        result = await self._session.get_continuity_ledger(chapter_num)
        return {
            "success": result.success,
            "chapter": chapter_num,
            "fact_lock": result.content,
            "data": result.data,
            "error": result.error,
        }

    async def get_chapter_status(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        content = self._load_chapter(chapter_num)
        if not content:
            return {"exists": False, "error": "chapter_not_found"}
        summary = self._load_summary(chapter_num)
        word_count = len(re.sub(r"\s+", "", content))
        return {
            "exists": True,
            "word_count": word_count,
            "content_preview": content[:500],
            "content_ending": content[-300:],
            "summary": summary,
        }

    def audit_brief(self, chapter_num: int) -> dict[str, Any]:
        self._ensure_init()
        brief = self._load_brief(chapter_num)
        outline = self._get_chapter_outline(chapter_num)
        issues: list[dict[str, str]] = []
        recommendations: list[str] = []

        if brief is None:
            return {
                "chapter_number": chapter_num,
                "status": "missing",
                "issues": [{"code": "missing_brief", "message": "Brief is missing."}],
                "recommendations": ["Regenerate brief from current outline and recent chapter chain."],
            }

        brief_title = str(brief.get("chapter_title") or brief.get("title") or "").strip()
        outline_title = str((outline or {}).get("title") or "").strip()
        if outline_title and brief_title and outline_title != brief_title:
            issues.append({"code": "outline_title_mismatch", "message": f"Brief title '{brief_title}' != outline title '{outline_title}'."})
            recommendations.append("Rebuild brief title/summary from segmented outline source.")
        if brief.get("chapter_number") != chapter_num:
            issues.append({"code": "chapter_number_mismatch", "message": "chapter_number does not match file index."})
            recommendations.append("Fix chapter_number to avoid loading wrong brief.")
        if chapter_num > 1 and not (brief.get("bridge_contract") or brief.get("opening_bridge")):
            issues.append({"code": "missing_bridge_contract", "message": "Missing opening bridge contract."})
            recommendations.append("Add bridge_contract and enforce opening handoff.")
        opening = brief.get("opening") or {}
        if not opening.get("hook"):
            issues.append({"code": "missing_opening_hook", "message": "opening.hook is missing."})
            recommendations.append("Add opening.hook and first sentence handoff.")
        scene_plan = brief.get("scene_plan")
        if not isinstance(scene_plan, list) or not scene_plan:
            issues.append({"code": "missing_scene_plan", "message": "scene_plan is missing."})
            recommendations.append("Provide at least 3 scenes with clear turns.")
        for field_name in ["target_word_count", "min_word_count", "max_word_count"]:
            if not brief.get(field_name):
                issues.append({"code": f"missing_{field_name}", "message": f"{field_name} is missing."})
        if not brief.get("density_requirements"):
            issues.append({"code": "missing_density_requirements", "message": "density_requirements is missing."})
        for field_name in ["chapter_mission", "surface_conflict", "deep_contradiction", "unsaid_truth", "allowed_reveals", "forbidden_reveals"]:
            if field_name not in brief:
                issues.append({"code": f"missing_{field_name}", "message": f"{field_name} is missing."})
        if not brief.get("cliffhanger"):
            issues.append({"code": "missing_cliffhanger", "message": "cliffhanger is missing."})

        status = "ok"
        blocking_codes = {"missing_brief", "outline_title_mismatch", "chapter_number_mismatch", "missing_bridge_contract", "missing_scene_plan"}
        if any(issue["code"] in blocking_codes for issue in issues):
            status = "rewrite_recommended"
        elif issues:
            status = "fix_recommended"
        if issues and not recommendations:
            recommendations.append("Patch brief against current outline + continuity chain.")
        return {
            "chapter_number": chapter_num,
            "title": brief_title or outline_title,
            "status": status,
            "issues": issues,
            "recommendations": recommendations,
        }

    def audit_briefs(self, start_chapter: int = 1, end_chapter: int | None = None) -> list[dict[str, Any]]:
        self._ensure_init()
        if end_chapter is None:
            end_chapter = self._get_outline_chapter_count()
        if end_chapter < start_chapter:
            start_chapter, end_chapter = end_chapter, start_chapter
        return [self.audit_brief(ch) for ch in range(start_chapter, end_chapter + 1)]

    def save_brief(self, chapter_num: int, brief: dict[str, Any]) -> Path:
        self._ensure_init()
        briefs_dir = self._novel_dir / "briefs"
        briefs_dir.mkdir(exist_ok=True)
        brief_path = briefs_dir / f"ch_{chapter_num:03d}.brief.json"
        normalized = self._normalize_brief(chapter_num, brief)
        brief_path.write_text(json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8")
        return brief_path


director_mode = DirectorMode()


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _parse_feedback(argv: list[str]) -> str:
    if "--feedback" not in argv:
        return ""
    idx = argv.index("--feedback")
    if idx + 1 >= len(argv):
        return ""
    return argv[idx + 1]


def _print_help() -> None:
    print("Usage: python -m src.skills.director_mode <novel_id> <command> [args]")
    print("Commands:")
    print("  status")
    print("  report")
    print("  collect-context <ch>")
    print("  write-with-brief <ch>")
    print("  revise <ch> --feedback \"...\"")
    print("  update-memory <ch>")
    print("  rebuild-ledger")
    print("  fact-lock <ch>")
    print("  compile-runtime-brief <ch>")
    print("  activate-restart-freeze [reason]")
    print("  compile-chapter-shape <ch>")
    print("  build-outline-discussion [start] [end]")
    print("  rebuild-brief <ch>")
    print("  rebuild-briefs [start] [end]")
    print("  generation-readiness <ch>")
    print("  cleanup-dry-run")
    print("  plan-reveal-ladder [start] [end]")
    print("  lint-ai <ch>")
    print("  lint-density <ch>")
    print("  lint-reveal <ch>")
    print("  lint-economy <ch>")
    print("  lint-depth <ch>")
    print("  lint-voice <ch>")
    print("  lint-humanness <ch>")
    print("  lint-style-canon <ch>")
    print("  audit-briefs [start] [end]")
    print("  chapter-status <ch>")


async def _run_cli(argv: list[str]) -> int:
    if len(argv) < 3:
        _print_help()
        return 1

    novel_id = argv[1]
    command = argv[2]

    report = await director_mode.activate(novel_id)
    print(f"Director mode activated: {novel_id}")
    print(f"Written chapters: {report.written_chapters}")
    print(f"Next chapter: {report.current_chapter}")

    if command == "status":
        print(f"Outline chapters: {report.outline_chapters}")
        print(f"Rhythm: {report.rhythm_analysis}")
        return 0
    if command == "report":
        full_report = await director_mode.get_director_report()
        _print_json({
            "novel_id": full_report.novel_id,
            "current_chapter": full_report.current_chapter,
            "written_chapters": full_report.written_chapters,
            "outline_chapters": full_report.outline_chapters,
            "rhythm_analysis": full_report.rhythm_analysis,
            "foreshadowing_status": full_report.foreshadowing_status,
            "character_arcs": full_report.character_arcs,
        })
        return 0
    if command == "collect-context" and len(argv) > 3:
        _print_json(director_mode.collect_context(int(argv[3])))
        return 0
    if command == "write-with-brief" and len(argv) > 3:
        result = await director_mode.write_with_brief(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "revise" and len(argv) > 4:
        feedback = _parse_feedback(argv)
        if not feedback:
            print("Missing --feedback argument")
            return 2
        result = await director_mode.revise_with_feedback(int(argv[3]), feedback)
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "update-memory" and len(argv) > 3:
        result = await director_mode.update_memory(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "rebuild-ledger":
        result = await director_mode.rebuild_continuity_ledger()
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "fact-lock" and len(argv) > 3:
        result = await director_mode.get_fact_lock(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "compile-runtime-brief" and len(argv) > 3:
        result = await director_mode.compile_runtime_brief(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "activate-restart-freeze":
        reason = argv[3] if len(argv) > 3 else "director_4_restart"
        result = await director_mode.activate_restart_freeze(reason)
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "compile-chapter-shape" and len(argv) > 3:
        result = await director_mode.compile_chapter_shape(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "build-outline-discussion":
        start_ch = int(argv[3]) if len(argv) > 3 else 1
        end_ch = int(argv[4]) if len(argv) > 4 else 20
        result = await director_mode.build_outline_discussion_packet(start_ch, end_ch)
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "rebuild-brief" and len(argv) > 3:
        chapter_num = int(argv[3])
        result = await director_mode.rebuild_briefs(chapter_num, chapter_num)
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "rebuild-briefs":
        start_ch = int(argv[3]) if len(argv) > 3 else 1
        end_ch = int(argv[4]) if len(argv) > 4 else start_ch
        result = await director_mode.rebuild_briefs(start_ch, end_ch)
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "generation-readiness" and len(argv) > 3:
        result = await director_mode.get_generation_readiness(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "cleanup-dry-run":
        result = await director_mode.preview_restart_cleanup()
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "lint-ai" and len(argv) > 3:
        result = await director_mode.lint_ai_traces(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "lint-density" and len(argv) > 3:
        result = await director_mode.lint_density(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "plan-reveal-ladder":
        start_ch = int(argv[3]) if len(argv) > 3 else 1
        end_ch = int(argv[4]) if len(argv) > 4 else 20
        result = await director_mode.plan_reveal_ladder(start_ch, end_ch)
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "lint-reveal" and len(argv) > 3:
        result = await director_mode.lint_reveal(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "lint-economy" and len(argv) > 3:
        result = await director_mode.lint_economy(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "lint-depth" and len(argv) > 3:
        result = await director_mode.lint_depth(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "lint-voice" and len(argv) > 3:
        result = await director_mode.lint_voice(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "lint-humanness" and len(argv) > 3:
        result = await director_mode.lint_humanness(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "lint-style-canon" and len(argv) > 3:
        result = await director_mode.lint_style_canon(int(argv[3]))
        _print_json(result)
        return 0 if result.get("success") else 2
    if command == "audit-briefs":
        start_ch = int(argv[3]) if len(argv) > 3 else 1
        end_ch = int(argv[4]) if len(argv) > 4 else None
        _print_json(director_mode.audit_briefs(start_ch, end_ch))
        return 0
    if command == "chapter-status" and len(argv) > 3:
        _print_json(await director_mode.get_chapter_status(int(argv[3])))
        return 0

    print(f"Unknown command: {command}")
    _print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_run_cli(sys.argv)))
