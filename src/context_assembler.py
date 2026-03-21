from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from src.models.data_models import ChapterOutline, WorldSetting
from src.utils.continuity_ledger import ContinuityLedger
from src.utils.logger import get_logger
from src.utils.persistence import NovelStorage


class ContextAssembler:
    def __init__(self, storage: NovelStorage, rag_retriever: Any | None = None) -> None:
        self.storage = storage
        self.rag_retriever = rag_retriever
        self.ledger = ContinuityLedger(storage)
        self.logger = get_logger("context_assembler")
        self._prompts_dir = Path(__file__).resolve().parents[1] / "config" / "prompts"

    async def assemble_world_builder(
        self, novel_id: str, user_input: str
    ) -> list[dict]:
        system_prompt = await self._load_prompt("world_builder.txt")
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ]

    async def assemble_plot_designer(
        self, novel_id: str, world_setting: WorldSetting
    ) -> list[dict]:
        system_prompt = await self._load_prompt("plot_designer.txt")
        world_json = world_setting.model_dump_json()
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"世界观设定:\n{world_json}"},
        ]

    async def assemble_writer(
        self,
        novel_id: str,
        chapter_outline: ChapterOutline,
        focused: bool = False,
        **kwargs: Any,
    ) -> list[dict]:
        system_prompt = await self._load_prompt("writer.txt")
        runtime_packet = kwargs.get("runtime_packet") or {}

        if focused:
            minimal_packet = runtime_packet or {
                "chapter_number": chapter_outline.chapter_number,
                "chapter_title": chapter_outline.title,
                "chapter_mission": chapter_outline.summary or "",
                "segment_plan": [],
            }
            packet_json = json.dumps(minimal_packet, ensure_ascii=False, indent=2)
            return [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"WriterPacket:\n{packet_json}"},
            ]

        world_brief = await asyncio.to_thread(self._summarize_world, novel_id)
        character_statuses = await asyncio.to_thread(
            self._get_character_statuses, novel_id, chapter_outline.involved_characters
        )
        fact_lock = await self.build_fact_lock(
            novel_id,
            chapter_outline,
            5 if focused else 4,
        )
        recent_summaries = await asyncio.to_thread(
            self._get_recent_summaries,
            novel_id,
            chapter_outline.chapter_number,
            2 if focused else 3,
            focused,
        )
        previous_ending = await asyncio.to_thread(
            self._get_chapter_ending,
            novel_id,
            chapter_outline.chapter_number,
            320 if focused else 500,
        )
        opening_bridge = await asyncio.to_thread(
            self._build_opening_bridge,
            novel_id,
            chapter_outline.chapter_number,
        )
        rag_references = await self._build_rag_references(chapter_outline)
        debate_results = self._build_debate_placeholder(chapter_outline)

        outline_json = chapter_outline.model_dump_json()
        key_scenes = self._format_key_scenes(chapter_outline)

        if focused:
            if runtime_packet:
                packet_json = json.dumps(runtime_packet, ensure_ascii=False, indent=2)
                compact_sections = [
                    ("运行时导演包（优先级最高）", packet_json),
                    ("角色状态", character_statuses),
                    ("开场桥接合同（先承接，再起势）", opening_bridge),
                    ("上一章结尾（必须承接）", previous_ending),
                    ("最近章节摘要（只保留连续性关键信息）", recent_summaries),
                    ("相关史料", rag_references),
                ]
            else:
                compact_sections = [
                    ("世界观摘要", world_brief),
                    ("本章摘要", chapter_outline.summary or "详见导演简报。"),
                    ("关键场景", key_scenes),
                    ("硬事实锁（回顾旧事不得改写）", fact_lock),
                    ("角色状态", character_statuses),
                    ("开场桥接合同（先承接，再起势）", opening_bridge),
                    ("上一章结尾（必须承接）", previous_ending),
                    ("最近章节摘要（只保留连续性关键信息）", recent_summaries),
                    ("相关史料", rag_references),
                    ("辩论结果", debate_results),
                ]
            compact_context = "\n\n".join(
                f"{title}:\n{content}"
                for title, content in compact_sections
                if content
                and not str(content).startswith("暂无")
                and str(content) != "无辩论需求。"
            )
            return [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": compact_context},
            ]

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"世界观摘要:\n{world_brief}"},
            {"role": "user", "content": f"章节大纲:\n{outline_json}"},
            {"role": "user", "content": f"关键场景:\n{key_scenes}"},
            {"role": "user", "content": f"硬事实锁:\n{fact_lock}"},
            {"role": "user", "content": f"角色状态:\n{character_statuses}"},
            {"role": "user", "content": f"最近摘要:\n{recent_summaries}"},
            {"role": "user", "content": f"开场桥接合同:\n{opening_bridge}"},
            {"role": "user", "content": f"上一章结尾:\n{previous_ending}"},
            {"role": "user", "content": f"相关史料:\n{rag_references}"},
            {"role": "user", "content": f"辩论结果:\n{debate_results}"},
            {"role": "user", "content": "请根据以上信息创作本章正文。"},
        ]

    async def build_fact_lock(
        self,
        novel_id: str,
        chapter_outline: ChapterOutline,
        lookback: int = 5,
    ) -> str:
        return await asyncio.to_thread(
            self._build_fact_lock_sync,
            novel_id,
            chapter_outline,
            lookback,
        )

    async def _load_prompt(self, filename: str) -> str:
        path = self._prompts_dir / filename
        return await asyncio.to_thread(path.read_text, "utf-8")

    async def _build_rag_references(self, chapter_outline: ChapterOutline) -> str:
        if not self.rag_retriever or not chapter_outline.historical_events:
            return "暂无检索结果。"

        entries: list[str] = []
        for event in chapter_outline.historical_events:
            result = await self._rag_search(event)
            entries.append(f"{event}: {result}")
        return "\n".join(entries) if entries else "暂无检索结果。"

    async def _rag_search(self, query: str) -> str:
        search_fn = getattr(self.rag_retriever, "search", None)
        if search_fn is None:
            search_fn = getattr(self.rag_retriever, "query", None)
        if search_fn is None:
            return "(RAG接口未实现)"

        try:
            results = await asyncio.to_thread(search_fn, query)
        except Exception as exc:  # pragma: no cover - defensive
            self.logger.warning("RAG search failed: %s", exc)
            return "(RAG检索失败)"

        if results is None:
            return "(无结果)"
        if isinstance(results, str):
            return results
        try:
            return json.dumps(results, ensure_ascii=False)
        except TypeError:
            return str(results)

    def _build_debate_placeholder(self, chapter_outline: ChapterOutline) -> str:
        if chapter_outline.requires_debate:
            return "(待接入辩论结果)"
        return "无辩论需求。"

    def _summarize_world(self, novel_id: str) -> str:
        world_setting = self.storage.load_world_setting(novel_id) or {}
        era = world_setting.get("era", "")
        political_system = world_setting.get("political_system", "")
        summary_parts = [part for part in [era, political_system] if part]
        return " / ".join(summary_parts) if summary_parts else "暂无世界观摘要。"

    def _get_character_statuses(self, novel_id: str, character_ids: list[str]) -> str:
        if not character_ids:
            return "暂无角色状态。"

        novel_dir = self.storage._novel_dir(novel_id)
        root_characters = self.storage._load_json(novel_dir / "characters.json") or {}
        root_character_pool: list[dict] = []
        for entry in (root_characters.get("characters") or {}).values():
            if isinstance(entry, dict):
                root_character_pool.append(entry)
        for entry in root_characters.get("supporting_characters") or []:
            if isinstance(entry, dict):
                root_character_pool.append(entry)
        for entry in root_characters.get("antagonists") or []:
            if isinstance(entry, dict):
                root_character_pool.append(entry)

        lines: list[str] = []
        for character_id in character_ids:
            data = self.storage.load_character(novel_id, character_id) or {}
            if not data:
                for candidate in root_character_pool:
                    candidate_name = str(candidate.get("name", ""))
                    if candidate_name and (
                        character_id in candidate_name or candidate_name in character_id
                    ):
                        data = candidate
                        break
            name = data.get("name", character_id)
            status = data.get("current_status", {})
            location = status.get("location", "")
            position = status.get("position", "")
            health = status.get("health", "")
            mood = status.get("mood", "")
            key_info = status.get("key_info", []) or []
            if not key_info:
                traits = data.get("personality", []) or data.get("core_traits", [])
                if isinstance(traits, list) and traits:
                    key_info = [str(item) for item in traits[:3]]
            info_str = "、".join(key_info) if key_info else "无"
            parts = [part for part in [location, position, health, mood] if part]
            if not parts:
                identity = data.get("identity") or data.get("title") or data.get("role") or ""
                if identity:
                    parts.append(str(identity))
            detail = " | ".join(parts) if parts else "无"
            lines.append(f"{name}({character_id}): {detail}; 关键信息: {info_str}")
        return "\n".join(lines) if lines else "暂无角色状态。"

    def _get_recent_summaries(
        self,
        novel_id: str,
        before_chapter_number: int,
        n: int = 3,
        compact: bool = False,
    ) -> str:
        summaries_dir = self.storage._novel_dir(novel_id) / "summaries"
        if not summaries_dir.exists():
            return "暂无最近摘要。"

        summary_files = sorted(summaries_dir.glob("*.json"), key=lambda p: p.stem)
        if not summary_files:
            return "暂无最近摘要。"

        eligible = []
        for path in summary_files:
            try:
                chapter_num = int(path.stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            chapter_id = f"ch_{chapter_num:03d}"
            status = self.storage.load_chapter_status(novel_id, chapter_id) or {}
            if (
                chapter_num < before_chapter_number
                and str(status.get("status") or "") == "accepted"
            ):
                eligible.append((chapter_num, path))

        selected = [path for _, path in eligible[-n:]]
        lines: list[str] = []
        for path in selected:
            chapter_id = path.stem
            summary = self.storage.load_summary(novel_id, chapter_id) or {}
            if compact and summary:
                core_events = "；".join((summary.get("core_events") or [])[:3]) or "无"
                cliffhanger = ((summary.get("cliffhangers") or ["无"])[0]) or "无"
                content = f"核心事件: {core_events}\n章节钩子: {cliffhanger}"
            else:
                content = json.dumps(summary, ensure_ascii=False) if summary else "(空)"
            lines.append(f"{chapter_id}: {content}")
        return "\n".join(lines) if lines else "暂无最近摘要。"

    def _load_brief_json(self, novel_id: str, chapter_number: int) -> dict[str, Any]:
        if chapter_number <= 0:
            return {}

        path = self.storage._novel_dir(novel_id) / "briefs" / f"ch_{chapter_number:03d}.brief.json"
        if not path.exists():
            return {}

        try:
            return json.loads(path.read_text("utf-8-sig"))
        except Exception:
            return {}

    def _build_opening_bridge(self, novel_id: str, current_chapter_number: int) -> str:
        """Create a writer-facing opening handoff contract from prior chapter state."""
        if current_chapter_number <= 1:
            return "首章无需承接上章，但前300字内仍要建立场景、人物和当前冲突。"

        current_brief = self._load_brief_json(novel_id, current_chapter_number)
        current_contract = (current_brief or {}).get("bridge_contract") or {}
        authoritative_hook = str(current_contract.get("authoritative_previous_hook") or current_contract.get("previous_hook") or "").strip()
        summary_hook = str(current_contract.get("summary_hook") or "").strip()
        previous_ending_excerpt = str(current_contract.get("previous_end_excerpt") or "").strip()

        if current_contract:
            lines = [
                "开头优先级：承接 > 起势。",
                "前120-180字必须先回答：上一章最后一个状态，怎么变成了本章第一场？",
                "如果发生了时间/地点切换，必须写出桥接动作、加载点、带路人或明确时间差。",
                "不要为了漂亮开头，直接跳成另一个场而不交代过桥。",
            ]
            if authoritative_hook:
                lines.append(f"上章明确留下的权威接口：{authoritative_hook}")
            if summary_hook and summary_hook != authoritative_hook:
                lines.append(f"读者当前挂着的问题：{summary_hook}")
            if previous_ending_excerpt:
                lines.append(f"上章结尾原文摘录：{self._compact_fact(previous_ending_excerpt, 110)}")
            return "\n".join(lines)

        previous_ending = self._get_chapter_ending(novel_id, current_chapter_number, limit=220)
        previous_summary = self.storage.load_summary(
            novel_id,
            f"ch_{current_chapter_number - 1:03d}",
        ) or {}
        previous_brief = self._load_brief_json(novel_id, current_chapter_number - 1)

        hook = ""
        cliffhanger = previous_brief.get("cliffhanger") or {}
        if isinstance(cliffhanger, dict):
            hook = str(cliffhanger.get("next_chapter_hook") or cliffhanger.get("content") or "").strip()
        elif cliffhanger:
            hook = str(cliffhanger).strip()

        summary_hook = ""
        cliffhangers = previous_summary.get("cliffhangers") or []
        if cliffhangers:
            summary_hook = str(cliffhangers[0]).strip()

        lines = [
            "开头优先级：承接 > 起势。",
            "前120-180字必须先回答：上一章最后一个状态，怎么变成了本章第一场？",
            "如果发生了时间/地点切换，必须写出桥接动作、加载点、带路人或明确时间差。",
            "不要为了漂亮开头，直接跳成另一个场而不交代过桥。",
        ]
        if hook:
            lines.append(f"上章明确留下的下章接口：{hook}")
        if summary_hook:
            lines.append(f"读者当前挂着的问题：{summary_hook}")
        if previous_ending:
            lines.append(f"上章结尾原文摘录：{self._compact_fact(previous_ending, 110)}")
        return "\n".join(lines)

    def _build_fact_lock_sync(
        self,
        novel_id: str,
        chapter_outline: ChapterOutline,
        lookback: int = 5,
    ) -> str:
        lines = ["以下事实只用于连续性：回顾旧事时不得改写地点、阵营、结果、伤亡对象。"]

        recent_records = self.ledger.get_recent_records(
            novel_id,
            chapter_outline.chapter_number,
            limit=lookback,
        )
        if not recent_records:
            summaries_dir = self.storage._novel_dir(novel_id) / "summaries"
            if not summaries_dir.exists():
                return "暂无硬事实锁。"

            summary_files = sorted(summaries_dir.glob("*.json"), key=lambda p: p.stem)
            fallback_records: list[dict[str, Any]] = []
            for path in summary_files:
                try:
                    chapter_num = int(path.stem.split("_")[1])
                except (IndexError, ValueError):
                    continue
                if chapter_num >= chapter_outline.chapter_number:
                    continue
                summary = self.storage.load_summary(novel_id, path.stem) or {}
                facts: list[str] = []
                for event in (summary.get("core_events") or [])[:2]:
                    facts.append(self._compact_fact(str(event)))
                for point in (summary.get("turning_points") or [])[:1]:
                    facts.append("转折:" + self._compact_fact(str(point), 52))
                timeline_events = summary.get("timeline_events") or []
                if timeline_events:
                    event = str(timeline_events[-1].get("event", "")).strip()
                    if event:
                        facts.append("时序:" + self._compact_fact(event, 52))
                if facts:
                    fallback_records.append(
                        {
                            "chapter_number": chapter_num,
                            "hard_facts": facts,
                        }
                    )
            recent_records = fallback_records[-lookback:]

        recent_numbers: set[int] = set()
        for record in recent_records:
            chapter_num = int(record.get("chapter_number", 0))
            facts = record.get("hard_facts") or []
            if not chapter_num or not facts:
                continue
            recent_numbers.add(chapter_num)
            lines.append(f"ch_{chapter_num:03d}: " + "；".join(facts[:3]))

        related_records = self.ledger.find_related_records(
            novel_id,
            chapter_outline,
            exclude_chapters=recent_numbers,
            limit=5,
        )
        if related_records:
            selected_related: list[dict[str, Any]] = [related_records[0]]
            remaining = related_records[1:]
            if remaining:
                high_impact = max(
                    remaining,
                    key=lambda item: (
                        int(item.get("military_weight", 0)),
                        int(item.get("event_weight", 0)),
                        int(item.get("chapter_number", 0)),
                    ),
                )
                if high_impact not in selected_related:
                    selected_related.append(high_impact)
            related_records = selected_related[:2]
            lines.append("角色关联旧事实:")
            for record in related_records:
                chapter_num = int(record.get("chapter_number", 0))
                facts = record.get("hard_facts") or []
                if chapter_num and facts:
                    lines.append(f"ch_{chapter_num:03d}: " + "；".join(facts[:2]))

        outline_facts: list[str] = []
        if chapter_outline.summary:
            outline_facts.append(self._compact_fact(chapter_outline.summary, 70))
        if chapter_outline.key_scenes:
            for scene in chapter_outline.key_scenes[:2]:
                outline_facts.append(self._compact_fact(scene.description, 48))
        if outline_facts:
            lines.append("本章大纲锁: " + "；".join(outline_facts[:3]))

        return "\n".join(lines) if len(lines) > 1 else "暂无硬事实锁。"

    def _compact_fact(self, text: str, limit: int = 56) -> str:
        normalized = " ".join(text.split())
        if len(normalized) <= limit:
            return normalized
        return normalized[: limit - 1].rstrip() + "…"

    def _get_chapter_ending(
        self, novel_id: str, current_chapter_number: int, limit: int = 500
    ) -> str:
        chapters_dir = self.storage._novel_dir(novel_id) / "chapters"
        if not chapters_dir.exists():
            return "暂无上一章结尾。"

        previous_path = chapters_dir / f"ch_{current_chapter_number - 1:03d}.md"
        previous_chapter_id = f"ch_{current_chapter_number - 1:03d}"
        status = self.storage.load_chapter_status(novel_id, previous_chapter_id) or {}
        if current_chapter_number <= 1 or not previous_path.exists():
            return "暂无上一章结尾。"
        if str(status.get("status") or "") != "accepted":
            return "暂无上一章结尾。"

        content = previous_path.read_text("utf-8")
        return content[-limit:] if content else "暂无上一章结尾。"

    def _format_key_scenes(self, chapter_outline: ChapterOutline) -> str:
        if not chapter_outline.key_scenes:
            return "暂无关键场景。"

        lines: list[str] = []
        for scene in chapter_outline.key_scenes:
            scene_line = scene.description
            if scene.location:
                scene_line += f" | 地点: {scene.location}"
            if scene.characters:
                scene_line += f" | 角色: {', '.join(scene.characters)}"
            lines.append(scene_line)
        return "\n".join(lines)
