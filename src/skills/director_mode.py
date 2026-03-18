"""
Director Mode - 导演模式超级 Skill

这是 Director（总控规划官）的核心接口。Claude 作为 Director，
通过自身推理进行战前分析，生成 WritingBrief JSON，指挥 Pipeline 执行写作。

核心架构：
- Claude = 导演大脑（分析决策、生成 Brief、语义审查）
- Python = 执行手脚（数据读取、Brief 注入、Pipeline 调用）

用法：
    from src.skills import director_mode

    # 启动 Director 模式
    await director_mode.activate("qiewei_v2")

    # 收集上下文（给 Claude 做分析）
    ctx = director_mode.collect_context(32)

    # 使用已生成的 Brief 执行写作
    result = await director_mode.write_with_brief(32)

    # 带反馈重写
    result = await director_mode.revise_with_feedback(32, "爽点力度不足...")
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from src.utils.outline_loader import load_outline_payload_for_novel


@dataclass
class DirectorReport:
    """导演报告 - 全局状态快照"""
    novel_id: str
    current_chapter: int
    written_chapters: list[int]
    outline_chapters: int
    rhythm_analysis: str = ""
    foreshadowing_status: list[dict] = field(default_factory=list)
    character_arcs: list[dict] = field(default_factory=list)


class DirectorMode:
    """
    Director 模式 - 总控规划官（瘦身版）

    职责：
    1. 数据读取工具 - 为 Claude 提供分析所需的上下文
    2. Brief 注入 - 将 Claude 生成的 WritingBrief 注入到 Writer Pipeline
    3. Pipeline 调用 - 执行写作、重写、记忆更新
    """

    def __init__(self):
        self._novel_id: str = ""
        self._novel_dir: Path | None = None
        self._outline: dict | None = None
        self._world_setting: dict | None = None
        self._characters: dict | None = None
        self._session: Any = None  # Lazy load
        self._initialized: bool = False
        self._written_chapters: list[int] = []

    async def activate(self, novel_id: str) -> DirectorReport:
        """
        激活 Director 模式

        初始化项目，加载数据，返回全局状态报告
        """
        self._novel_id = novel_id
        self._novel_dir = Path(f"data/novels/{novel_id}")

        # 加载项目数据 - 优先读取 chapters_1_40_outline.json（如果存在），否则 1-20，最后 outline.json
        self._outline = load_outline_payload_for_novel(self._novel_dir)
        self._world_setting = self._load_json("world_setting.json")
        self._characters = self._load_json("characters.json")

        # 初始化 session
        from src.config import load_config
        load_config("config/settings.yaml")

        # 导入 session
        from src.skills_core import session as main_session
        await main_session.init(novel_id)
        self._session = main_session

        # 统计已写章节
        self._written_chapters = self._get_written_chapters()

        self._initialized = True

        # 生成导演报告
        return await self._generate_director_report()

    def _ensure_init(self) -> None:
        if not self._initialized:
            raise RuntimeError("请先调用 await director_mode.activate(novel_id)")

    def _load_json(self, filename: str) -> dict | None:
        path = self._novel_dir / filename if self._novel_dir else Path(filename)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8-sig"))
        return None

    def _load_chapter(self, chapter_num: int) -> str | None:
        path = self._novel_dir / "chapters" / f"ch_{chapter_num:03d}.md"
        if path.exists():
            return path.read_text(encoding="utf-8")
        return None

    def _load_summary(self, chapter_num: int) -> dict | None:
        path = self._novel_dir / "summaries" / f"ch_{chapter_num:03d}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8-sig"))
        return None

    def _load_brief(self, chapter_num: int) -> dict | None:
        path = self._novel_dir / "briefs" / f"ch_{chapter_num:03d}.brief.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8-sig"))
        return None

    def _build_default_density_requirements(
        self,
        chapter_num: int,
        brief: dict[str, Any],
        outline: dict | None,
    ) -> dict[str, Any]:
        target_word_count = int(brief.get("target_word_count") or 3200)
        min_word_count = int(brief.get("min_word_count") or max(3000, target_word_count - 250))
        max_word_count = int(brief.get("max_word_count") or max(4000, target_word_count + 400))
        scene_plan = brief.get("scene_plan") or []
        minimum_scene_count = max(3, len(scene_plan) if isinstance(scene_plan, list) else 0)
        chapter_title = brief.get("title") or (outline or {}).get("title") or f"第{chapter_num}章"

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
                "动作推进",
                "物件或环境承托",
                "人物反应、对话空拍或流程阻碍",
            ],
            "expansion_policy": "删解释句不等于删内容。优先补动作、物件、流程、反应层，不用结论句凑字数。",
            "short_paragraph_guardrail": "避免整章被过多10-30字碎段打散，信息段后要有承托动作或物件。",
        }

    def _normalize_brief(self, chapter_num: int, brief: dict[str, Any]) -> dict[str, Any]:
        outline = self._get_chapter_outline(chapter_num)
        normalized = dict(brief or {})

        if outline and not normalized.get("title"):
            normalized["title"] = outline.get("title", "")
        normalized.setdefault("chapter_number", chapter_num)

        defaults = self._build_default_density_requirements(chapter_num, normalized, outline)
        normalized["target_word_count"] = int(normalized.get("target_word_count") or defaults["target_word_count"])
        normalized["min_word_count"] = int(normalized.get("min_word_count") or defaults["min_word_count"])
        normalized["max_word_count"] = int(normalized.get("max_word_count") or defaults["max_word_count"])

        density_requirements = normalized.get("density_requirements") or {}
        merged_density = dict(defaults)
        merged_density.update(density_requirements)
        normalized["density_requirements"] = merged_density

        expansion_targets = normalized.get("expansion_targets") or []
        if not expansion_targets:
            normalized["expansion_targets"] = [
                "每个场景至少补一层可见承托物，不要只剩结论。",
                "信息段后必须跟动作、视线、纸张、屏幕、权限、日志或对话空拍中的至少一种。",
                "场景切换要写桥，角色判断要落在具体操作或身体反应上。",
            ]

        anti_ai_contract = normalized.get("anti_ai_contract") or {}
        if not anti_ai_contract:
            genre_contract = (self._load_json("novel_genre_config.json") or {}).get("anti_ai_contract") or {}
            if genre_contract:
                normalized["anti_ai_contract"] = genre_contract

        if not normalized.get("disorder_anchors"):
            normalized["disorder_anchors"] = [
                {
                    "anchor_type": "paragraph_length_break",
                    "scene_hint": "任意张力积累段落之后",
                    "instruction": "最长叙述段落之后插入5-8字孤立短段，不是总结，是具体物件或动作",
                },
                {
                    "anchor_type": "unanswered_line",
                    "scene_hint": "任意对话场景",
                    "instruction": "对话后不给回应，直接切到下一段动作或视线移动",
                },
            ]

        return normalized

    def _build_bridge_contract(
        self,
        chapter_num: int,
        outline: dict | None,
        previous_ending: str,
        previous_summary: dict | None,
        previous_brief: dict | None,
    ) -> dict:
        """Build a compact opening handoff contract for the next chapter."""
        if chapter_num <= 1:
            return {
                "required": False,
                "note": "首章无需承接上章结尾，但仍要在前300字内快速建立场景、人物和冲突。",
            }

        prev_hook = ""
        cliffhanger = (previous_brief or {}).get("cliffhanger") or {}
        if isinstance(cliffhanger, dict):
            prev_hook = str(cliffhanger.get("next_chapter_hook") or cliffhanger.get("content") or "").strip()
        elif cliffhanger:
            prev_hook = str(cliffhanger).strip()

        summary_hook = ""
        if previous_summary:
            hooks = previous_summary.get("cliffhangers") or []
            if hooks:
                summary_hook = str(hooks[0]).strip()

        return {
            "required": True,
            "previous_end_excerpt": previous_ending[-180:] if previous_ending else "",
            "previous_hook": prev_hook,
            "summary_hook": summary_hook,
            "current_outline_focus": (outline or {}).get("summary", ""),
            "opening_questions": [
                "上一章最后一个状态，具体是怎么过渡到本章第一场的？",
                "如果发生了时间/地点切换，谁带来这个切换，或者是什么动作触发了这个切换？",
                "本章前120-180字先兑现哪个上章钩子，再起新的场？",
            ],
            "enforcement_note": (
                "开头优先级：承接 > 起势。前120-180字先把上一章最后一个状态接住。允许切场，但必须写出桥接动作、加载点、带路人或时间差，"
                "不能直接跳成一个更漂亮却脱节的起句。"
            ),
        }

    def _get_written_chapters(self) -> list[int]:
        """获取已写章节列表"""
        chapters_dir = self._novel_dir / "chapters"
        if not chapters_dir.exists():
            return []
        return sorted(
            int(p.stem.split("_")[1])
            for p in chapters_dir.glob("ch_*.md")
        )

    def _get_chapter_outline(self, chapter_num: int) -> dict | None:
        """获取某章大纲 - 支持两种数据结构"""
        if not self._outline:
            return None

        # 结构 1: chapters_1_20_outline.json - {"chapters": [...]}
        if "chapters" in self._outline:
            for ch in self._outline.get("chapters", []):
                if ch.get("chapter_number") == chapter_num:
                    return ch
            return None

        # 结构 2: outline.json - {"volumes": [{"chapters": [...]}]}
        for vol in self._outline.get("volumes", []):
            for ch in vol.get("chapters", []):
                if ch.get("chapter_number") == chapter_num:
                    return ch
        return None

    def _get_outline_chapter_count(self) -> int:
        """获取大纲章节总数 - 支持两种数据结构"""
        if not self._outline:
            return 0

        # 结构 1: chapters_1_20_outline.json - {"chapters": [...]}
        if "chapters" in self._outline:
            return len(self._outline.get("chapters", []))

        # 结构 2: outline.json - {"volumes": [{"chapters": [...]}]}
        total = 0
        for vol in self._outline.get("volumes", []):
            total += len(vol.get("chapters", []))
        return total

    async def _generate_director_report(self) -> DirectorReport:
        """生成导演报告"""
        self._ensure_init()

        # 节奏分析
        rhythm_analysis = self._analyze_rhythm()

        # 伏笔状态
        foreshadowing_status = self._get_foreshadowing_status()

        # 角色弧线
        character_arcs = self._get_character_arcs()

        return DirectorReport(
            novel_id=self._novel_id,
            current_chapter=max(self._written_chapters, default=0) + 1,
            written_chapters=self._written_chapters,
            outline_chapters=self._get_outline_chapter_count(),
            rhythm_analysis=rhythm_analysis,
            foreshadowing_status=foreshadowing_status,
            character_arcs=character_arcs,
        )

    def _analyze_rhythm(self) -> str:
        """分析节奏曲线"""
        if not self._session or not self._session._memory:
            return "记忆系统未初始化"

        try:
            analysis = self._session._memory.long_term.get_rhythm_analysis()
            return analysis.get("suggestion", "数据不足，无法分析节奏趋势")
        except Exception:
            return "数据不足，无法分析节奏趋势"

    def _get_foreshadowing_status(self) -> list[dict]:
        """获取伏笔状态"""
        if not self._session or not self._session._memory:
            return []

        try:
            return self._session._memory.long_term.get_foreshadowing_status()
        except Exception:
            return []

    def _get_character_arcs(self) -> list[dict]:
        """获取角色弧线"""
        if not self._characters:
            return []

        arcs = []
        for char_name, char_data in self._characters.get("characters", {}).items():
            arcs.append({
                "name": char_name,
                "current_status": char_data.get("current_status", {}),
                "goals": char_data.get("goals", []),
            })
        return arcs

    # ========================================================================
    # 核心工具方法 - 为 Claude 导演提供数据
    # ========================================================================

    def collect_context(self, chapter_num: int) -> dict:
        """
        收集 Claude 导演分析所需的全部上下文

        返回 dict 包含：
        - outline: 本章大纲
        - recent_summaries: 近 3 章摘要
        - previous_ending: 上章结尾 500 字
        - character_states: 涉及角色状态
        - world_setting_brief: 世界设定摘要
        - recent_openings: 近 3 章开头方式统计
        """
        self._ensure_init()

        # 本章大纲
        outline = self._get_chapter_outline(chapter_num)

        # 近 3 章摘要
        recent_summaries = []
        for i in range(max(1, chapter_num - 3), chapter_num):
            summary = self._load_summary(i)
            if summary:
                recent_summaries.append(summary)

        # 上章结尾 500 字
        previous_ending = ""
        if chapter_num > 1:
            prev_content = self._load_chapter(chapter_num - 1)
            if prev_content:
                previous_ending = prev_content[-500:]

        # 涉及角色状态
        character_states = {}
        if outline:
            involved = outline.get("involved_characters", [])
            if self._characters:
                for char_name in involved:
                    char_data = self._characters.get("characters", {}).get(char_name, {})
                    character_states[char_name] = {
                        "current_status": char_data.get("current_status", {}),
                        "voice": char_data.get("voice", {}),
                        "goals": char_data.get("goals", []),
                    }

        # 世界设定摘要
        world_setting_brief = ""
        if self._world_setting:
            world_setting_brief = json.dumps({
                "era": self._world_setting.get("era", ""),
                "timeline": self._world_setting.get("timeline", [])[:5],
                "factions": self._world_setting.get("factions", [])[:5],
            }, ensure_ascii=False, indent=2)

        # 近 3 章开头方式统计
        recent_openings = self._analyze_recent_openings(chapter_num)

        # genre config — loaded here so Claude has it during Director analysis
        # without needing a separate read step
        genre_config = self._load_json("novel_genre_config.json")
        previous_summary = recent_summaries[-1] if recent_summaries else None
        previous_brief = self._load_brief(chapter_num - 1) if chapter_num > 1 else None
        bridge_contract = self._build_bridge_contract(
            chapter_num,
            outline,
            previous_ending,
            previous_summary,
            previous_brief,
        )

        return {
            "chapter_number": chapter_num,
            "outline": outline,
            "recent_summaries": recent_summaries,
            "previous_ending": previous_ending,
            "previous_brief_hook": bridge_contract.get("previous_hook", ""),
            "bridge_contract": bridge_contract,
            "character_states": character_states,
            "world_setting_brief": world_setting_brief,
            "recent_openings": recent_openings,
            "genre_config": genre_config,
        }

    def _analyze_recent_openings(self, chapter_num: int) -> list[dict]:
        """分析近 3 章的开头方式，供 Claude 参考避免重复"""
        OPENING_STYLES = ['dialogue', 'action', 'flashback', 'atmosphere', 'mystery', 'introspection']
        results = []

        for i in range(max(1, chapter_num - 3), chapter_num):
            content = self._load_chapter(i)
            if content:
                opening_text = content[:300].lower()

                # 简单启发式分类
                style = 'introspection'
                if any(c in opening_text for c in ['"', '"', ''', ''', ':', ':']):
                    style = 'dialogue'
                elif any(w in opening_text for w in ['突然', '猛地', '瞬间', '轰', '炸', '跑', '冲']):
                    style = 'action'
                elif any(w in opening_text for w in ['想起', '回忆', '曾经', '那时', '当年']):
                    style = 'flashback'
                elif any(w in opening_text for w in ['夜', '暮', '晨', '日', '风', '雨', '山', '天']):
                    style = 'atmosphere'
                elif any(w in opening_text for w in ['为什么', '如何', '难道', '?', '?']):
                    style = 'mystery'

                results.append({
                    "chapter": i,
                    "style": style,
                    "first_100_chars": content[:100],
                })

        return results

    async def get_director_report(self) -> DirectorReport:
        """获取导演报告"""
        self._ensure_init()
        return await self._generate_director_report()

    # ========================================================================
    # 写作执行方法 - 调用 Pipeline
    # ========================================================================

    async def write_with_brief(self, chapter_num: int, scene_mode: bool = True) -> dict:
        """
        使用已保存的 WritingBrief 执行写作

        前置条件：
        data/novels/{novel_id}/briefs/ch_{NNN}.brief.json 已存在
        （由 Claude 导演分析后保存）

        Args:
            chapter_num: 章节号
            scene_mode: True（默认）使用场景拆分流水线 write_by_scenes；
                        False 使用原始整章一次性生成 write_chapter。
        """
        self._ensure_init()

        brief_path = self._novel_dir / "briefs" / f"ch_{chapter_num:03d}.brief.json"
        if not brief_path.exists():
            return {"success": False, "error": f"WritingBrief not found: {brief_path}"}

        if scene_mode:
            # 新流水线：场景拆分 + Disruptor Pass + 后处理
            result = await self._session.write_chapter_scene_mode(chapter_num)
        else:
            # 原始整章一次性生成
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

    async def revise_with_feedback(self, chapter_num: int, feedback: str) -> dict:
        """
        Claude 审查后带反馈重写

        Args:
            chapter_num: 章节号
            feedback: Claude 生成的具体修改意见
        """
        self._ensure_init()

        result = await self._session.revise_chapter(chapter_num, feedback)

        return {
            "success": result.success,
            "chapter": chapter_num,
            "word_count": len(result.content) if result.content else 0,
            "error": result.error,
        }

    async def lint_density(self, chapter_num: int) -> dict:
        """Run the density audit for a saved chapter."""
        self._ensure_init()

        result = await self._session.audit_density(chapter_num)
        return {
            "success": result.success,
            "chapter": chapter_num,
            "content": result.content,
            "data": result.data,
            "error": result.error,
        }

    async def update_memory(self, chapter_num: int) -> dict:
        """更新记忆系统（写作完成后的收尾工作）"""
        self._ensure_init()

        result = await self._session.update_memory(chapter_num)

        return {
            "success": result.success,
            "chapter": chapter_num,
        }

    async def rebuild_continuity_ledger(self) -> dict:
        """Rebuild the continuity ledger from saved summaries."""
        self._ensure_init()

        result = await self._session.rebuild_continuity_ledger()
        return {
            "success": result.success,
            "content": result.content,
            "data": result.data,
            "error": result.error,
        }

    async def get_fact_lock(self, chapter_num: int) -> dict:
        """Get the compact fact lock for a target chapter."""
        self._ensure_init()

        result = await self._session.get_continuity_ledger(chapter_num)
        return {
            "success": result.success,
            "chapter": chapter_num,
            "fact_lock": result.content,
            "data": result.data,
            "error": result.error,
        }

    async def lint_ai_traces(self, chapter_num: int) -> dict:
        """Inspect saved chapter text for AI-sounding patterns and weak opening bridges."""
        self._ensure_init()

        result = await self._session.lint_ai_traces(chapter_num)
        return {
            "success": result.success,
            "chapter": chapter_num,
            "content": result.content,
            "data": result.data,
            "error": result.error,
        }

    async def get_chapter_status(self, chapter_num: int) -> dict:
        """获取某章的状态（用于 Claude 审查）"""
        self._ensure_init()

        # 读取章节
        content = self._load_chapter(chapter_num)
        if not content:
            return {"exists": False, "error": "章节不存在"}

        # 读取摘要
        summary = self._load_summary(chapter_num)

        # 字数统计（中文）
        import re
        word_count = len(re.sub(r'\s+', '', content))

        return {
            "exists": True,
            "word_count": word_count,
            "content_preview": content[:500],
            "content_ending": content[-300:],
            "summary": summary,
        }

    def audit_brief(self, chapter_num: int) -> dict:
        """Audit one brief for stale schema, missing bridge, and outline drift."""
        self._ensure_init()

        brief = self._load_brief(chapter_num)
        outline = self._get_chapter_outline(chapter_num)
        issues: list[dict[str, str]] = []
        recommendations: list[str] = []

        if brief is None:
            return {
                "chapter_number": chapter_num,
                "status": "missing",
                "issues": [
                    {
                        "code": "missing_brief",
                        "message": "Brief 不存在，需要按当前大纲重新生成。",
                    }
                ],
                "recommendations": ["先根据 collect-context 结果重建该章 Brief。"],
            }

        brief_title = str(brief.get("chapter_title") or brief.get("title") or "").strip()
        outline_title = str((outline or {}).get("title") or "").strip()
        if outline_title and brief_title and outline_title != brief_title:
            issues.append(
                {
                    "code": "outline_title_mismatch",
                    "message": f"Brief 标题为“{brief_title}”，当前大纲标题为“{outline_title}”。",
                }
            )
            recommendations.append("以当前 segmented outline 的标题和摘要为准，重写该章 Brief。")

        if brief.get("chapter_number") != chapter_num:
            issues.append(
                {
                    "code": "chapter_number_mismatch",
                    "message": "Brief 内 chapter_number 与文件名不一致。",
                }
            )
            recommendations.append("修正 chapter_number，避免流水线加载错误章。")

        legacy_keys = [
            key
            for key in [
                "core_task",
                "scenes",
                "world_building_seeds",
                "anti_patterns",
                "characters_present",
            ]
            if key in brief
        ]
        if legacy_keys:
            issues.append(
                {
                    "code": "legacy_schema",
                    "message": f"检测到旧版 Brief 字段：{', '.join(legacy_keys)}。",
                }
            )
            recommendations.append("把旧版 core_task/scenes 结构改成 WritingBrief 新 schema。")

        bridge_contract = brief.get("bridge_contract") or brief.get("opening_bridge")
        if chapter_num > 1 and not bridge_contract:
            issues.append(
                {
                    "code": "missing_bridge_contract",
                    "message": "续章缺少开场桥接合同，开头容易直接跳场。",
                }
            )
            recommendations.append("补写 bridge_contract，并让 opening / Scene 1 先承接上章接口。")

        opening = brief.get("opening") or {}
        if not opening.get("hook"):
            issues.append(
                {
                    "code": "missing_opening_hook",
                    "message": "opening.hook 缺失，Writer 缺少第一镜头抓手。",
                }
            )
            recommendations.append("补写 opening.hook 和 first_sentence_hint。")

        scene_plan = brief.get("scene_plan")
        if not isinstance(scene_plan, list) or not scene_plan:
            issues.append(
                {
                    "code": "missing_scene_plan",
                    "message": "缺少 scene_plan，无法约束章节推进顺序。",
                }
            )
            recommendations.append("至少写出 3 个场景节点，明确 Scene 1 的桥接任务。")

        target_word_count = brief.get("target_word_count")
        if not target_word_count:
            issues.append(
                {
                    "code": "missing_target_word_count",
                    "message": "缺少 target_word_count，Writer 容易默认写成骨架稿。",
                }
            )
            recommendations.append("为本章补 target_word_count / min_word_count / max_word_count。")

        density_requirements = brief.get("density_requirements") or {}
        if not density_requirements:
            issues.append(
                {
                    "code": "missing_density_requirements",
                    "message": "缺少 density_requirements，系统无法约束场景厚度和补层策略。",
                }
            )
            recommendations.append("补写 density_requirements 和 expansion_targets，避免只完成剧情骨架。")

        novel_constraints = brief.get("novel_constraints") or {}
        if not (novel_constraints.get("scene_hard_constraints") or []):
            issues.append(
                {
                    "code": "missing_scene_constraints",
                    "message": "novel_constraints.scene_hard_constraints 缺失。",
                }
            )
            recommendations.append("补写场景硬约束，避免 Writer 脱离题材规则。")

        anti_ai_contract = brief.get("anti_ai_contract") or {}
        genre_contract = (self._load_json("novel_genre_config.json") or {}).get("anti_ai_contract") or {}
        if not anti_ai_contract and not genre_contract:
            issues.append(
                {
                    "code": "missing_anti_ai_contract",
                    "message": "缺少反AI句式硬约束，后续很容易再次写出解释腔。",
                }
            )
            recommendations.append("在 brief 或 novel_genre_config.json 中补 anti_ai_contract。")

        cliffhanger = brief.get("cliffhanger")
        if not cliffhanger:
            issues.append(
                {
                    "code": "missing_cliffhanger",
                    "message": "缺少章节结尾卡点。",
                }
            )
            recommendations.append("补写 cliffhanger 和 next_chapter_hook。")

        status = "ok"
        blocking_codes = {
            "missing_brief",
            "outline_title_mismatch",
            "legacy_schema",
            "missing_bridge_contract",
            "missing_scene_plan",
        }
        if any(issue["code"] in blocking_codes for issue in issues):
            status = "rewrite_recommended"
        elif issues:
            status = "fix_recommended"

        if not recommendations and issues:
            recommendations.append("按当前大纲和最近章节连续性修订该章 Brief。")

        return {
            "chapter_number": chapter_num,
            "title": brief_title or outline_title,
            "status": status,
            "issues": issues,
            "recommendations": recommendations,
        }

    def audit_briefs(self, start_chapter: int = 1, end_chapter: int | None = None) -> list[dict]:
        """Audit a chapter range of briefs."""
        self._ensure_init()
        if end_chapter is None:
            end_chapter = self._get_outline_chapter_count()
        if end_chapter < start_chapter:
            start_chapter, end_chapter = end_chapter, start_chapter
        return [
            self.audit_brief(chapter_num)
            for chapter_num in range(start_chapter, end_chapter + 1)
        ]

    # ========================================================================
    # 数据保存方法 - 保存 Claude 生成的 Brief
    # ========================================================================

    def save_brief(self, chapter_num: int, brief: dict) -> Path:
        """
        保存 Claude 生成的 WritingBrief 到 JSON 文件

        Args:
            chapter_num: 章节号
            brief: WritingBrief dict（由 Claude 生成）

        Returns:
            保存的文件路径
        """
        self._ensure_init()

        briefs_dir = self._novel_dir / "briefs"
        briefs_dir.mkdir(exist_ok=True)

        brief_path = briefs_dir / f"ch_{chapter_num:03d}.brief.json"
        normalized = self._normalize_brief(chapter_num, brief)
        brief_path.write_text(json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8")

        return brief_path


# ============================================================================
# 全局单例
# ============================================================================

director_mode = DirectorMode()


# CLI 入口
if __name__ == "__main__":
    import asyncio
    import sys

    async def cli():
        if len(sys.argv) < 3:
            print("用法：python -m src.skills.director_mode <novel_id> <command> [args]")
            print("命令:")
            print("  status                      - 查看项目状态")
            print("  report                      - 生成导演报告")
            print("  collect-context <ch>        - 收集上下文（给 Claude 分析）")
            print("  write-with-brief <ch>       - 使用 Brief 执行写作")
            print("  revise <ch> --feedback \"..\" - 带反馈重写")
            print("  update-memory <ch>          - 更新记忆")
            print("  rebuild-ledger              - 重建 continuity ledger")
            print("  fact-lock <ch>              - 查看某章的硬事实锁")
            print("  lint-ai <ch>                - 检查某章AI痕迹与开场桥接")
            print("  lint-density <ch>           - 检查某章字数与场景厚度")
            print("  audit-briefs [start] [end]  - 审计 Brief 是否缺桥接/旧 schema/脱大纲")
            return

        novel_id = sys.argv[1]
        command = sys.argv[2]

        # 激活
        report = await director_mode.activate(novel_id)
        print(f"Director 模式已激活：{novel_id}")
        print(f"已写章节：{report.written_chapters}")
        print(f"下一章：{report.current_chapter}")

        if command == "status":
            print(f"大纲章节：{report.outline_chapters}")
            print(f"节奏分析：{report.rhythm_analysis}")

        elif command == "report":
            full_report = await director_mode.get_director_report()
            print(f"\n=== 导演报告 ===")
            print(f"小说 ID: {full_report.novel_id}")
            print(f"已写章节：{full_report.written_chapters}")
            print(f"下一章：{full_report.current_chapter}")
            print(f"节奏分析：{full_report.rhythm_analysis}")

        elif command == "collect-context" and len(sys.argv) > 3:
            ch = int(sys.argv[3])
            ctx = director_mode.collect_context(ch)
            print(f"\n=== 第{ch}章上下文 ===")
            print(f"大纲：{json.dumps(ctx['outline'], ensure_ascii=False, indent=2) if ctx['outline'] else '无'}")
            print(f"\n近 3 章摘要数量：{len(ctx['recent_summaries'])}")
            print(f"上章结尾字数：{len(ctx['previous_ending'])}")
            print(f"涉及角色：{list(ctx['character_states'].keys())}")
            print(f"\nJSON 输出：")
            print(json.dumps(ctx, ensure_ascii=False, indent=2))

        elif command == "write-with-brief" and len(sys.argv) > 3:
            ch = int(sys.argv[3])
            result = await director_mode.write_with_brief(ch)
            if result["success"]:
                print(f"第{ch}章完成 ({result.get('word_count', '?')}字)")
                print(f"Brief 路径：{result.get('brief_path')}")
            else:
                print(f"第{ch}章失败：{result.get('error', '未知')}")

        elif command == "revise" and len(sys.argv) > 4:
            ch = int(sys.argv[3])
            # 解析 --feedback 参数
            feedback = ""
            for i, arg in enumerate(sys.argv[4:], start=4):
                if arg == "--feedback" and i + 1 < len(sys.argv):
                    feedback = sys.argv[i + 1]
                    break
            if not feedback:
                print("错误：请提供 --feedback 参数")
                return
            result = await director_mode.revise_with_feedback(ch, feedback)
            if result["success"]:
                print(f"第{ch}章重写完成 ({result.get('word_count', '?')}字)")
            else:
                print(f"第{ch}章重写失败：{result.get('error', '未知')}")

        elif command == "update-memory" and len(sys.argv) > 3:
            ch = int(sys.argv[3])
            result = await director_mode.update_memory(ch)
            if result["success"]:
                print(f"第{ch}章记忆已更新")
            else:
                print(f"第{ch}章记忆更新失败：{result.get('error', '未知')}")

        elif command == "rebuild-ledger":
            result = await director_mode.rebuild_continuity_ledger()
            if result["success"]:
                print(result["content"])
                print(json.dumps(result.get("data", {}), ensure_ascii=False, indent=2))
            else:
                print(f"ledger 重建失败：{result.get('error', '未知')}")

        elif command == "fact-lock" and len(sys.argv) > 3:
            ch = int(sys.argv[3])
            result = await director_mode.get_fact_lock(ch)
            if result["success"]:
                print(result["fact_lock"])
            else:
                print(f"fact lock 获取失败：{result.get('error', '未知')}")

        elif command == "lint-ai" and len(sys.argv) > 3:
            ch = int(sys.argv[3])
            result = await director_mode.lint_ai_traces(ch)
            if result["success"]:
                print(result["content"])
            else:
                print(f"lint-ai 失败：{result.get('error', '未知')}")

        elif command == "lint-density" and len(sys.argv) > 3:
            ch = int(sys.argv[3])
            result = await director_mode.lint_density(ch)
            if result["success"]:
                print(result["content"])
            else:
                print(f"lint-density 失败：{result.get('error', '未知')}")

        elif command == "audit-briefs":
            start_ch = int(sys.argv[3]) if len(sys.argv) > 3 else 1
            end_ch = int(sys.argv[4]) if len(sys.argv) > 4 else None
            audits = director_mode.audit_briefs(start_ch, end_ch)
            print("\n=== Brief 审计 ===")
            for item in audits:
                print(
                    f"ch{item['chapter_number']:03d} {item.get('title', '')}: {item['status']}"
                )
                for issue in item.get("issues", []):
                    print(f"  - [{issue['code']}] {issue['message']}")
                for recommendation in item.get("recommendations", []):
                    print(f"    建议：{recommendation}")

        elif command == "chapter-status" and len(sys.argv) > 3:
            ch = int(sys.argv[3])
            status = await director_mode.get_chapter_status(ch)
            print(f"第{ch}章状态：{json.dumps(status, ensure_ascii=False, indent=2)}")

    asyncio.run(cli())
