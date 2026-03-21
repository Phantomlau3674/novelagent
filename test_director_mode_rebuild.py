from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.context_assembler import ContextAssembler
from src.models.data_models import ChapterOutline
from src.skills.director_mode import DirectorMode
from src.skills_core import NovelSession


class _FakeSession:
    def __init__(self, shape_path: Path) -> None:
        self.shape_path = shape_path
        self.compile_calls: list[int] = []

    async def compile_chapter_shape(self, chapter_num: int):
        self.compile_calls.append(chapter_num)
        payload = json.loads(self.shape_path.read_text(encoding="utf-8-sig"))
        payload["segment_plan"][-1]["target_words"] = 220
        self.shape_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return type("Result", (), {"success": True, "data": payload, "content": "", "error": ""})()

    def _load_generation_freeze(self) -> dict:
        return {"active": False, "stale_all_briefs": False, "stale_chapters": []}

    def _save_generation_freeze(self, manifest: dict) -> None:
        return None


class DirectorModeRebuildTests(unittest.TestCase):
    def test_director_brief_payload_omits_legacy_writer_fields(self) -> None:
        director = DirectorMode()
        director._initialized = True
        director._novel_id = "demo"
        director._novel_dir = Path(".")
        director._outline = {
            "chapters": [
                {
                    "chapter_number": 3,
                    "title": "面试",
                    "summary": "席德被带去做评估。",
                    "cliffhanger": "评估员说：去三楼报到吧。",
                    "involved_characters": ["席德", "评估员"],
                }
            ]
        }
        director.collect_context = lambda chapter_num: {"summary": "context"}  # type: ignore[method-assign]
        director._load_chapter_shape = lambda chapter_num: {  # type: ignore[method-assign]
            "chapter_type": "procedure",
            "shape_signature": "sig",
            "segment_plan": [
                {"segment_id": "seg_01", "segment_role": "hook", "segment_goal": "先承接", "conflict_payload": "带去评估", "target_words": 900},
                {"segment_id": "seg_02", "segment_role": "procedure", "segment_goal": "落流程", "conflict_payload": "扫描评估", "target_words": 1100},
                {"segment_id": "seg_03", "segment_role": "dialogue_pressure", "segment_goal": "压问答", "conflict_payload": "信息不对称", "target_words": 900},
                {"segment_id": "seg_04", "segment_role": "ending_hook", "segment_goal": "收在报到", "conflict_payload": "给下章接口", "target_words": 260},
            ],
            "transition_rules": [{"tone_shift": "cool->hard"}],
            "detail_ledger": {},
        }
        director._get_discussion_entry = lambda chapter_num: {  # type: ignore[method-assign]
            "true_conflict": "系统先量他够不够资格留下。",
            "chapter_type": "procedure",
            "ending_interface": {"target_hook": "评估员说：去三楼报到吧。"},
        }
        director._get_reveal_rule = lambda chapter_num: {  # type: ignore[method-assign]
            "chapter_mission": "席德被带去做一次冷测压式评估。",
            "surface_conflict": "被量资格。",
            "deep_contradiction": "被录用不等于被信任。",
            "unsaid_truth": "真正的问题还不会让他碰。",
            "depth_carrier": "流程压力",
            "allowed_reveals": [],
            "forbidden_reveals": ["1793"],
        }
        director._load_brief = lambda chapter_num: {}  # type: ignore[method-assign]
        director._load_summary = lambda chapter_num: None  # type: ignore[method-assign]
        director._load_chapter = lambda chapter_num: None  # type: ignore[method-assign]
        director._build_bridge_contract = lambda chapter_num, outline, previous_ending, previous_summary, previous_brief: {  # type: ignore[method-assign]
            "required": True,
            "bridge_source_mode": "outline_first",
            "authoritative_previous_hook": "席德跟着引路人继续往前。",
            "entry_action": "席德被带去做一次冷测压式评估。",
            "opening_questions": ["上一章动作怎么接进来"],
        }
        director._build_default_density_requirements = lambda chapter_num, brief, outline: {"target_word_count": 3300}  # type: ignore[method-assign]
        director._build_default_dialogue_tension = lambda chapter_num, reveal_rule, discussion: {}  # type: ignore[method-assign]
        director._build_default_character_notes = lambda chapter_num, reveal_rule: {}  # type: ignore[method-assign]
        director._build_novel_constraints = lambda chapter_num, outline, reveal_rule: {}  # type: ignore[method-assign]
        director._build_anti_ai_contract = lambda chapter_num, outline: {}  # type: ignore[method-assign]
        director._build_style_anchor = lambda chapter_num: {}  # type: ignore[method-assign]
        director._build_context_control = lambda chapter_num: {}  # type: ignore[method-assign]
        director._build_mechanics_plan = lambda chapter_num, outline, reveal_rule: {}  # type: ignore[method-assign]
        director._build_expansion_targets = lambda chapter_num, outline, reveal_rule: []  # type: ignore[method-assign]
        director._infer_depth_bundle = lambda **kwargs: (  # type: ignore[method-assign]
            "席德被带去做一次冷测压式评估。",
            "被量资格。",
            "被录用不等于被信任。",
            "流程压力",
        )
        director._load_json = lambda filename: {"style_canon": {"label": "general_story_first"}} if filename == "director_profile.json" else {}  # type: ignore[method-assign]

        brief = director._build_brief_payload(3)

        for legacy_field in (
            "opening",
            "cliffhanger",
            "scene_plan",
            "scene_question",
            "scene_block",
            "scene_turn",
            "scene_aftertaste",
            "dopamine_cycle",
            "shuangdian_nodes",
        ):
            self.assertNotIn(legacy_field, brief)
        self.assertEqual(brief["chapter_title"], "面试")
        self.assertEqual(brief["ending_hook"], "评估员说：去三楼报到吧。")
        self.assertIn("bridge_contract", brief)
        self.assertIn("segment_plan", brief)

    def test_project_writer_prompt_uses_packet_only_terms(self) -> None:
        prompt_path = Path("config/prompts/writer_wenming_zhilun_001.txt")
        prompt = prompt_path.read_text(encoding="utf-8-sig")

        self.assertIn("WriterPacket", prompt)
        self.assertNotIn("WritingBrief", prompt)
        self.assertNotIn("scene_plan", prompt)
        self.assertNotIn("chapter_shape", prompt)

    def test_context_assembler_focused_without_runtime_still_returns_packet_only_shell(self) -> None:
        storage = SimpleNamespace()
        assembler = ContextAssembler(storage)  # type: ignore[arg-type]
        assembler._load_prompt = lambda filename: asyncio.sleep(0, result="writer-system")  # type: ignore[method-assign]

        outline = ChapterOutline(chapter_id="ch_002", chapter_number=2, title="Chapter 2", summary="Observe the light pulse")

        messages = asyncio.run(
            assembler.assemble_writer("demo", outline, focused=True)
        )

        self.assertEqual(len(messages), 2)
        self.assertIn("WriterPacket:", messages[1]["content"])
        self.assertNotIn("开场桥接合同", messages[1]["content"])
        self.assertNotIn("上一章结尾", messages[1]["content"])

    def test_context_assembler_focused_writer_uses_only_writer_packet(self) -> None:
        storage = SimpleNamespace()
        assembler = ContextAssembler(storage)  # type: ignore[arg-type]
        assembler._load_prompt = lambda filename: asyncio.sleep(0, result="writer-system")  # type: ignore[method-assign]
        assembler._summarize_world = lambda novel_id: "world"  # type: ignore[method-assign]
        assembler._get_character_statuses = lambda novel_id, chars: "characters"  # type: ignore[method-assign]
        assembler.build_fact_lock = lambda novel_id, outline, lookback=5: asyncio.sleep(0, result="facts")  # type: ignore[method-assign]
        assembler._get_recent_summaries = lambda *args, **kwargs: "summaries"  # type: ignore[method-assign]
        assembler._get_chapter_ending = lambda *args, **kwargs: "ending"  # type: ignore[method-assign]
        assembler._build_opening_bridge = lambda *args, **kwargs: "bridge"  # type: ignore[method-assign]
        assembler._build_rag_references = lambda outline: asyncio.sleep(0, result="rag")  # type: ignore[method-assign]
        assembler._build_debate_placeholder = lambda outline: "debate"  # type: ignore[method-assign]

        outline = ChapterOutline(chapter_id="ch_001", chapter_number=1, title="Chapter 1", summary="Summary")
        runtime_packet = {"chapter_title": "Chapter 1", "chapter_mission": "Stay on hook", "segment_plan": []}

        messages = asyncio.run(
            assembler.assemble_writer("demo", outline, focused=True, runtime_packet=runtime_packet)
        )

        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["content"], "writer-system")
        self.assertIn("WriterPacket:", messages[1]["content"])
        self.assertNotIn("开场桥接合同", messages[1]["content"])
        self.assertNotIn("上一章结尾", messages[1]["content"])
        self.assertNotIn("最近章节摘要", messages[1]["content"])

    def test_runtime_packet_is_slimmed_for_writer(self) -> None:
        session = NovelSession()
        session._novel_id = "demo"
        session._storage = object()

        outline = type(
            "Outline",
            (),
            {
                "title": "面试",
                "summary": "席德被带到录用司，接受冷测压式评估，最后拿到去三楼报到的命令。",
                "involved_characters": ["席德", "考官"],
                "key_scenes": [],
            },
        )()

        session._get_outline = lambda chapter: outline  # type: ignore[method-assign]
        session._ensure_director_profile = lambda: {  # type: ignore[method-assign]
            "voice_bible": {
                "席德": {
                    "speech_pattern": "短句，逻辑强",
                    "sentence_length": "medium",
                    "emotional_expression": "suppressed",
                },
                "考官": {
                    "speech_pattern": "冷静短句",
                    "sentence_length": "short",
                    "emotional_expression": "reserved",
                },
            },
            "segment_style_cards": session._default_segment_style_cards(),
        }
        session._get_reveal_rule = lambda chapter: {  # type: ignore[method-assign]
            "chapter_mission": "席德被带到录用司，接受冷测压式评估",
            "surface_conflict": "系统也在看他配不配被放进来。",
            "deep_contradiction": "被录用不等于被信任。",
            "unsaid_truth": "真正的伤口还不让他碰。",
            "depth_carrier": "流程压力",
            "allowed_reveals": [],
            "forbidden_reveals": ["1793"],
        }
        session._load_chapter_shape = lambda chapter: {  # type: ignore[method-assign]
            "shape_signature": "sig",
            "segment_plan": [
                {"segment_id": "seg_01", "segment_role": "hook", "target_words": 760},
                {"segment_id": "seg_02", "segment_role": "procedure", "target_words": 760},
                {"segment_id": "seg_03", "segment_role": "dialogue_pressure", "target_words": 760},
                {"segment_id": "seg_04", "segment_role": "ending_hook", "target_words": 220},
            ],
            "detail_ledger": {
                "must_use_details": [{"detail_key": "d1", "content": "录用司门口", "source": "outline"}],
                "allowed_details": [{"detail_key": "d2", "content": "扫描光", "source": "outline"}],
                "forbidden_details": ["1793"],
                "segment_details": {
                    "seg_01": [{"detail_key": "d1", "content": "录用司门口", "source": "outline"}],
                    "seg_02": [{"detail_key": "d2", "content": "扫描光", "source": "outline"}],
                    "seg_03": [],
                    "seg_04": [],
                },
                "max_new_details_per_segment": 2,
                "max_new_named_nouns_per_segment": 1,
            },
        }
        session._get_director_constraints = lambda: {  # type: ignore[method-assign]
            "previous_segment_tail_chars": 180,
            "preserve_segment_boundaries": True,
            "postprocess_mode": "audit_only",
        }
        session._get_stage_contract = lambda chapter: {  # type: ignore[method-assign]
            "protagonist_form": "observer",
            "allowed_spaces": ["录用司"],
            "forbidden_spaces": ["工位"],
            "allowed_interactions": ["评估"],
            "forbidden_actions": ["报到"],
            "allowed_institutions": ["录用司"],
            "forbidden_institutions": [],
            "reveal_blacklist": ["1793"],
            "forbidden_terms": [],
        }
        session._brief_staleness_report = lambda chapter, brief=None: {"stale": False}  # type: ignore[method-assign]
        session._outline_hook = lambda chapter, fallback_to_summary=False: (  # type: ignore[method-assign]
            "评估员说：去三楼报到吧。你的上级在等你。"
            if chapter == 3
            else "席德跟着引路人往中华文明局走，视线还挂在那道暗纹上。"
        )

        packet = session._compile_runtime_brief_payload(
            3,
            {
                "chapter_title": "面试",
                "chapter_mission": "席德被带到录用司，接受冷测压式评估",
                "bridge_contract": {"summary_hook": "那道暗纹是什么"},
                "novel_constraints": {"character_voice_reminders": {"席德": "警惕、少说、多看。"}},
            },
        )

        self.assertNotIn("scene_obligations", packet)
        self.assertNotIn("chapter_shape", packet)
        self.assertNotIn("opening_bridge", packet)
        self.assertEqual(packet["ending_hook"], "评估员说：去三楼报到吧")
        self.assertEqual(packet["draft_mode"], "split_halves")
        self.assertEqual(
            set(packet["bridge_contract"].keys()),
            {"authoritative_previous_hook", "must_answer", "entry_action"},
        )
        self.assertNotIn("voice_bible", packet["voice_anchor"])
        self.assertLessEqual(len(packet["required_details"]), 5)

    def test_runtime_packet_ignores_legacy_brief_writer_fields(self) -> None:
        session = NovelSession()
        session._novel_id = "demo"
        session._storage = object()

        outline = type(
            "Outline",
            (),
            {
                "title": "面试",
                "summary": "席德被带去评估。",
                "involved_characters": ["席德", "评估员"],
                "key_scenes": [],
                "cliffhanger": "评估员说：去三楼报到吧。",
            },
        )()
        session._get_outline = lambda chapter: outline  # type: ignore[method-assign]
        session._ensure_director_profile = lambda: {  # type: ignore[method-assign]
            "voice_bible": {"席德": {"speech_pattern": "短句", "sentence_length": "medium", "emotional_expression": "suppressed"}},
            "segment_style_cards": session._default_segment_style_cards(),
        }
        session._get_reveal_rule = lambda chapter: {  # type: ignore[method-assign]
            "chapter_mission": "席德被带去做一次冷测压式评估。",
            "surface_conflict": "被量资格。",
            "deep_contradiction": "被录用不等于被信任。",
            "unsaid_truth": "真正的问题还不会让他碰。",
            "depth_carrier": "流程压力",
            "allowed_reveals": [],
            "forbidden_reveals": ["1793"],
        }
        session._load_chapter_shape = lambda chapter: {  # type: ignore[method-assign]
            "shape_signature": "sig",
            "segment_plan": [
                {"segment_id": "seg_01", "segment_role": "hook", "target_words": 900},
                {"segment_id": "seg_02", "segment_role": "procedure", "target_words": 1100},
                {"segment_id": "seg_03", "segment_role": "dialogue_pressure", "target_words": 900},
                {"segment_id": "seg_04", "segment_role": "ending_hook", "target_words": 260},
            ],
            "detail_ledger": {"must_use_details": [], "allowed_details": [], "segment_details": {}, "forbidden_details": []},
        }
        session._get_director_constraints = lambda: {  # type: ignore[method-assign]
            "previous_segment_tail_chars": 180,
            "preserve_segment_boundaries": True,
            "postprocess_mode": "audit_only",
        }
        session._get_stage_contract = lambda chapter: {  # type: ignore[method-assign]
            "protagonist_form": "observer",
            "allowed_spaces": ["录用司"],
            "forbidden_spaces": ["工位"],
            "allowed_interactions": ["评估"],
            "forbidden_actions": ["报到"],
            "allowed_institutions": ["录用司"],
            "forbidden_institutions": [],
            "reveal_blacklist": ["1793"],
            "forbidden_terms": [],
        }
        session._brief_staleness_report = lambda chapter, brief=None: {"stale": False}  # type: ignore[method-assign]
        session._outline_hook = lambda chapter, fallback_to_summary=False: "评估员说：去三楼报到吧。" if chapter == 3 else "席德跟着引路人继续往前。"  # type: ignore[method-assign]

        packet = session._compile_runtime_brief_payload(
            3,
            {
                "chapter_title": "面试",
                "chapter_mission": "席德被带去做一次冷测压式评估。",
                "chapter_boundary": "评估员说：去三楼报到吧。",
                "ending_hook": "评估员说：去三楼报到吧。",
                "bridge_contract": {
                    "authoritative_previous_hook": "席德跟着引路人继续往前。",
                    "must_answer": ["上一章动作怎么接进来"],
                    "entry_action": "席德被带去做一次冷测压式评估。",
                },
                "segment_plan": [
                    {"segment_id": "seg_01", "segment_role": "hook", "target_words": 900},
                    {"segment_id": "seg_02", "segment_role": "procedure", "target_words": 1100},
                    {"segment_id": "seg_03", "segment_role": "dialogue_pressure", "target_words": 900},
                    {"segment_id": "seg_04", "segment_role": "ending_hook", "target_words": 260},
                ],
                "required_details": [{"detail_key": "d1", "content": "录用司门口", "source": "outline"}],
                "voice_anchor": {"pov_voice": {"name": "席德"}},
                "opening": {"hook": "BAD_LEGACY_OPEN"},
                "cliffhanger": {"content": "BAD_LEGACY_END"},
                "scene_plan": [{"purpose": "BAD_LEGACY_SCENE"}],
                "scene_question": ["BAD_LEGACY_QUESTION"],
            },
        )

        dumped = json.dumps(packet, ensure_ascii=False)
        self.assertNotIn("BAD_LEGACY_OPEN", dumped)
        self.assertNotIn("BAD_LEGACY_END", dumped)
        self.assertNotIn("BAD_LEGACY_SCENE", dumped)
        self.assertNotIn("BAD_LEGACY_QUESTION", dumped)

    def test_split_halves_nonfinal_segment_gets_relaxed_length_budget(self) -> None:
        session = NovelSession()
        packet = {
            "chapter_number": 2,
            "draft_mode": "split_halves",
            "segment_index": 1,
            "segment_count": 4,
            "ending_hook": "席德跟着引路人往中华文明局走，视线还挂在那道暗纹上",
            "segment": {
                "segment_role": "hook",
                "target_words": 1020,
            },
            "stage_contract": {
                "reveal_blacklist": [],
                "hard_stop_cues": [],
            },
        }

        text = "甲" * 1363
        hits = session._segment_hard_violations(packet, text)

        self.assertNotIn("__segment_length_overrun__", hits)

    def test_middle_segment_can_mention_ending_hook_without_hard_fail(self) -> None:
        session = NovelSession()
        packet = {
            "chapter_number": 3,
            "draft_mode": "split_halves",
            "segment_index": 2,
            "segment_count": 4,
            "ending_hook": "评估员说：去三楼报到吧。",
            "segment": {
                "segment_role": "procedure",
                "target_words": 1046,
            },
            "stage_contract": {
                "reveal_blacklist": [],
                "hard_stop_cues": ["评估员说：去三楼报到吧。"],
            },
        }

        hits = session._segment_hard_violations(packet, "评估员说：去三楼报到吧。")

        self.assertNotIn("__premature_boundary_cue__", hits)
        self.assertNotIn("__premature_ending_hook__", hits)

    def test_split_halves_first_segment_can_touch_hook_without_premature_fail(self) -> None:
        session = NovelSession()
        packet = {
            "chapter_number": 3,
            "draft_mode": "split_halves",
            "segment_index": 1,
            "segment_count": 4,
            "ending_hook": "评估员说：去三楼报到吧。",
            "segment": {
                "segment_role": "hook",
                "target_words": 1048,
            },
            "stage_contract": {
                "reveal_blacklist": [],
                "hard_stop_cues": ["评估员说：去三楼报到吧。"],
            },
        }

        hits = session._segment_hard_violations(packet, "评估员说：去三楼报到吧。")

        self.assertNotIn("__premature_boundary_cue__", hits)
        self.assertNotIn("__premature_ending_hook__", hits)

    def test_write_by_scenes_uses_runtime_hooks_instead_of_legacy_brief_fields(self) -> None:
        session = NovelSession()
        session._initialized = True
        session._novel_id = "demo"
        session._storage = SimpleNamespace()
        session._disruptor = object()

        async def fake_readiness(chapter_number: int):
            return SimpleNamespace(success=True, data={"ready": True}, content="", error="")

        async def fake_compile(chapter_number: int):
            return SimpleNamespace(
                success=True,
                data={
                    "chapter_title": "第1章",
                    "draft_mode": "single_pass",
                    "bridge_contract": {
                        "authoritative_previous_hook": "",
                        "must_answer": "他为什么还站在台上",
                        "entry_action": "席德抬头看见屏幕还亮着",
                    },
                    "ending_hook": "意识熄灭前，投影幕布上的文明树亮了起来。",
                    "stage_contract": {
                        "protagonist_form": "observer",
                        "forbidden_spaces": ["工位"],
                        "reveal_blacklist": [],
                    },
                    "stage_contract": {
                        "protagonist_form": "observer",
                        "forbidden_spaces": ["工位"],
                        "reveal_blacklist": [],
                    },
                    "director_constraints": {
                        "disable_disruptor_reflow": True,
                        "preserve_segment_boundaries": True,
                        "postprocess_mode": "audit_only",
                    },
                    "segment_plan": [
                        {"segment_id": "seg_01", "segment_role": "hook", "segment_goal": "台上先稳住", "target_words": 1400},
                        {"segment_id": "seg_02", "segment_role": "ending_hook", "segment_goal": "收在树亮", "target_words": 1700},
                    ],
                    "shape_signature": "sig",
                },
                content="",
                error="",
            )

        captured_notes: list[str] = []

        async def fake_write_scene_only(
            chapter_number: int,
            scene_idx: int,
            extra_notes: str = "",
            previous_segment_ending: str = "",
            runtime_packet: dict | None = None,
        ):
            captured_notes.append(extra_notes)
            return SimpleNamespace(success=True, content=f"segment {scene_idx}", data={}, error="")

        session.get_generation_readiness = fake_readiness  # type: ignore[method-assign]
        session.compile_runtime_brief = fake_compile  # type: ignore[method-assign]
        session._load_brief_payload = lambda chapter_number: {  # type: ignore[method-assign]
            "chapter_title": "Legacy第1章",
            "opening": {"hook": "BAD_LEGACY_OPEN", "first_sentence_hint": "BAD_HINT"},
            "cliffhanger": {"content": "BAD_LEGACY_END"},
            "disorder_anchors": [],
        }
        session.write_scene_only = fake_write_scene_only  # type: ignore[method-assign]

        result = asyncio.run(session.write_by_scenes(1))

        self.assertTrue(result.success, result.error)
        joined = "\n".join(captured_notes)
        self.assertNotIn("BAD_LEGACY_OPEN", joined)
        self.assertNotIn("BAD_HINT", joined)
        self.assertNotIn("BAD_LEGACY_END", joined)
        self.assertIn("entry_action=席德抬头看见屏幕还亮着", captured_notes[0])
        self.assertIn("must_answer=他为什么还站在台上", captured_notes[0])
        self.assertIn("ending_hook=意识熄灭前，投影幕布上的文明树亮了起来。", captured_notes[-1])

    def test_write_by_scenes_marks_rejected_status_when_segment_hard_fails(self) -> None:
        saved: dict[str, object] = {}

        class _Storage:
            def load_director_profile(self, novel_id: str) -> dict:
                return {}

            def save_rejected_attempt(self, novel_id: str, chapter_id: str, payload: dict):
                saved["rejected_payload"] = payload
                return Path(f"data/novels/{novel_id}/reviews/rejected/{chapter_id}.attempt.json")

            def save_chapter_status(self, novel_id: str, chapter_id: str, payload: dict) -> None:
                saved["status_payload"] = payload

        session = NovelSession()
        session._initialized = True
        session._novel_id = "demo"
        session._storage = _Storage()
        session._disruptor = object()

        async def fake_readiness(chapter_number: int):
            return SimpleNamespace(success=True, data={"ready": True}, content="", error="")

        async def fake_compile(chapter_number: int):
            return SimpleNamespace(
                success=True,
                data={
                    "chapter_title": "第1章",
                    "draft_mode": "single_pass",
                    "bridge_contract": {
                        "authoritative_previous_hook": "",
                        "must_answer": "他为什么还站在台上",
                        "entry_action": "席德抬头看见屏幕还亮着",
                    },
                    "ending_hook": "意识熄灭前，投影幕布上的文明树亮了起来。",
                    "director_constraints": {
                        "disable_disruptor_reflow": True,
                        "preserve_segment_boundaries": True,
                        "postprocess_mode": "audit_only",
                    },
                    "segment_plan": [
                        {"segment_id": "seg_01", "segment_role": "hook", "segment_goal": "台上先稳住", "target_words": 1400},
                        {"segment_id": "seg_02", "segment_role": "ending_hook", "segment_goal": "收在树亮", "target_words": 1700},
                    ],
                    "shape_signature": "sig",
                },
                content="",
                error="",
            )

        async def fake_write_scene_only(
            chapter_number: int,
            scene_idx: int,
            extra_notes: str = "",
            previous_segment_ending: str = "",
            runtime_packet: dict | None = None,
        ):
            if scene_idx == 2:
                return SimpleNamespace(
                    success=False,
                    content="",
                    data={},
                    error="Segment 2 unresolved hard violations: 工位, outline_boundary_missing, __ending_hook_overrun__",
                )
            return SimpleNamespace(success=True, content="segment 1", data={}, error="")

        session.get_generation_readiness = fake_readiness  # type: ignore[method-assign]
        session.compile_runtime_brief = fake_compile  # type: ignore[method-assign]
        session._load_brief_payload = lambda chapter_number: {"disorder_anchors": []}  # type: ignore[method-assign]
        session.write_scene_only = fake_write_scene_only  # type: ignore[method-assign]

        result = asyncio.run(session.write_by_scenes(1))

        self.assertFalse(result.success)
        self.assertIn("Segment 2 failed", result.error)
        status_payload = saved["status_payload"]
        self.assertEqual(status_payload["status"], "rejected")
        self.assertFalse(status_payload["trusted_summary"])
        self.assertIn("outline_boundary_missing", status_payload["hard_fail_codes"])
        self.assertIn("__ending_hook_overrun__", status_payload["hard_fail_codes"])
        rejected_payload = saved["rejected_payload"]
        self.assertEqual(rejected_payload["status"], "rejected")
        self.assertIn("segment_generation_failed", rejected_payload["hard_fail_codes"])

    def test_pick_segment_roles_compresses_early_single_mission_chapter(self) -> None:
        session = NovelSession()
        session._get_chapter_shape_bias = lambda chapter: {  # type: ignore[method-assign]
            "preferred_roles": [
                "hook",
                "procedure",
                "observation",
                "dialogue_pressure",
                "conflict_turn",
                "aftertaste",
                "ending_hook",
            ]
        }
        outline = type(
            "Outline",
            (),
            {
                "title": "面试",
                "summary": "席德被带到录用司，接受冷测压式评估。",
                "key_scenes": [],
            },
        )()

        roles = session._pick_segment_roles("procedure", 3, outline, [])

        self.assertLessEqual(len(roles), 4)
        self.assertEqual(roles[0], "hook")
        self.assertEqual(roles[-1], "ending_hook")
        self.assertNotIn("aftertaste", roles)

    def test_segment_writer_context_only_exposes_minimal_packet(self) -> None:
        session = NovelSession()
        runtime_packet = {
            "chapter_number": 3,
            "chapter_title": "面试",
            "chapter_mission": "接受评估",
            "chapter_boundary": "评估员说：去三楼报到吧",
            "draft_mode": "split_halves",
            "primary_conflict": "系统也在看他。",
            "deep_contradiction": "被录用不等于被信任。",
            "bridge_contract": {"authoritative_previous_hook": "上章钩子", "must_answer": ["上章钩子"], "entry_action": "被带进录用司"},
            "ending_hook": "评估员说：去三楼报到吧",
            "stage_contract": {"protagonist_form": "observer"},
            "required_details": [{"detail_key": "d1", "content": "录用司门口"}],
            "voice_anchor": {"pov_voice": {"name": "席德", "speech_pattern": "短句"}} ,
            "scene_obligations": ["should disappear"],
            "chapter_shape": {"foo": "bar"},
            "dialogue_intents": [{"foo": "bar"}],
        }
        segment_packet = {
            "segment_index": 1,
            "segment_count": 4,
            "segment": {"segment_id": "seg_01", "segment_role": "hook"},
            "style_card": {"style_slot": "cool_narration"},
            "segment_details": [{"detail_key": "d1", "content": "录用司门口"}],
            "detail_ledger_summary": {"max_new_details_per_segment": 2},
            "bridge_contract": runtime_packet["bridge_contract"],
            "voice_anchor": runtime_packet["voice_anchor"],
            "previous_segment_ending": "",
        }

        payload = asyncio.run(session._build_segment_writer_context(3, runtime_packet, segment_packet))

        self.assertIn('"required_details"', payload)
        self.assertIn('"chapter_boundary"', payload)
        self.assertNotIn('"scene_obligations"', payload)
        self.assertNotIn('"chapter_shape"', payload)
        self.assertNotIn('"dialogue_intents"', payload)
        self.assertNotIn('"voice_bible"', payload)

    def test_split_halves_groups_segments_into_two_passes(self) -> None:
        session = NovelSession()
        groups = session._build_draft_groups(
            [
                {"segment_id": "seg_01"},
                {"segment_id": "seg_02"},
                {"segment_id": "seg_03"},
                {"segment_id": "seg_04"},
                {"segment_id": "seg_05"},
            ],
            "split_halves",
        )

        self.assertEqual(groups, [[1, 2], [3, 4, 5]])

    def test_rebuild_briefs_recompiles_shape_before_building_brief(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            novel_dir = Path(temp_dir) / "data" / "novels" / "demo"
            briefs_dir = novel_dir / "briefs"
            briefs_dir.mkdir(parents=True)

            shape_path = briefs_dir / "ch_001.shape.json"
            shape_path.write_text(
                json.dumps(
                    {
                        "chapter_number": 1,
                        "segment_plan": [
                            {"segment_id": "seg_01", "segment_role": "hook", "target_words": 1000},
                            {"segment_id": "seg_02", "segment_role": "observation", "target_words": 1000},
                            {"segment_id": "seg_03", "segment_role": "ending_hook", "target_words": 880},
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            director = DirectorMode()
            director._initialized = True
            director._novel_id = "demo"
            director._novel_dir = novel_dir
            director._outline = {"chapters": [{"chapter_number": 1, "title": "Chapter 1"}]}
            director._session = _FakeSession(shape_path)

            async def _fake_compile_runtime_brief(chapter_num: int) -> dict:
                return {"success": True, "chapter": chapter_num, "error": ""}

            def _fake_build_brief_payload(chapter_num: int) -> dict:
                shape = director._load_chapter_shape(chapter_num) or {}
                ending_segment = (shape.get("segment_plan") or [{}])[-1]
                return {
                    "chapter_number": chapter_num,
                    "title": "Chapter 1",
                    "ending_target_words": ending_segment.get("target_words"),
                }

            director.compile_runtime_brief = _fake_compile_runtime_brief  # type: ignore[method-assign]
            director._build_brief_payload = _fake_build_brief_payload  # type: ignore[method-assign]

            result = asyncio.run(director.rebuild_briefs(1, 1))

            self.assertTrue(result["success"])
            self.assertEqual(director._session.compile_calls, [1])
            saved_brief = json.loads((briefs_dir / "ch_001.brief.json").read_text(encoding="utf-8-sig"))
            self.assertEqual(saved_brief["ending_target_words"], 220)

    def test_stage_contract_keeps_hard_stop_fields(self) -> None:
        session = NovelSession()
        session._ensure_director_profile = lambda: {  # type: ignore[method-assign]
            "stage_contracts": {
                "default": {
                    "protagonist_form": "unspecified",
                    "allowed_spaces": [],
                    "forbidden_spaces": [],
                    "allowed_interactions": [],
                    "forbidden_actions": [],
                    "allowed_institutions": [],
                    "forbidden_institutions": [],
                    "reveal_blacklist": [],
                    "forbidden_terms": [],
                },
                "chapter_overrides": {
                    "1": {
                        "hard_stop_at_outline_hook": True,
                        "hard_stop_cues": ["文明树亮了"],
                    }
                },
            }
        }

        contract = session._get_stage_contract(1)

        self.assertTrue(contract.get("hard_stop_at_outline_hook"))
        self.assertEqual(contract.get("hard_stop_cues"), ["文明树亮了"])

    def test_write_scene_only_clamps_last_segment_to_outline_hook(self) -> None:
        class _WriterResult:
            def __init__(self, content: str) -> None:
                self.success = True
                self.content = content
                self.token_usage = {}
                self.cost = 0
                self.error = ""

        class _FakeWriter:
            def __init__(self) -> None:
                self.calls = 0

            async def process(self, _input):
                self.calls += 1
                if self.calls == 1:
                    return _WriterResult(
                        "席德盯着幕布，听见台下的声音都远了。然后幕布上的文明树亮了起来。"
                        "他还想再看清一点，可黑暗已经压了下来。"
                    )
                return _WriterResult(
                    "席德看见幕布上的文明树亮了起来。手里的激光笔滚了下去。"
                )

        session = NovelSession()
        session._initialized = True
        session._writer = _FakeWriter()
        session._storage = object()
        session._context = object()
        session._ensure_init = lambda: None  # type: ignore[method-assign]
        session._get_outline = lambda chapter: {"chapter_number": chapter, "title": "Chapter 1"}  # type: ignore[method-assign]
        async def _fake_readiness(chapter: int):
            return type("Result", (), {"success": True, "data": {"ready": True}, "content": "", "error": ""})()
        session.get_generation_readiness = _fake_readiness  # type: ignore[method-assign]

        runtime_packet = {
            "ending_hook": "意识熄灭前，投影幕布上的文明树亮了起来。",
            "stage_contract": {
                "hard_stop_at_outline_hook": True,
                "hard_stop_cues": ["文明树亮了起来", "投影幕布上的文明树"],
                "forbidden_spaces": [],
                "forbidden_actions": [],
                "forbidden_institutions": [],
                "reveal_blacklist": [],
                "forbidden_terms": [],
            },
            "segment_plan": [
                {"segment_id": "seg_01", "segment_role": "hook", "target_words": 1000},
                {"segment_id": "seg_02", "segment_role": "observation", "target_words": 1000},
                {"segment_id": "seg_03", "segment_role": "ending_hook", "target_words": 260},
            ],
        }
        segment_packet = {
            "segment": runtime_packet["segment_plan"][2],
            "segment_index": 3,
            "segment_count": 3,
            "stage_contract": runtime_packet["stage_contract"],
            "ending_hook": runtime_packet["ending_hook"],
        }

        session._load_runtime_packet = lambda _chapter: runtime_packet  # type: ignore[method-assign]
        session._build_segment_packet = lambda chapter, runtime, idx, prev_segment_ending="", extra_notes="": segment_packet  # type: ignore[method-assign]
        session._build_segment_writer_context = lambda chapter, runtime, segment: asyncio.sleep(0, result="ctx")  # type: ignore[method-assign]
        session._build_segment_instruction = lambda segment: "inst"  # type: ignore[method-assign]

        result = asyncio.run(session.write_scene_only(1, 3, runtime_packet=runtime_packet))

        self.assertTrue(result.success)
        self.assertTrue(result.content.strip().endswith("意识熄灭前，投影幕布上的文明树亮了起来。"))

    def test_warning_only_consistency_does_not_block_hard_gate(self) -> None:
        session = NovelSession()
        check_data = {
            "passed": False,
            "issues": [
                {"severity": "warning", "description": "字数偏薄"},
                {"severity": "warning", "description": "检测到比喻密度偏高"},
            ],
        }

        self.assertFalse(session._consistency_has_blocking_issues(check_data))

    def test_write_scene_only_falls_back_to_exact_outline_hook_when_last_segment_misses_it(self) -> None:
        class _WriterResult:
            def __init__(self, content: str) -> None:
                self.success = True
                self.content = content
                self.token_usage = {}
                self.cost = 0
                self.error = ""

        class _FakeWriter:
            def __init__(self) -> None:
                self.calls = 0

            async def process(self, _input):
                self.calls += 1
                if self.calls == 1:
                    return _WriterResult("席德往前倒下去，舞台灯一下暗了。")
                return _WriterResult("他听见掌声，什么都看不见了。")

        session = NovelSession()
        session._initialized = True
        session._writer = _FakeWriter()
        session._storage = object()
        session._context = object()
        session._ensure_init = lambda: None  # type: ignore[method-assign]
        session._get_outline = lambda chapter: {"chapter_number": chapter, "title": "Chapter 1"}  # type: ignore[method-assign]

        async def _fake_readiness(chapter: int):
            return type("Result", (), {"success": True, "data": {"ready": True}, "content": "", "error": ""})()

        session.get_generation_readiness = _fake_readiness  # type: ignore[method-assign]

        runtime_packet = {
            "ending_hook": "意识熄灭前，投影幕布上的文明树亮了起来。",
            "stage_contract": {
                "hard_stop_at_outline_hook": True,
                "hard_stop_cues": ["文明树亮了起来", "投影幕布上的文明树"],
                "forbidden_spaces": [],
                "forbidden_actions": [],
                "forbidden_institutions": [],
                "reveal_blacklist": [],
                "forbidden_terms": [],
            },
            "segment_plan": [
                {"segment_id": "seg_01", "segment_role": "hook", "target_words": 1000},
                {"segment_id": "seg_02", "segment_role": "observation", "target_words": 1000},
                {"segment_id": "seg_03", "segment_role": "ending_hook", "target_words": 260},
            ],
        }
        segment_packet = {
            "segment": runtime_packet["segment_plan"][2],
            "segment_index": 3,
            "segment_count": 3,
            "stage_contract": runtime_packet["stage_contract"],
            "ending_hook": runtime_packet["ending_hook"],
        }

        session._load_runtime_packet = lambda _chapter: runtime_packet  # type: ignore[method-assign]
        session._build_segment_packet = lambda chapter, runtime, idx, prev_segment_ending="", extra_notes="": segment_packet  # type: ignore[method-assign]

        async def fake_ctx(chapter, runtime, segment):
            return "ctx"

        session._build_segment_writer_context = fake_ctx  # type: ignore[method-assign]
        session._build_segment_instruction = lambda segment: "inst"  # type: ignore[method-assign]

        result = asyncio.run(session.write_scene_only(1, 3, runtime_packet=runtime_packet))

        self.assertTrue(result.success)
        self.assertEqual(result.content.strip(), "意识熄灭前，投影幕布上的文明树亮了起来。")

    def test_write_scene_only_rejects_non_final_segment_that_uses_outline_hook(self) -> None:
        class _WriterResult:
            def __init__(self, content: str) -> None:
                self.success = True
                self.content = content
                self.token_usage = {}
                self.cost = 0
                self.error = ""

        class _FakeWriter:
            async def process(self, _input):
                return _WriterResult(
                    "席德抬头看着投影幕布。意识熄灭前，投影幕布上的文明树亮了起来。可台下还在说话。"
                )

        session = NovelSession()
        session._initialized = True
        session._writer = _FakeWriter()
        session._storage = object()
        session._context = object()
        session._ensure_init = lambda: None  # type: ignore[method-assign]
        session._get_outline = lambda chapter: {"chapter_number": chapter, "title": "Chapter 1"}  # type: ignore[method-assign]

        async def _fake_readiness(chapter: int):
            return type("Result", (), {"success": True, "data": {"ready": True}, "content": "", "error": ""})()

        session.get_generation_readiness = _fake_readiness  # type: ignore[method-assign]

        runtime_packet = {
            "ending_hook": "意识熄灭前，投影幕布上的文明树亮了起来。",
            "stage_contract": {
                "hard_stop_at_outline_hook": True,
                "hard_stop_cues": ["文明树亮了起来", "投影幕布上的文明树"],
                "forbidden_spaces": [],
                "forbidden_actions": [],
                "forbidden_institutions": [],
                "reveal_blacklist": [],
                "forbidden_terms": [],
            },
            "segment_plan": [
                {"segment_id": "seg_01", "segment_role": "hook", "target_words": 1000},
                {"segment_id": "seg_02", "segment_role": "observation", "target_words": 1000},
                {"segment_id": "seg_03", "segment_role": "ending_hook", "target_words": 260},
            ],
        }
        segment_packet = {
            "segment": runtime_packet["segment_plan"][0],
            "segment_index": 1,
            "segment_count": 3,
            "stage_contract": runtime_packet["stage_contract"],
            "ending_hook": runtime_packet["ending_hook"],
        }

        session._load_runtime_packet = lambda _chapter: runtime_packet  # type: ignore[method-assign]
        session._build_segment_packet = lambda chapter, runtime, idx, prev_segment_ending="", extra_notes="": segment_packet  # type: ignore[method-assign]

        async def fake_ctx(chapter, runtime, segment):
            return "ctx"

        session._build_segment_writer_context = fake_ctx  # type: ignore[method-assign]
        session._build_segment_instruction = lambda segment: "inst"  # type: ignore[method-assign]

        result = asyncio.run(session.write_scene_only(1, 1, runtime_packet=runtime_packet))

        self.assertFalse(result.success)
        self.assertIn("__premature_ending_hook__", result.error)

    def test_warning_only_consistency_issue_does_not_infer_institution_hard_fail(self) -> None:
        session = NovelSession()
        codes = session._infer_hard_fail_codes(
            chapter_number=3,
            content="录用司里宣读了分配结果。",
            issues=[
                {
                    "severity": "warning",
                    "description": "神界机构名称出现未定义的扩展。",
                    "issue_type": "",
                }
            ],
            stage_contract={
                "reveal_blacklist": [],
                "forbidden_spaces": [],
                "forbidden_actions": [],
                "forbidden_institutions": [],
                "forbidden_terms": [],
            },
        )

        self.assertNotIn("institution_invention", codes)

    def test_consistency_high_severity_counts_as_blocking(self) -> None:
        session = NovelSession()
        check_data = {
            "passed": False,
            "issues": [
                {"severity": "high", "description": "章节内容严重不足，仅为骨架稿。"},
            ],
        }

        self.assertTrue(session._consistency_has_blocking_issues(check_data))

    def test_outline_boundary_fail_codes_detect_missing_exact_hook(self) -> None:
        session = NovelSession()
        runtime_packet = {
            "ending_hook": "意识熄灭前，投影幕布上的文明树亮了起来。",
            "stage_contract": {
                "hard_stop_at_outline_hook": True,
                "hard_stop_cues": ["文明树亮了起来"],
            },
        }

        codes = session._outline_boundary_fail_codes(
            "席德盯着幕布，只看到文明树亮了起来。然后他在白房间里睁开眼。",
            runtime_packet,
        )

        self.assertIn("outline_boundary_missing", codes)

    def test_clamp_to_outline_hook_trims_suffix_after_cue(self) -> None:
        session = NovelSession()
        runtime_packet = {
            "ending_hook": "意识熄灭前，投影幕布上的文明树亮了起来",
            "stage_contract": {
                "hard_stop_at_outline_hook": True,
                "hard_stop_cues": ["文明树亮了起来"],
            },
        }

        clamped = session._clamp_to_outline_hook(
            1,
            "前文。意识熄灭前，投影幕布上的文明树亮了起来。后文越界。",
            runtime_packet,
        )

        self.assertEqual(clamped, "前文。\n\n意识熄灭前，投影幕布上的文明树亮了起来")

    def test_infer_hard_fail_codes_ignores_forbidden_space_terms_without_structural_violation(self) -> None:
        session = NovelSession()

        codes = session._infer_hard_fail_codes(
            1,
            "席德盯着那排工位，没动。",
            issues=[],
            stage_contract={
                "forbidden_spaces": ["工位"],
                "forbidden_terms": ["观测者"],
                "forbidden_actions": [],
                "forbidden_institutions": [],
                "reveal_blacklist": [],
            },
        )

        self.assertEqual(codes, [])

    def test_infer_hard_fail_codes_ignores_forbidden_institution_terms_without_consistency_issue(self) -> None:
        session = NovelSession()

        codes = session._infer_hard_fail_codes(
            1,
            "门上写着中华文明局，席德只是看了一眼。",
            issues=[],
            stage_contract={
                "forbidden_spaces": [],
                "forbidden_terms": [],
                "forbidden_actions": [],
                "forbidden_institutions": ["中华文明局"],
                "reveal_blacklist": [],
            },
        )

        self.assertEqual(codes, [])

    def test_segment_hard_violations_ignores_forbidden_space_and_term_hits(self) -> None:
        session = NovelSession()
        hits = session._segment_hard_violations(
            {
                "segment": {"segment_id": "seg_02", "target_words": 1000},
                "segment_index": 2,
                "segment_count": 3,
                "stage_contract": {
                    "forbidden_spaces": ["工位"],
                    "forbidden_terms": ["客户端", "状态栏"],
                    "forbidden_actions": [],
                    "forbidden_institutions": [],
                    "reveal_blacklist": [],
                },
            },
            "他盯着客户端界面的状态栏，又看了一眼工位那边。",
        )

        self.assertEqual(hits, [])

    def test_segment_hard_violations_ignore_forbidden_institution_terms(self) -> None:
        session = NovelSession()
        generic_hits = session._segment_hard_violations(
            {
                "segment": {"segment_id": "seg_02", "target_words": 1000},
                "segment_index": 2,
                "segment_count": 3,
                "stage_contract": {
                    "forbidden_actions": [],
                    "forbidden_institutions": ["工位", "中华文明局"],
                    "reveal_blacklist": [],
                },
            },
            "他扶着工位边缘站稳了。",
        )
        institution_hits = session._segment_hard_violations(
            {
                "segment": {"segment_id": "seg_02", "target_words": 1000},
                "segment_index": 2,
                "segment_count": 3,
                "stage_contract": {
                    "forbidden_actions": [],
                    "forbidden_institutions": ["工位", "中华文明局"],
                    "reveal_blacklist": [],
                },
            },
            "门上写着中华文明局。",
        )

        self.assertEqual(generic_hits, [])
        self.assertEqual(institution_hits, [])

    def test_segment_hard_violations_flag_final_ending_segment_for_length_overrun(self) -> None:
        session = NovelSession()
        hits = session._segment_hard_violations(
            {
                "segment": {"segment_id": "seg_03", "target_words": 260},
                "segment_index": 3,
                "segment_count": 3,
                "ending_hook": "意识熄灭前，投影幕布上的文明树亮了起来。",
                "stage_contract": {
                    "forbidden_actions": [],
                    "reveal_blacklist": [],
                    "hard_stop_at_outline_hook": True,
                    "hard_stop_cues": ["文明树亮了起来"],
                },
            },
            ("他还在台上说话。" * 120) + "意识熄灭前，投影幕布上的文明树亮了起来。",
        )

        self.assertIn("__segment_length_overrun__", hits)

    def test_segment_hard_violations_flag_non_final_length_overrun(self) -> None:
        session = NovelSession()
        hits = session._segment_hard_violations(
            {
                "segment": {"segment_id": "seg_01", "target_words": 1000},
                "segment_index": 1,
                "segment_count": 3,
                "stage_contract": {
                    "forbidden_actions": [],
                    "reveal_blacklist": [],
                },
            },
            "他还在讲。" * 400,
        )

        self.assertIn("__segment_length_overrun__", hits)

    def test_segment_hard_violations_flag_premature_ending_hook_on_non_final_segment(self) -> None:
        session = NovelSession()
        hits = session._segment_hard_violations(
            {
                "draft_mode": "single_pass",
                "segment": {"segment_id": "seg_01", "target_words": 1000},
                "segment_index": 1,
                "segment_count": 3,
                "ending_hook": "意识熄灭前，投影幕布上的文明树亮了起来",
                "stage_contract": {
                    "forbidden_actions": [],
                    "reveal_blacklist": [],
                },
            },
            "席德刚抬头，就看见意识熄灭前，投影幕布上的文明树亮了起来。",
        )

        self.assertIn("__premature_ending_hook__", hits)

    def test_segment_hard_violations_flag_premature_boundary_cue_on_non_final_segment(self) -> None:
        session = NovelSession()
        hits = session._segment_hard_violations(
            {
                "draft_mode": "single_pass",
                "segment": {"segment_id": "seg_01", "target_words": 1000},
                "segment_index": 1,
                "segment_count": 3,
                "ending_hook": "意识熄灭前，投影幕布上的文明树亮了起来",
                "stage_contract": {
                    "forbidden_actions": [],
                    "reveal_blacklist": [],
                    "hard_stop_cues": ["文明树亮了起来", "投影幕布上的文明树"],
                },
            },
            "他看见投影幕布上的文明树开始亮了起来，但还没到本章结尾。",
        )

        self.assertIn("__premature_boundary_cue__", hits)

    def test_segment_max_tokens_scales_with_target_words(self) -> None:
        session = NovelSession()
        limit = session._segment_max_tokens(
            {
                "segment": {"segment_role": "hook", "target_words": 1470},
            }
        )
        self.assertEqual(limit, 2352)

    def test_segment_max_tokens_keeps_ending_hook_tight(self) -> None:
        session = NovelSession()
        limit = session._segment_max_tokens(
            {
                "segment": {"segment_role": "ending_hook", "target_words": 260},
            }
        )
        self.assertEqual(limit, 420)

    def test_build_segment_instruction_avoids_managerial_dump(self) -> None:
        session = NovelSession()
        instruction = session._build_segment_instruction(
            {
                "chapter_number": 1,
                "segment_index": 1,
                "segment_count": 3,
                "segment": {
                    "segment_id": "seg_01",
                    "segment_role": "hook",
                    "segment_goal": "把死亡的压力推起来。",
                    "conflict_payload": "他还在讲PPT，但身体已经出问题。",
                    "target_words": 980,
                },
                "style_card": {
                    "style_slot": "cool_narration",
                    "tone": "cool",
                    "goals": ["冷静", "短句"],
                    "preferred_moves": ["动作承托"],
                    "forbidden_moves": ["长篇解释"],
                    "hard_limits": {"max_emdash_pairs": 1},
                },
                "detail_ledger_summary": {
                    "max_new_details_per_segment": 2,
                    "max_new_named_nouns_per_segment": 1,
                },
                "stage_contract": {
                    "allowed_spaces": ["宴会厅"],
                    "forbidden_spaces": ["白房间"],
                },
                "segment_details": [{"detail_key": "d1", "content": "演示屏幕", "source": "outline"}],
            }
        )

        self.assertNotIn("style_goals", instruction)
        self.assertNotIn("preferred_moves", instruction)
        self.assertNotIn("forbidden_moves", instruction)
        self.assertNotIn("stage_contract=", instruction)
        self.assertLess(len(instruction), 900)

    def test_build_segment_instruction_final_segment_bans_simile_and_emdash(self) -> None:
        session = NovelSession()
        instruction = session._build_segment_instruction(
            {
                "chapter_number": 1,
                "segment_index": 3,
                "segment_count": 3,
                "segment": {
                    "segment_id": "seg_03",
                    "segment_role": "ending_hook",
                    "segment_goal": "收在文明树亮起。",
                    "conflict_payload": "死亡在发生，但不能滑进下章。",
                    "target_words": 260,
                },
                "style_card": {
                    "style_slot": "aftertaste",
                    "tone": "restrained",
                },
                "detail_ledger_summary": {
                    "max_new_details_per_segment": 2,
                    "max_new_named_nouns_per_segment": 1,
                },
                "stage_contract": {
                    "hard_stop_at_outline_hook": True,
                    "hard_stop_cues": ["文明树亮了起来"],
                },
                "ending_hook": "意识熄灭前，投影幕布上的文明树亮了起来",
                "segment_details": [],
            }
        )

        self.assertIn("不要用比喻", instruction)
        self.assertIn("不要用破折号", instruction)
        self.assertIn("不要排比", instruction)

    def test_build_segment_instruction_non_final_segment_mentions_boundary_cues(self) -> None:
        session = NovelSession()
        instruction = session._build_segment_instruction(
            {
                "chapter_number": 1,
                "segment_index": 1,
                "segment_count": 3,
                "segment": {
                    "segment_id": "seg_01",
                    "segment_role": "hook",
                    "segment_goal": "先立住宴会厅和身体异常。",
                    "conflict_payload": "年会演示，手发麻。",
                    "target_words": 1470,
                },
                "style_card": {
                    "style_slot": "cool_narration",
                    "tone": "cool",
                },
                "detail_ledger_summary": {
                    "max_new_details_per_segment": 2,
                    "max_new_named_nouns_per_segment": 1,
                },
                "stage_contract": {
                    "hard_stop_at_outline_hook": True,
                    "hard_stop_cues": ["文明树亮了起来", "文明树的光"],
                },
                "segment_details": [],
            }
        )

        self.assertIn("本段还没到章末状态", instruction)
        self.assertIn("文明树亮了起来", instruction)

    def test_audit_humanness_flags_contrast_formula_overuse(self) -> None:
        session = NovelSession()
        audit = session._audit_humanness(
            "他不是紧张，而是在硬撑。\n\n"
            "这不是疼，而是麻。\n\n"
            "这不是黑，而是边缘在收。",
            1,
        )

        finding = next((item for item in audit["findings"] if item.get("name") == "contrast_formula_overuse"), None)
        self.assertIsNotNone(finding)
        self.assertEqual(finding.get("count"), 3)

    def test_build_humanness_cleanup_instructions_targets_dashes_and_metaphors(self) -> None:
        session = NovelSession()
        instructions = session._build_humanness_cleanup_instructions(
            {
                "flagged": True,
                "findings": [
                    {"name": "emdash_overuse", "count": 9},
                    {"name": "metaphor_overuse", "count": 14},
                    {"name": "contrast_formula_overuse", "count": 4},
                ],
            }
        )

        self.assertIn("AI", instructions)
        self.assertIn("5%", instructions)
        self.assertIn("X", instructions)
        self.assertIn("Y", instructions)
        self.assertGreater(len(instructions.splitlines()), 6)

    def test_writer_prompt_does_not_repeat_contrast_formula(self) -> None:
        prompt_path = Path("config/prompts/writer_wenming_zhilun_001.txt")
        content = prompt_path.read_text(encoding="utf-8")

        self.assertNotIn("不是……而是……", content)
        self.assertLessEqual(content.count("不是"), 3)

    def test_build_required_detail_list_deduplicates_content_echoes(self) -> None:
        session = NovelSession()
        detail_ledger = {
            "must_use_details": [
                {"detail_key": "summary_1", "content": "席德在公司年会的宴会厅演示《文明之轮》"},
                {"detail_key": "entry_action", "content": "席德在公司年会的宴会厅演示《文明之轮》"},
            ],
            "allowed_details": [
                {"detail_key": "chapter_mission", "content": "席德在公司年会的宴会厅演示《文明之轮》"},
                {"detail_key": "summary_2", "content": "手发麻、视野开始收边"},
            ],
        }

        details = session._build_required_detail_list(detail_ledger)

        self.assertEqual(len(details), 2)
        self.assertEqual(
            [item["content"] for item in details],
            [
                "席德在公司年会的宴会厅演示《文明之轮》",
                "手发麻、视野开始收边",
            ],
        )

    def test_compile_chapter_shape_payload_keeps_compact_chapter_above_three_thousand_words(self) -> None:
        session = NovelSession()
        session._novel_id = "demo"
        session._storage = SimpleNamespace(
            load_summary=lambda *args, **kwargs: {},
            save_chapter_shape=lambda *args, **kwargs: None,
        )
        outline = type(
            "Outline",
            (),
            {
                "title": "最后一局",
                "summary": "席德在公司年会上演示，死亡突然压过来。",
                "key_scenes": ["宴会厅演示"],
                "involved_characters": ["席德"],
                "cliffhanger": "意识熄灭前，投影幕布上的文明树亮了起来。",
            },
        )()
        session._get_outline = lambda chapter: outline  # type: ignore[method-assign]
        session._load_brief_payload = lambda chapter: {  # type: ignore[method-assign]
            "target_word_count": 3200,
            "density_requirements": {"target_word_count": 3200},
        }
        session._get_reveal_rule = lambda chapter: {  # type: ignore[method-assign]
            "forbidden_reveals": [],
        }
        session._infer_chapter_type = lambda chapter, outline: "wonder_contact"  # type: ignore[method-assign]
        session._get_stage_contract = lambda chapter: {  # type: ignore[method-assign]
            "hard_stop_at_outline_hook": True,
            "hard_stop_cues": ["文明树亮了起来"],
        }
        session._recent_shape_signatures = lambda chapter: []  # type: ignore[method-assign]
        session._pick_segment_roles = lambda chapter_type, chapter_number, outline, recent: [  # type: ignore[method-assign]
            "hook",
            "observation",
            "ending_hook",
        ]
        session._build_bridge_interface = lambda chapter, outline, previous_summary, previous_ending: {  # type: ignore[method-assign]
            "previous_state": "年会现场",
            "must_answer_in_first_segment": [],
            "entry_action": "席德在台上演示",
            "opening_question": "",
        }
        session._build_detail_ledger = lambda chapter, outline, reveal_rule, bridge_interface, roles: {  # type: ignore[method-assign]
            "must_use_details": [],
            "allowed_details": [],
            "forbidden_details": [],
            "segment_details": {f"seg_{idx:02d}": [] for idx, _ in enumerate(roles, start=1)},
            "max_new_details_per_segment": 2,
            "max_new_named_nouns_per_segment": 1,
        }
        session._ensure_director_profile = lambda: {  # type: ignore[method-assign]
            "segment_style_cards": session._default_segment_style_cards(),
        }

        payload = session._compile_chapter_shape_payload(1)

        total = sum(int(item.get("target_words") or 0) for item in payload["segment_plan"])
        self.assertGreaterEqual(total, 3000)
        self.assertLessEqual(total, 4000)

    def test_build_detail_ledger_splits_summary_and_feeds_ending_hook_segment(self) -> None:
        session = NovelSession()
        session._ensure_director_profile = lambda: {}  # type: ignore[method-assign]
        outline = type(
            "Outline",
            (),
            {
                "title": "最后一局",
                "summary": (
                    "席德在公司年会的宴会厅演示《文明之轮》，手发麻、视野开始收边。"
                    "台下出现一个他认不出来的 VP，用席德自己生造的参数名词接话。"
                    "席德意识到这人不对劲的时候，已经撑不住了。"
                    "意识熄灭前，投影幕布上的文明树亮了起来。"
                ),
                "cliffhanger": "意识熄灭前，投影幕布上的文明树亮了起来。",
                "key_scenes": [],
            },
        )()
        reveal_rule = {
            "chapter_mission": "席德在台上撑到最后",
            "deep_contradiction": "有人比他更早知道这一刻",
            "forbidden_reveals": [],
        }
        bridge_interface = {"entry_action": "席德在公司年会的宴会厅演示《文明之轮》"}
        ledger = session._build_detail_ledger(
            1,
            outline,
            reveal_rule,
            bridge_interface,
            ["hook", "ending_hook"],
        )

        must_use = ledger["must_use_details"]
        allowed = ledger["allowed_details"]
        ending_segment = ledger["segment_details"]["seg_02"]

        self.assertEqual(must_use[0]["content"], "席德在公司年会的宴会厅演示《文明之轮》，手发麻、视野开始收边")
        self.assertIn("台下出现一个他认不出来的 VP", must_use[1]["content"])
        self.assertTrue(any(item["detail_key"] == "outline_cliffhanger" for item in allowed))
        self.assertEqual(ending_segment[0]["detail_key"], "outline_cliffhanger")

    def test_skills_core_keeps_only_one_active_segment_writer_definition(self) -> None:
        source = Path(r"C:\docker\novelagent\src\skills_core.py").read_text(encoding="utf-8", errors="replace")
        self.assertEqual(source.count("async def write_scene_only("), 1)
        self.assertEqual(source.count("async def write_by_scenes("), 1)

    def test_run_post_draft_pipeline_rejects_without_marking_summary_trusted(self) -> None:
        session = NovelSession()
        session._novel_id = "demo"

        saved_status: dict[str, object] = {}
        saved_chapter_calls: list[tuple] = []
        rejected_attempts: list[dict[str, object]] = []

        storage = SimpleNamespace(
            load_runtime_brief=lambda novel_id, chapter_id: {
                "segment_plan": [{"segment_id": "seg_01"}],
                "stage_contract": {
                    "hard_stop_at_outline_hook": True,
                    "hard_stop_cues": ["文明树亮了起来"],
                    "reveal_blacklist": [],
                    "forbidden_spaces": [],
                    "forbidden_actions": [],
                    "forbidden_institutions": [],
                    "forbidden_terms": [],
                },
                "ending_hook": "意识熄灭前，投影幕布上的文明树亮了起来。",
            },
            save_rejected_attempt=lambda novel_id, chapter_id, payload: rejected_attempts.append(payload) or Path("reviews/rejected/ch_001.attempt.json"),
            save_chapter_status=lambda novel_id, chapter_id, payload: saved_status.update(payload),
            save_chapter=lambda *args, **kwargs: saved_chapter_calls.append((args, kwargs)),
            load_chapter=lambda novel_id, chapter_id: (None, None),
        )
        session._storage = storage
        session._config = SimpleNamespace(
            get_writing_mode=lambda: "quality",
            get_writing_mode_config=lambda: {"skip_polish": True},
        )
        session._risk = object()
        session._get_director_constraints = lambda: {  # type: ignore[method-assign]
            "preserve_segment_boundaries": True,
            "postprocess_mode": "audit_only",
        }
        async def fake_check(chapter_number: int, content: str):
            return SimpleNamespace(success=True, data={"passed": True, "issues": []}, content="", error="")
        session._check_consistency_on_content = fake_check  # type: ignore[method-assign]
        session._get_stage_contract = lambda chapter: {  # type: ignore[method-assign]
            "hard_stop_at_outline_hook": True,
            "hard_stop_cues": ["文明树亮了起来"],
            "reveal_blacklist": [],
            "forbidden_spaces": [],
            "forbidden_actions": [],
            "forbidden_institutions": [],
            "forbidden_terms": [],
        }

        result = asyncio.run(
            session._run_post_draft_pipeline(
                1,
                "席德在台上倒下，黑暗压下来。",
            )
        )

        self.assertFalse(result.success)
        self.assertEqual(saved_status.get("status"), "rejected")
        self.assertFalse(saved_status.get("trusted_summary"))
        self.assertEqual(len(saved_chapter_calls), 0)
        self.assertEqual(len(rejected_attempts), 1)

    def test_run_post_draft_pipeline_rechecks_consistency_on_final_clamped_content(self) -> None:
        session = NovelSession()
        session._novel_id = "demo"

        saved_status: dict[str, object] = {}
        saved_chapter_calls: list[tuple] = []
        stored_content = {"value": ""}

        def save_chapter(novel_id, chapter_id, content, meta):
            stored_content["value"] = content
            saved_chapter_calls.append((novel_id, chapter_id, content, meta))

        storage = SimpleNamespace(
            load_runtime_brief=lambda novel_id, chapter_id: {
                "stage_contract": {
                    "hard_stop_at_outline_hook": True,
                    "hard_stop_cues": ["文明树亮了起来"],
                    "forbidden_spaces": [],
                    "forbidden_actions": [],
                    "forbidden_institutions": [],
                    "forbidden_terms": [],
                    "reveal_blacklist": [],
                },
                "ending_hook": "意识熄灭前，投影幕布上的文明树亮了起来",
            },
            save_rejected_attempt=lambda *args, **kwargs: Path("reviews/rejected/ch_001.attempt.json"),
            save_chapter_status=lambda novel_id, chapter_id, payload: saved_status.update(payload),
            save_chapter=save_chapter,
            load_chapter=lambda novel_id, chapter_id: (stored_content["value"], {}),
        )
        session._storage = storage
        session._config = SimpleNamespace(
            get_writing_mode=lambda: "quality",
            get_writing_mode_config=lambda: {"skip_polish": True},
        )
        session._risk = SimpleNamespace(process=lambda *_args, **_kwargs: None)
        session._get_director_constraints = lambda: {  # type: ignore[method-assign]
            "preserve_segment_boundaries": True,
            "postprocess_mode": "audit_only",
            "allow_consistency_rewrite": False,
            "disable_disruptor_reflow": True,
        }
        session._sanitize_saved_chapter = lambda chapter_number: {"changed": False, "removed_markers": []}  # type: ignore[method-assign]
        session._audit_reveal = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_economy = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_depth = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_voice = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_humanness = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_style_canon = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._enforce_ai_trace_cleanup = lambda chapter_number: asyncio.sleep(0, result={"ran": False, "flagged": False, "finding_count": 0, "findings": []})  # type: ignore[method-assign]
        session._enforce_density_requirements = lambda chapter_number, brief_path=None: asyncio.sleep(0, result={"ran": False, "flagged": False, "findings": []})  # type: ignore[method-assign]

        async def fake_risk(chapter_number: int):
            return SimpleNamespace(success=True, data={})

        async def fake_update_memory(chapter_number: int):
            return None

        checks: list[str] = []

        async def fake_check(chapter_number: int, content: str):
            checks.append(content)
            if content.endswith("意识熄灭前，投影幕布上的文明树亮了起来"):
                return SimpleNamespace(success=True, data={"passed": True, "issues": []}, content="", error="")
            return SimpleNamespace(
                success=True,
                data={
                    "passed": False,
                    "issues": [
                        {"severity": "warning", "description": "章节结尾严重偏离大纲和世界观边界。"},
                    ],
                },
                content="",
                error="",
            )

        session.assess_risk = fake_risk  # type: ignore[method-assign]
        session.update_memory = fake_update_memory  # type: ignore[method-assign]
        session._check_consistency_on_content = fake_check  # type: ignore[method-assign]

        result = asyncio.run(
            session._run_post_draft_pipeline(
                1,
                "前文。意识熄灭前，投影幕布上的文明树亮了起来。后文越界。",
            )
        )

        self.assertTrue(result.success)
        self.assertGreaterEqual(len(checks), 2)
        self.assertEqual(checks[-1], "前文。\n\n意识熄灭前，投影幕布上的文明树亮了起来")
        self.assertTrue(result.data["consistency"]["passed"])
        self.assertTrue(saved_status["consistency"]["passed"])
        self.assertEqual(stored_content["value"], "前文。\n\n意识熄灭前，投影幕布上的文明树亮了起来")

    def test_run_post_draft_pipeline_rejects_blocking_final_consistency(self) -> None:
        session = NovelSession()
        session._novel_id = "demo"

        saved_status: dict[str, object] = {}
        saved_chapter_calls: list[tuple] = []
        rejected_attempts: list[dict[str, object]] = []

        storage = SimpleNamespace(
            load_runtime_brief=lambda novel_id, chapter_id: {
                "stage_contract": {
                    "hard_stop_at_outline_hook": False,
                    "hard_stop_cues": [],
                    "forbidden_spaces": [],
                    "forbidden_actions": [],
                    "forbidden_institutions": [],
                    "forbidden_terms": [],
                    "reveal_blacklist": [],
                },
                "ending_hook": "",
            },
            save_rejected_attempt=lambda novel_id, chapter_id, payload: rejected_attempts.append(payload) or Path("reviews/rejected/ch_001.attempt.json"),
            save_chapter_status=lambda novel_id, chapter_id, payload: saved_status.update(payload),
            save_chapter=lambda *args, **kwargs: saved_chapter_calls.append((args, kwargs)),
            load_chapter=lambda novel_id, chapter_id: (None, None),
        )
        session._storage = storage
        session._config = SimpleNamespace(
            get_writing_mode=lambda: "quality",
            get_writing_mode_config=lambda: {"skip_polish": True},
        )
        session._risk = SimpleNamespace(process=lambda *_args, **_kwargs: None)
        session._get_director_constraints = lambda: {  # type: ignore[method-assign]
            "preserve_segment_boundaries": True,
            "postprocess_mode": "audit_only",
            "allow_consistency_rewrite": False,
            "disable_disruptor_reflow": True,
        }
        session._sanitize_saved_chapter = lambda chapter_number: {"changed": False, "removed_markers": []}  # type: ignore[method-assign]
        session._audit_reveal = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_economy = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_depth = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_voice = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_humanness = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_style_canon = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._enforce_ai_trace_cleanup = lambda chapter_number: asyncio.sleep(0, result={"ran": False, "flagged": False, "finding_count": 0, "findings": []})  # type: ignore[method-assign]
        session._enforce_density_requirements = lambda chapter_number, brief_path=None: asyncio.sleep(0, result={"ran": False, "flagged": False, "findings": []})  # type: ignore[method-assign]
        session.update_memory = lambda chapter_number: asyncio.sleep(0, result=None)  # type: ignore[method-assign]
        session.assess_risk = lambda chapter_number: asyncio.sleep(0, result=SimpleNamespace(success=True, data={}, content="", error=""))  # type: ignore[method-assign]

        async def fake_check(chapter_number: int, content: str):
            return SimpleNamespace(
                success=True,
                data={
                    "passed": False,
                    "issues": [
                        {"severity": "high", "description": "chapter still overruns outline boundary"},
                    ],
                },
                content="",
                error="",
            )

        session._check_consistency_on_content = fake_check  # type: ignore[method-assign]

        result = asyncio.run(
            session._run_post_draft_pipeline(
                1,
                "正文还带着越界尾巴。",
            )
        )

        self.assertFalse(result.success)
        self.assertEqual(saved_status.get("status"), "rejected")
        self.assertFalse(saved_status.get("trusted_summary"))
        self.assertEqual(len(saved_chapter_calls), 0)
        self.assertEqual(len(rejected_attempts), 1)

    def test_run_post_draft_pipeline_applies_selective_humanness_cleanup_in_audit_only_mode(self) -> None:
        session = NovelSession()
        session._novel_id = "demo"

        stored_content = {"value": ""}
        polish_calls: list[str] = []

        def save_chapter(novel_id: str, chapter_id: str, content: str, meta: dict) -> None:
            stored_content["value"] = content

        storage = SimpleNamespace(
            load_runtime_brief=lambda novel_id, chapter_id: {
                "segment_plan": [{"segment_id": "seg_01"}],
                "stage_contract": {
                    "hard_stop_at_outline_hook": True,
                    "hard_stop_cues": ["????????????????????"],
                    "forbidden_spaces": [],
                    "forbidden_actions": [],
                    "forbidden_institutions": [],
                    "forbidden_terms": [],
                    "reveal_blacklist": [],
                },
                "ending_hook": "????????????????????",
            },
            save_rejected_attempt=lambda *args, **kwargs: Path("reviews/rejected/ch_001.attempt.json"),
            save_chapter_status=lambda novel_id, chapter_id, payload: None,
            save_chapter=save_chapter,
            load_chapter=lambda novel_id, chapter_id: (stored_content["value"], {}),
        )
        session._storage = storage
        session._config = SimpleNamespace(
            get_writing_mode=lambda: "quality",
            get_writing_mode_config=lambda: {"skip_polish": True},
        )
        session._get_director_constraints = lambda: {  # type: ignore[method-assign]
            "preserve_segment_boundaries": True,
            "postprocess_mode": "audit_only",
        }
        session._sanitize_saved_chapter = lambda chapter_number: {"changed": False, "removed_markers": []}  # type: ignore[method-assign]
        session._audit_reveal = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_economy = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_depth = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_voice = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._audit_style_canon = lambda content, chapter_number: {"flagged": False, "findings": []}  # type: ignore[method-assign]
        session._enforce_ai_trace_cleanup = lambda chapter_number: asyncio.sleep(0, result={"ran": False, "flagged": False, "finding_count": 0, "findings": []})  # type: ignore[method-assign]
        session._enforce_density_requirements = lambda chapter_number, brief_path=None: asyncio.sleep(0, result={"ran": False, "flagged": False, "findings": []})  # type: ignore[method-assign]
        session._infer_hard_fail_codes = lambda *args, **kwargs: []  # type: ignore[method-assign]
        session.update_memory = lambda chapter_number: asyncio.sleep(0, result=None)  # type: ignore[method-assign]

        async def fake_check(chapter_number: int, content: str):
            return SimpleNamespace(success=True, data={"passed": True, "issues": []}, content="", error="")

        async def fake_risk(chapter_number: int):
            return SimpleNamespace(success=True, data={}, content="", error="")

        def fake_audit_humanness(content: str, chapter_number: int):
            if "BADTRACE" in content:
                return {
                    "flagged": True,
                    "findings": [
                        {"name": "emdash_overuse", "count": 8},
                        {"name": "metaphor_overuse", "count": 12},
                    ],
                }
            return {"flagged": False, "findings": []}

        async def fake_polish(chapter_number: int, instructions: str = ""):
            polish_calls.append(instructions)
            stored_content["value"] = "clean body\n\n????????????????????"
            return SimpleNamespace(success=True, content=stored_content["value"], data={}, error="")

        session._check_consistency_on_content = fake_check  # type: ignore[method-assign]
        session.assess_risk = fake_risk  # type: ignore[method-assign]
        session._audit_humanness = fake_audit_humanness  # type: ignore[method-assign]
        session.polish_chapter = fake_polish  # type: ignore[method-assign]

        result = asyncio.run(
            session._run_post_draft_pipeline(
                1,
                "BADTRACE\n\n????????????????????",
            )
        )

        self.assertTrue(result.success, result.error)
        self.assertEqual(len(polish_calls), 1)
        self.assertTrue(result.data["humanness_cleanup"]["ran"])
        self.assertFalse(result.data["humanness_cleanup"]["after"]["flagged"])
        self.assertEqual(result.data["word_count"], session._count_story_chars(stored_content["value"]))


if __name__ == "__main__":
    unittest.main()
