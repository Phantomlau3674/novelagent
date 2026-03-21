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


if __name__ == "__main__":
    unittest.main()
