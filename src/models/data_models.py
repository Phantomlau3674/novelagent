"""Pydantic v2 data models for the novel agent system."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


# =============================================================================
# Character System
# =============================================================================


class CharacterStatus(BaseModel):
    """角色当前状态（每章更新）"""

    model_config = ConfigDict(from_attributes=True)

    chapter_id: str = ""
    location: str = ""
    position: str = ""
    health: str = "正常"
    mood: str = "平静"
    key_info: List[str] = Field(default_factory=list)


class CharacterEvent(BaseModel):
    """角色经历事件"""

    model_config = ConfigDict(from_attributes=True)

    chapter_id: str
    event: str
    timestamp: str = ""


class Character(BaseModel):
    """角色卡片"""

    model_config = ConfigDict(from_attributes=True)

    character_id: str
    name: str
    aliases: List[str] = Field(default_factory=list)
    identity: str = ""
    personality: str = ""
    background: str = ""
    goals: List[str] = Field(default_factory=list)
    relationships: Dict[str, str] = Field(default_factory=dict)
    current_status: CharacterStatus = Field(default_factory=CharacterStatus)
    history: List[CharacterEvent] = Field(default_factory=list)


# =============================================================================
# World
# =============================================================================


class HistoricalEvent(BaseModel):
    """历史事件"""

    model_config = ConfigDict(from_attributes=True)

    year: int
    event: str
    description: str = ""
    changeable: bool = True


class Faction(BaseModel):
    """势力"""

    model_config = ConfigDict(from_attributes=True)

    name: str
    leader: str = ""
    stance: str = ""
    strength: str = ""


class Figure(BaseModel):
    """重要人物"""

    model_config = ConfigDict(from_attributes=True)

    name: str
    identity: str = ""
    personality: str = ""
    current_position: str = ""


class WorldSetting(BaseModel):
    """世界观设定"""

    model_config = ConfigDict(from_attributes=True)

    era: str = ""
    year_range: Tuple[int, int] = (386, 534)
    political_system: str = ""
    social_structure: str = ""
    geography: Dict[str, Any] = Field(default_factory=dict)
    key_events: List[HistoricalEvent] = Field(default_factory=list)
    factions: List[Faction] = Field(default_factory=list)
    notable_figures: List[Figure] = Field(default_factory=list)
    protagonist: Dict[str, Any] = Field(default_factory=dict)
    main_plot: Dict[str, Any] = Field(default_factory=dict)


# =============================================================================
# Story
# =============================================================================


class EmotionalArc(BaseModel):
    """情绪弧线"""

    model_config = ConfigDict(from_attributes=True)

    start: str = "平静"
    peak: str = "紧张"
    end: str = "释然"
    description: str = ""


class Scene(BaseModel):
    """场景"""

    model_config = ConfigDict(from_attributes=True)

    scene_id: str = ""
    description: str
    location: str = ""
    characters: List[str] = Field(default_factory=list)
    mood: str = ""


class DebateConfig(BaseModel):
    """辩论配置"""

    model_config = ConfigDict(from_attributes=True)

    topic: str
    participants: List[str] = Field(default_factory=list)
    stances: Dict[str, str] = Field(default_factory=dict)
    max_rounds: int = 5


class ChapterOutline(BaseModel):
    """章大纲"""

    model_config = ConfigDict(from_attributes=True)

    chapter_id: str
    chapter_number: int
    title: str
    summary: str = ""
    cliffhanger: str = ""
    tone: str = ""
    key_scenes: List[Scene] = Field(default_factory=list)
    involved_characters: List[str] = Field(default_factory=list)
    historical_events: List[str] = Field(default_factory=list)
    emotional_arc: EmotionalArc = Field(default_factory=EmotionalArc)
    requires_debate: bool = False
    debate_config: Optional[DebateConfig] = None
    # 新增：节奏与多线叙事（REQUIREMENTS.md 10.2）
    target_tension: int = 5  # 目标紧张度 1-10
    active_thread: str = ""  # 本章主线程


class Volume(BaseModel):
    """卷"""

    model_config = ConfigDict(from_attributes=True)

    volume_number: int
    title: str
    summary: str = ""
    chapters: List[ChapterOutline] = Field(default_factory=list)
    emotional_theme: str = ""


class Outline(BaseModel):
    """大纲结构"""

    model_config = ConfigDict(from_attributes=True)

    title: str = ""
    total_chapters: int = 0
    main_storyline: str = ""
    core_conflict: str = ""
    protagonist_arc: str = ""
    volumes: List[Volume] = Field(default_factory=list)
    # 新增：伏笔计划和节奏曲线（REQUIREMENTS.md 10.2）
    foreshadowing_plan: List[dict] = Field(default_factory=list)
    rhythm_curve: List[int] = Field(default_factory=list)  # 每章目标 tension


class Decision(BaseModel):
    """用户决策"""

    model_config = ConfigDict(from_attributes=True)

    decision_id: str = ""
    decision_type: str = ""
    description: str = ""
    options: List[str] = Field(default_factory=list)
    chosen: str = ""
    timestamp: str = ""


class NovelState(BaseModel):
    """小说全局状态"""

    model_config = ConfigDict(from_attributes=True)

    novel_id: str
    title: str = ""
    created_at: str = ""
    updated_at: str = ""
    story_type: str = "time_travel"
    setting: WorldSetting = Field(default_factory=WorldSetting)
    outline: Outline = Field(default_factory=Outline)
    current_volume: int = 1
    current_chapter: int = 1
    phase: str = "init"
    status: str = "idle"
    completed_chapters: List[str] = Field(default_factory=list)
    pending_decisions: List[Decision] = Field(default_factory=list)


# =============================================================================
# Agent I/O
# =============================================================================


class ChapterSummary(BaseModel):
    """章节摘要"""

    model_config = ConfigDict(from_attributes=True)

    chapter_id: str
    core_events: List[str] = Field(default_factory=list)
    character_changes: List[Dict[str, Any]] = Field(default_factory=list)
    key_dialogues: List[str] = Field(default_factory=list)
    turning_points: List[str] = Field(default_factory=list)
    cliffhangers: List[str] = Field(default_factory=list)
    timeline_events: List[Dict[str, Any]] = Field(default_factory=list)


class ConsistencyIssue(BaseModel):
    """一致性问题"""

    model_config = ConfigDict(from_attributes=True)

    issue_type: str = ""
    severity: str = "warning"
    description: str = ""
    suggestion: str = ""


class ConsistencyReport(BaseModel):
    """一致性报告"""

    model_config = ConfigDict(from_attributes=True)

    chapter_id: str
    issues: List[ConsistencyIssue] = Field(default_factory=list)
    passed: bool = True


class RiskIssue(BaseModel):
    """风险问题"""

    model_config = ConfigDict(from_attributes=True)

    category: str = ""
    description: str = ""
    suggestion: str = ""


class RiskReport(BaseModel):
    """风险评估报告"""

    model_config = ConfigDict(from_attributes=True)

    chapter_id: str
    tension_score: float = 5.0
    villain_iq: float = 5.0
    protagonist_difficulty: float = 5.0
    arc_match: float = 5.0
    issues: List[RiskIssue] = Field(default_factory=list)
    rewrite_required: bool = False
    suggestions: List[str] = Field(default_factory=list)


class Speech(BaseModel):
    """辩论发言"""

    model_config = ConfigDict(from_attributes=True)

    round: int
    speaker_id: str
    speaker_name: str
    content: str
    emotion: str = ""


class DebateResult(BaseModel):
    """辩论结果"""

    model_config = ConfigDict(from_attributes=True)

    topic: str
    rounds: int = 0
    transcript: List[Speech] = Field(default_factory=list)
    outcome: str = ""
    character_changes: List[Dict[str, Any]] = Field(default_factory=list)


# =============================================================================
# Director 输出层（REQUIREMENTS.md 10.4）
# =============================================================================


class CharacterBrief(BaseModel):
    """角色简报（给 Writer 的精简版）"""

    model_config = ConfigDict(from_attributes=True)

    name: str
    current_state: str = ""
    voice_summary: str = ""
    knows: List[str] = Field(default_factory=list)
    doesnt_know: List[str] = Field(default_factory=list)


class ForeshadowingDirective(BaseModel):
    """伏笔指令"""

    model_config = ConfigDict(from_attributes=True)

    plant: List[str] = Field(default_factory=list)  # 需要埋设的伏笔
    payoff: List[str] = Field(default_factory=list)  # 需要回收的伏笔


class WritingBrief(BaseModel):
    """写作简报（Director → Writer）"""

    model_config = ConfigDict(from_attributes=True)

    # 基本任务
    chapter_outline: str = ""
    opening_hook: str = ""  # 上章悬念
    closing_hook: str = ""  # 本章结尾悬念

    # 伏笔指令
    foreshadowing: ForeshadowingDirective = Field(default_factory=ForeshadowingDirective)

    # 角色指令（本章出场角色）
    characters: List[CharacterBrief] = Field(default_factory=list)

    # 场景约束
    scenes: List[str] = Field(default_factory=list)

    # 衔接
    previous_ending: str = ""
    thread_context: str = ""

    # 节奏指令
    target_tension: int = 5
    sensory_focus: str = ""
    target_word_count: int = 3200
    min_word_count: int = 3000
    max_word_count: int = 4000

    # 信息不对称（REQUIREMENTS.md 8.5）
    information_asymmetry: List[str] = Field(default_factory=list)
    density_requirements: Dict[str, Any] = Field(default_factory=dict)
    expansion_targets: List[str] = Field(default_factory=list)
    anti_ai_contract: Dict[str, Any] = Field(default_factory=dict)
    chapter_mission: str = ""
    surface_conflict: str = ""
    deep_contradiction: str = ""
    unsaid_truth: str = ""
    depth_carrier: str = ""
    allowed_reveals: List[str] = Field(default_factory=list)
    forbidden_reveals: List[str] = Field(default_factory=list)
    stage_contract: Dict[str, Any] = Field(default_factory=dict)
    reflection_budget: Dict[str, Any] = Field(default_factory=dict)
    cutlist: List[str] = Field(default_factory=list)
    scene_question: List[str] = Field(default_factory=list)
    scene_block: List[str] = Field(default_factory=list)
    scene_turn: List[str] = Field(default_factory=list)
    scene_aftertaste: List[str] = Field(default_factory=list)


class QAFocus(BaseModel):
    """QA 重点（给质检 pipeline）"""

    model_config = ConfigDict(from_attributes=True)

    consistency_focus: List[str] = Field(default_factory=list)
    style_focus: List[str] = Field(default_factory=list)
    risk_focus: List[str] = Field(default_factory=list)


class ChapterPlan(BaseModel):
    """章节计划（Director 输出）"""

    model_config = ConfigDict(from_attributes=True)

    chapter_number: int
    writing_brief: WritingBrief = Field(default_factory=WritingBrief)
    qa_focus: QAFocus = Field(default_factory=QAFocus)
    outline_adjustments: List[str] = Field(default_factory=list)
    director_notes: str = ""


# =============================================================================
# 新增核心模块数据模型（REQUIREMENTS.md 第 8 节）
# =============================================================================


class Foreshadow(BaseModel):
    """伏笔记录（REQUIREMENTS.md 8.1）"""

    model_config = ConfigDict(from_attributes=True)

    foreshadow_id: str
    description: str
    planted_chapter: int
    expected_payoff_range: List[int] = Field(default_factory=list)  # [start, end]
    payoff_chapter: Optional[int] = None
    status: str = "planted"  # planted | paid_off | overdue | abandoned
    importance: str = "major"  # major | minor
    related_characters: List[str] = Field(default_factory=list)


class CharacterVoice(BaseModel):
    """角色语音卡（REQUIREMENTS.md 8.2）"""

    model_config = ConfigDict(from_attributes=True)

    speech_pattern: str = ""  # "短句、粗口、军事术语"
    verbal_tics: List[str] = Field(default_factory=list)  # 口头禅
    vocabulary_level: str = "common"  # crude | elegant | scholarly | colloquial
    sentence_length: str = "medium"  # very_short | short | medium | long
    emotional_expression: str = "neutral"  # reserved | expressive | suppressed
    forbidden_phrases: List[str] = Field(default_factory=list)
    relation_deltas: Dict[str, str] = Field(default_factory=dict)
    stress_variants: Dict[str, str] = Field(default_factory=dict)


class DialogueIntent(BaseModel):
    """对话意图单"""

    model_config = ConfigDict(from_attributes=True)

    scene_label: str = ""
    pressure_flow: str = ""
    avoidance_flow: str = ""
    unfinished_lines: List[str] = Field(default_factory=list)
    must_leave_unsaid: List[str] = Field(default_factory=list)
    lines_that_cannot_explain: List[str] = Field(default_factory=list)


class SegmentStyleCard(BaseModel):
    """Style constraints for one segment role."""

    model_config = ConfigDict(from_attributes=True)

    style_slot: str
    tone: str = ""
    goals: List[str] = Field(default_factory=list)
    hard_limits: Dict[str, Any] = Field(default_factory=dict)
    preferred_moves: List[str] = Field(default_factory=list)
    forbidden_moves: List[str] = Field(default_factory=list)


class DetailAnchor(BaseModel):
    """A concrete detail that a segment may use or must avoid drifting away from."""

    model_config = ConfigDict(from_attributes=True)

    detail_key: str
    detail_type: str = "object"  # object | place | body | relation | process | concept
    content: str = ""
    source: str = ""  # outline | bridge | recent_summary | reveal_rule | profile
    pressure_role: str = ""  # why this detail carries conflict/weight in the scene
    reusable: bool = True


class DetailLedger(BaseModel):
    """Director-owned detail contract to stop free-floating detail drift."""

    model_config = ConfigDict(from_attributes=True)

    chapter_number: int
    chapter_title: str = ""
    must_use_details: List[DetailAnchor] = Field(default_factory=list)
    allowed_details: List[DetailAnchor] = Field(default_factory=list)
    forbidden_details: List[str] = Field(default_factory=list)
    segment_details: Dict[str, List[DetailAnchor]] = Field(default_factory=dict)
    max_new_details_per_segment: int = 2
    max_new_named_nouns_per_segment: int = 1


class SegmentPlan(BaseModel):
    """Dynamic segment plan compiled from outline and continuity."""

    model_config = ConfigDict(from_attributes=True)

    segment_id: str
    segment_role: str
    segment_goal: str = ""
    conflict_payload: str = ""
    allowed_exposition: List[str] = Field(default_factory=list)
    forbidden_moves: List[str] = Field(default_factory=list)
    style_slot: str = ""
    target_words: int = 0
    entry_state: str = ""
    exit_state: str = ""
    bridge_questions: List[str] = Field(default_factory=list)
    exposition_budget: Dict[str, Any] = Field(default_factory=dict)
    detail_focus: List[str] = Field(default_factory=list)


class ShapeTransitionRule(BaseModel):
    """Transition contract between adjacent segments."""

    model_config = ConfigDict(from_attributes=True)

    from_segment_id: str
    to_segment_id: str
    carry_state: str = ""
    must_answer: List[str] = Field(default_factory=list)
    tone_shift: str = ""


class ChapterShape(BaseModel):
    """Director-compiled chapter shape with dynamic segment count."""

    model_config = ConfigDict(from_attributes=True)

    chapter_number: int
    chapter_title: str = ""
    chapter_type: str = ""
    shape_signature: str = ""
    true_conflict: str = ""
    reveal_cap: int = 1
    opening_interface: Dict[str, Any] = Field(default_factory=dict)
    ending_interface: Dict[str, Any] = Field(default_factory=dict)
    segment_plan: List[SegmentPlan] = Field(default_factory=list)
    transition_rules: List[ShapeTransitionRule] = Field(default_factory=list)
    anti_template_notes: List[str] = Field(default_factory=list)
    detail_ledger: Dict[str, Any] = Field(default_factory=dict)


class OutlineDiscussionPacket(BaseModel):
    """Discussion-only packet used before rewriting."""

    model_config = ConfigDict(from_attributes=True)

    novel_id: str
    chapter_range: List[int] = Field(default_factory=list)
    chapters: List[Dict[str, Any]] = Field(default_factory=list)
    repeated_shape_risks: List[Dict[str, Any]] = Field(default_factory=list)
    over_exposition_risks: List[Dict[str, Any]] = Field(default_factory=list)
    compression_candidates: List[int] = Field(default_factory=list)


class GenerationReadinessReport(BaseModel):
    """Generation gate report before draft writing is allowed."""

    model_config = ConfigDict(from_attributes=True)

    chapter_number: int
    ready: bool = False
    checks: Dict[str, bool] = Field(default_factory=dict)
    blocking_reasons: List[str] = Field(default_factory=list)
    stale_brief_reasons: List[str] = Field(default_factory=list)
    recommended_actions: List[str] = Field(default_factory=list)
    previous_chapter_status: str = ""
    previous_summary_trusted: bool = False


class WriterPacket(BaseModel):
    """Writer 运行时导演包"""

    model_config = ConfigDict(from_attributes=True)

    chapter_number: int
    chapter_title: str = ""
    chapter_mission: str = ""
    chapter_boundary: str = ""
    draft_mode: str = "single_pass"
    primary_conflict: str = ""
    deep_contradiction: str = ""
    unsaid_truth: str = ""
    depth_carrier: str = ""
    allowed_reveals: List[str] = Field(default_factory=list)
    forbidden_reveals: List[str] = Field(default_factory=list)
    voice_anchor: Dict[str, Any] = Field(default_factory=dict)
    required_details: List[Dict[str, Any]] = Field(default_factory=list)
    ending_hook: str = ""
    bridge_contract: Dict[str, Any] = Field(default_factory=dict)
    segment_plan: List[SegmentPlan] = Field(default_factory=list)
    segment_style_cards: Dict[str, SegmentStyleCard] = Field(default_factory=dict)
    shape_signature: str = ""
    detail_ledger: Dict[str, Any] = Field(default_factory=dict)
    stage_contract: Dict[str, Any] = Field(default_factory=dict)
    director_constraints: Dict[str, Any] = Field(default_factory=dict)
    brief_stale: bool = False


class StyleCanon(BaseModel):
    """项目级风格 canon"""

    model_config = ConfigDict(from_attributes=True)

    label: str = ""
    narrative_temperature: str = ""
    descriptive_pressure: List[str] = Field(default_factory=list)
    reflection_rules: List[str] = Field(default_factory=list)
    dialogue_rules: List[str] = Field(default_factory=list)
    metaphor_rules: List[str] = Field(default_factory=list)
    scenic_return_rules: List[str] = Field(default_factory=list)


class RevealRule(BaseModel):
    """章节露出规则"""

    model_config = ConfigDict(from_attributes=True)

    chapter_number: int
    chapter_title: str = ""
    allowed_reveals: List[str] = Field(default_factory=list)
    forbidden_reveals: List[str] = Field(default_factory=list)
    chapter_mission: str = ""
    deep_contradiction: str = ""
    unsaid_truth: str = ""
    depth_carrier: str = ""


class StoryThread(BaseModel):
    """多线叙事线程（REQUIREMENTS.md 8.4）"""

    model_config = ConfigDict(from_attributes=True)

    thread_id: str
    name: str
    chapters: List[int] = Field(default_factory=list)
    pov_character: str = ""
    arc: str = ""
    current_progress: int = 0  # 最新推进到的章节


# =============================================================================
# 扩展 Agent 输出层（REQUIREMENTS.md 10.5）
# =============================================================================


class ChapterSummary(BaseModel):
    """章节摘要"""

    model_config = ConfigDict(from_attributes=True)

    chapter_id: str
    core_events: List[str] = Field(default_factory=list)
    character_changes: List[Dict[str, Any]] = Field(default_factory=list)
    key_dialogues: List[str] = Field(default_factory=list)
    turning_points: List[str] = Field(default_factory=list)
    cliffhangers: List[str] = Field(default_factory=list)
    timeline_events: List[Dict[str, Any]] = Field(default_factory=list)
    # 新增
    foreshadowing_planted: List[str] = Field(default_factory=list)
    foreshadowing_paid_off: List[str] = Field(default_factory=list)
    sensory_dimensions: List[str] = Field(default_factory=list)
