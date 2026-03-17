# /director-write -- 导演模式写作

Claude 作为 Director（总控规划官），读取项目数据 + 小说类型配置，生成 WritingBrief，指挥 Pipeline 执行写作。

## 触发方式

```
/director-write <novel_id> <chapter_number>
```

例如：
- `/director-write wenming_zhilun_001 4`
- `/director-write qiewei_v2 8`

---

## 目录结构（通用）

```
data/novels/<novel_id>/
├── novel_genre_config.json        # ★ 小说类型配置（爽点词汇表、场景边界、人物声音）
├── series_architecture.json       # 全书架构
├── chapters_1_40_outline.json     # 前40章详细大纲（如存在）
├── outline.json                   # 完整大纲
├── world_setting.json             # 世界设定
├── characters.json                # 角色设定
├── briefs/                        # WritingBrief 目录（导演分析输出）
│   └── ch_001.brief.json
├── chapters/                      # 章节正文
│   └── ch_001.md
└── summaries/                     # 章节摘要
    └── ch_001.json
```

---

## 工作流程

### Step 0: 加载小说类型配置（★ 必须先读）

读取 `data/novels/<novel_id>/novel_genre_config.json`。

这个文件决定了：
- 本小说的**场景边界**（`scene_hard_constraints`）
- 本小说的**爽点词汇表**（`shuangdian_vocabulary.types`）
- **人物声音**规范（`character_voices`）
- 本小说特有的**AI味规避模式**（`ai_trace_patterns_to_avoid`）
- **特殊机制**（如 `light_pulse_probe`）——如存在，读取其规则、代价、写法要求

如果该文件不存在，使用通用模板，但在 Brief 里标注"无genre config，使用通用模板"。

#### Step 0.5: 检查本章是否使用特殊机制（条件触发）

**只在 genre config 里存在对应字段时才执行，不存在则跳过整段。**

```
IF novel_genre_config 中存在 "special_mechanics" 或具体机制字段（如 light_pulse_probe）:
  → 读取该机制的规则、代价、写法要求
  → 检查本章大纲中是否有对应的使用标记（如 probe_used: true）
  → 如有使用 → 在 Brief 里填写对应的 mechanics_plan 字段
  → 如无使用 → 跳过，Brief 里不需要该字段
ELSE:
  → 完全跳过，不在 Brief 里提及任何特殊机制
```

**窃魏（historical_action_transmigration）没有特殊机制字段，此步骤直接跳过。**

### Step 1: 信息收集

```bash
python -m src.skills.director_mode <novel_id> collect-context <chapter_number>
```

或手动读取：
- **详细大纲**: `chapters_1_40_outline.json`（前40章优先）→ `outline.json`
- **世界设定**: `world_setting.json`
- **上章结尾**: `chapters/ch_{N-1}.md` 最后500字
- **近3章摘要**: `summaries/ch_{N-3,N-2,N-1}.json`
- **角色状态**: `characters.json` 中涉及角色

### Step 2: 导演分析

基于 Step 0 的 genre config + Step 1 的数据，分析：

#### 2.1 节奏判断
- 近3章紧张度趋势？本章位置（蓄力/爆发/过渡/高潮）？
- `target_tension` 应该是多少？（1-10）

#### 2.2 爽点设计（从 genre config 的 shuangdian_vocabulary 里选类型）
- 本章核心矛盾是什么？
- 安排几个爽点？（每800-1000字一个）
- 每个爽点用 genre config 里的哪个类型？具体内容是什么？

#### 2.3 多巴胺循环（参考 genre config 的 dopamine_cycle_guide）
- **suppress**: 主角面临什么具体困境？
- **explosion**: 靠什么反转？
- **harvest**: 反转后的具体收获 + 新的压力？

#### 2.4 卡点（Cliffhanger）
- 本章结尾悬念从下一章核心矛盾反推
- 类型：`danger / discovery / countdown / mirror / reveal`
- 必须符合 genre config 的 `chapter_ending_requirement`

#### 2.5 场景边界检查（★ 关键）
- 逐条对照 genre config 的 `scene_hard_constraints`
- 每个场景计划是否违反约束？
- 如果大纲里的场景计划违反约束，必须在 Brief 里标注修正方案

#### 2.5.1 特殊机制专项检查（★ 条件触发，仅在 genre config 存在对应机制时执行）

```
IF genre config 有 light_pulse_probe 且本章 probe_used: true:
  检查以下内容：
  - 触探对象是谁？为什么值得消耗额度？（理由具体，不能是泛泛的"为了沉浸感"）
  - 触探时长预估：标准（1额度）or 深度（2额度）？
  - 触探中的感官焦点：气味/温度/物理感受至少两种，不能只写视觉
  - 退出标记：用什么具体感官细节标记退出时刻？
  - 共情反噬是否触发？如触发，残留感受是什么？
  - 触探后席德的第一个动作：行为，不是总结

IF genre config 有其他 special_mechanics（未来小说可能新增）:
  → 按该机制的 writing_rules 做对应检查

ELSE（如窃魏）:
  → 本节跳过
```

#### 2.6 人物声音检查
- 主要角色的对话/内心是否符合 genre config 的 `character_voices`？
- 使用的比喻是否来自该角色的 `metaphor_source`？

#### 2.7 感官密度
- 主要场景的视觉/听觉/触觉重点
- 哪些感官细节能强化情绪？

#### 2.8 信息差设计
- 读者知道但角色不知道的信息？
- 本章是否制造新信息差？

### Step 3: 生成 WritingBrief JSON

保存到 `data/novels/<novel_id>/briefs/ch_{NNN}.brief.json`

#### WritingBrief 模板

```json
{
  "novel_id": "<novel_id>",
  "chapter_number": 1,
  "chapter_title": "章节标题",
  "target_word_count": 2500,
  "target_tension": 6,

  "novel_constraints": {
    "genre": "<genre_name from novel_genre_config>",
    "scene_hard_constraints": [
      "从 novel_genre_config.scene_hard_constraints 完整复制"
    ],
    "character_voice_reminders": {
      "角色名": "从 novel_genre_config.character_voices 复制关键规则"
    },
    "ai_trace_avoid": [
      "从 novel_genre_config.ai_trace_patterns_to_avoid 复制"
    ]
  },

  "narrative_rhythm": {
    "position": "opening | rising | climax | falling | transition",
    "recent_tensions": [上章紧张度, 上上章紧张度],
    "reasoning": "为什么本章是这个位置和紧张度"
  },

  "opening": {
    "style": "action | dialogue | observation | introspection | mystery",
    "hook": "第一段的具体内容方向（不要景物开头，不要情绪开头）",
    "first_sentence_hint": "第一句的感觉——有信息量，有动作，或有意外"
  },

  "shuangdian_nodes": [
    {
      "position_hint": "前500字",
      "type": "从 novel_genre_config.shuangdian_vocabulary.types 里选一个key",
      "description": "具体发生什么，产生什么爽感，必须与剧情绑定",
      "intensity": 5
    }
  ],

  "dopamine_cycle": {
    "suppress": "具体困境——场景、人物、压力来源",
    "explosion": "反转——靠什么，逻辑基础是什么",
    "harvest": "收获是什么 + 新的压力点"
  },

  "cliffhanger": {
    "type": "danger | discovery | countdown | mirror | reveal",
    "content": "结尾悬念的具体内容",
    "scene_location": "结尾停在哪个场景/地点（必须符合scene_hard_constraints）",
    "next_chapter_hook": "与下一章核心矛盾的连接点"
  },

  "scene_plan": [
    {
      "scene_number": 1,
      "scene_type": "divine_realm_interior | observation_from_above | dialogue | action（根据genre选）",
      "purpose": "这个场景的叙事功能",
      "length_hint": "0-600字",
      "focus": "重点写什么",
      "constraint_check": "是否符合scene_hard_constraints：是/否（如否说明修正）"
    }
  ],

  "information_asymmetry": [
    {
      "who_knows": "谁知道",
      "who_doesnt": "谁不知道",
      "what": "什么信息",
      "tension_effect": "制造了什么紧张感"
    }
  ],

  "sensory_focus": {
    "primary": "主要感官细节（视觉）",
    "secondary": "次要感官（听觉）",
    "tactile": "触觉/温度（如有）"
  },

  "dialogue_tension": {
    "core_confrontation": "本章核心对话场景",
    "subtext": "表面说什么 vs 实际意图",
    "bystander_reactions": ["配角A的反应变化", "配角B的反应变化"]
  },

  "character_notes": {
    "角色名": {
      "current_state": "本章开始时的状态",
      "voice_reminder": "说话/想法风格的关键提醒（从character_voices提取）",
      "goal_this_chapter": "本章这个角色想要什么"
    }
  },

  "foreshadowing": {
    "plant": ["本章埋下的伏笔"],
    "payoff": ["本章收的前文伏笔"]
  },

  "hard_constraints_checklist": {
    "scene_boundary_ok": true,
    "character_voice_ok": true,
    "no_ai_trace_patterns": true,
    "cliffhanger_in_correct_location": true,
    "notes": "如有任何约束不满足，在这里说明"
  },

  "_mechanics_plan（条件字段，仅在 genre config 存在对应机制且本章使用时填写，否则删除此字段）": {
    "mechanism_name": "如 light_pulse_probe",
    "target": "操作对象",
    "cost": "消耗几个额度",
    "sensory_focus": "触探/机制中的感官重点",
    "exit_marker": "退出标记是什么",
    "side_effect": "副作用是否触发，如何体现",
    "post_action": "结束后主角的第一个行为（不是总结）"
  }
}
```

### Step 4: 调用 Pipeline 执行写作

```bash
python -m src.skills.director_mode <novel_id> write-with-brief <chapter_number>
```

### Step 5: 语义级审查

读取 `data/novels/<novel_id>/chapters/ch_{NNN}.md`，逐项检查：

#### 5.1 场景边界审查（★ 最高优先级）
- 逐条对照 novel_genre_config 的 `scene_hard_constraints`
- 任何一条违反 → 直接不通过，必须重写

#### 5.2 爽点执行度
- Brief 中每个 `shuangdian_node` 是否在文本中体现？
- 类型是否正确（`systems_insight` 不能写成打斗，`knowledge_crush` 不能写成说教）？

#### 5.3 多巴胺循环完整度
- suppress 够不够重（至少占篇幅25%）？
- explosion 有没有逻辑基础（不是突然开挂）？
- harvest 之后有没有新压力？

#### 5.4 番茄五维评分（每项1-10）

| 维度 | 标准 |
|------|------|
| 感官密度 | 有无视觉/听觉/触觉细节，读者能否沉浸 |
| 对话张力 | 有无潜台词，是否直白无趣 |
| 信息差利用 | 是否制造"读者替主角捏汗"的效果 |
| 配角层次 | 配角是否只会"震惊"，还是有独立反应链 |
| 压抑深度 | suppress 阶段是否层层递进，还是一笔带过 |

#### 5.5 人物声音审查
- 主角的比喻/内心独白是否来自 genre config 的 `metaphor_source`？
- 是否出现 `forbidden_metaphors`？

#### 5.6 AI 痕迹检测
- 对照 novel_genre_config 的 `ai_trace_patterns_to_avoid` 逐条检查
- 对照通用 AI 味检测：
  - 节拍器节奏（短句短句短句循环）
  - 每个信息点都被完整解释
  - 人物反应太"合理"，没有偏差和走神
  - 情绪被命名而不是被行为呈现

#### 通过标准
- 场景边界：**0容忍**，任何违反直接不通过
- 爽点执行：所有节点体现
- 五维评分：每项 ≥ 5，平均 ≥ 6
- AI 痕迹：无明显违反 genre config 的模式
- 字数：在 genre config 或 target_word_count 范围内

### Step 6: 决策与收尾

**通过** → 更新记忆：
```bash
python -m src.skills.director_mode <novel_id> update-memory <chapter_number>
```

**不通过** → 生成修改意见 → 重写：
```bash
python -m src.skills.director_mode <novel_id> revise <chapter_number> --feedback "..."
```

修改意见格式：
```
审查结果：不通过

问题1：[场景边界违反] 第X场景席德出现在人间实体场景中，违反scene_hard_constraints。
修正方案：改为席德在神界俯视视角，用光脉仪表盘观察该场景，不要席德本人在场。

问题2：[爽点类型错误] Brief要求systems_insight，但实际写成了信息量解说。
修正方案：删掉席德解释系统的段落，改为席德扫一眼就看出对方没发现的结构漏洞，用一个动作或一句话体现，不要解释过程。

问题3：[AI味] 第3段出现"他不禁感到"+"情绪命名"组合。
修正方案：删掉情绪标注，改为具体行为（他把报告推到一边，没有看第二眼）。
```

---

## 常用命令速查

```bash
# 查看项目状态
python -m src.skills.director_mode <novel_id> status

# 收集某章上下文
python -m src.skills.director_mode <novel_id> collect-context <chapter_number>

# 使用 Brief 执行写作
python -m src.skills.director_mode <novel_id> write-with-brief <chapter_number>

# 带反馈重写
python -m src.skills.director_mode <novel_id> revise <chapter_number> --feedback "..."

# 更新记忆
python -m src.skills.director_mode <novel_id> update-memory <chapter_number>

# 查看某章状态
python -m src.skills.director_mode <novel_id> chapter-status <chapter_number>

# 重建连续性台账
python -m src.skills.director_mode <novel_id> rebuild-ledger
```

---

## 不同小说类型的 Brief 差异说明

| 字段 | historical_action（窃魏） | divine_workplace_civilization（文明之轮） |
|------|--------------------------|------------------------------------------|
| `shuangdian_nodes.type` | knowledge_crush / near_death_reversal | systems_insight / bureaucratic_irony |
| `scene_plan.scene_type` | action / dialogue / political | divine_realm_interior / observation_from_above |
| `cliffhanger.scene_location` | 人间实体场景 | 必须在神界 |
| `sensory_focus` | 战场/器械/政治环境 | 光脉仪表盘/神界办公环境/俯视视角 |
| `character_voice_reminders` | 军工工程师思维 | 游戏策划行业比喻 |

---

## 注意事项

1. **genre config 是最高优先级** — Brief 里的任何设计都不能违反 `scene_hard_constraints`
2. **爽点从词汇表里选，不要发明新类型** — 发明了就失去控制
3. **suppress 比 explosion 重要** — 没有足够压抑，爆发就没有力量
4. **卡点不是结束，是钩子** — 让读者不得不看下一章
5. **Brief 是导航，不是束缚** — 执行中有更好方案，不违反约束前提下可调整
