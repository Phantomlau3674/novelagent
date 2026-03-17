# 文明之轮 写作交接文档

更新时间：2026-03-17

## 立即可做的事

下一章是 **ch6 "那扇门"**，这是第一次光脉触探场景。

```bash
# 检查状态
python -m src.skills.director_mode wenming_zhilun_001 status

# 看 ch6 大纲
python -m src.skills.director_mode wenming_zhilun_001 collect-context 6

# 写好 Brief 后执行写作
python -m src.skills.director_mode wenming_zhilun_001 write-with-brief 6
```

## ch6 Brief 要写的关键内容

Brief 保存到：`data/novels/wenming_zhilun_001/briefs/ch_006.brief.json`

ch6 大纲要点（来自 chapters_1_40_outline.json）：
- 席德俯视明初：郑和最后一次出海（1431），然后是1436年海禁令
- 第一次光脉触探：老水手，他儿子这天被告知不能出海了
- 触探时长：<1分钟（1额度）
- 感官焦点：那个家的气味，父亲的沉默
- 退出标记：具体感官消失
- 退出后：席德盯着仪表盘，扣掉第一个额度
- cliffhanger：席德问"如果当年门没关上"，林说"那是另一条时间线，你的任务是在1793年推开一扇小一点的门"

触探章节 Brief 必须包含 `mechanics_plan` 字段（见下方模板）。

## Brief 模板（ch6）

```json
{
  "novel_id": "wenming_zhilun_001",
  "chapter_number": 6,
  "chapter_title": "那扇门",
  "target_word_count": 3800,
  "target_tension": 7,
  "novel_constraints": {
    "genre": "divine_workplace_civilization",
    "scene_hard_constraints": [
      "席德在神界俯视观察明代，不进入人间",
      "光脉触探：席德短暂接入老水手的感官，但无法控制对方",
      "触探时镜头跟着被触探者，席德的内心以括号短句或斜体穿插",
      "触探结束后必须回到神界视角，每章结尾必须在神界"
    ],
    "character_voice_reminders": {
      "席德": "触探前是分析状态，触探中只有感官没有分析，触探后第一个动作是看额度账单",
      "林": "老油条，给信息永远少一半"
    },
    "ai_trace_avoid": [
      "触探中不写'席德感受到了老水手的悲伤'——只写那个悲伤本身",
      "触探中不用游戏设计比喻——他在别人身体里，不是在分析系统",
      "触探中不写'他意识到'——触探是感受，不是顿悟",
      "退出标记必须是具体感官消失（'那股咸腥味突然消失了'），不写'触探结束了'"
    ]
  },
  "mechanics_plan": {
    "mechanism_name": "light_pulse_probe",
    "target": "郑和船队老水手，1436年某个早晨，他儿子被告知不能出海了",
    "cost": 1,
    "sensory_focus": "咸腥的海风气味（或家里的旧木气味）+ 温度（清晨的凉）+ 父亲手上的老茧质感",
    "exit_marker": "那股气味突然消失了，或者那种凉意骤然断掉",
    "side_effect": "第一次触探，没有共情反噬（老水手状态不是极端状态）",
    "post_action": "席德退出，看仪表盘，额度从120变成119——他盯着那个数字"
  }
}
```

## 已完成的基础建设

### 章节
- ch1-5 全部重写完成，用 director 流水线
- Briefs 在 `briefs/ch_001-005.brief.json`

### 系统改动
- `src/skills_core.py`：`_format_writing_brief()` 已渲染 `novel_constraints` 和 `mechanics_plan`
- `src/skills/director_mode.py`：`collect_context()` 已加载 `genre_config`
- `.claude/commands/director-write.md`：所有触探逻辑已改为条件判断（IF genre_config 有 light_pulse_probe）
- `config/prompts/style_polisher_wenming_zhilun_001.txt`：已加光脉触探专项规则

### 大纲
- `chapters_1_40_outline.json`：ch1-10 有完整导演级细节，ch11-40 有 summary
- `probe_budget_tracker`：计划ch6/12/25/32/40共5次触探（总预算120额度）

## 人物声音备忘

**席德的职业病体现方式（具体例子）：**
- 看仪表盘UI：先找按钮点击区域偏没偏
- 看数据：先把时间轴拉到最右端找断崖
- 看规则书：先找哪条规则的grammar和其他不一样
- 情绪出口：动作（拖时间轴、翻帮助文档、在笔记区打链条）

**林的对话节奏（具体例子）：**
- "消弭了。"（不加任何修饰）
- "你找对了一半。"（不说另一半是什么，直接拉开新面板）
- "去看明朝。"（三个字，结束对话）
- 纠正8792：随口说，没有"其实是"之类的铺垫

## WritingBrief 标准格式（普通章节）

```json
{
  "novel_id": "wenming_zhilun_001",
  "chapter_number": N,
  "chapter_title": "标题",
  "target_word_count": 3200,
  "target_tension": 6,

  "novel_constraints": {
    "genre": "divine_workplace_civilization",
    "scene_hard_constraints": ["从 novel_genre_config.json 复制，并加本章具体说明"],
    "character_voice_reminders": {
      "席德": "职业病：看UI找缺陷，看数据找异常，情绪出口是动作不是独白",
      "林": "老油条：给信息永远少一半，不解释，'消弭了'和说天气一样平"
    },
    "ai_trace_avoid": ["针对本章的具体风险，不要只写通用的"]
  },

  "opening": { "style": "action|observation|dialogue", "hook": "具体方向", "first_sentence_hint": "第一句的感觉" },

  "shuangdian_nodes": [
    {
      "position_hint": "前600字",
      "type": "systems_insight|bureaucratic_irony|civilization_paradox|designer_reads_structure|kpi_pressure_solved|colleague_friction|probe_immersion",
      "description": "具体发生什么，为什么产生爽感",
      "intensity": 7
    }
  ],

  "dopamine_cycle": { "suppress": "具体困境", "explosion": "反转靠什么", "harvest": "收获+新压力" },

  "cliffhanger": {
    "type": "discovery|reveal|danger|countdown|mirror",
    "content": "具体内容",
    "scene_location": "结尾停在神界哪个位置",
    "next_chapter_hook": "与下章的连接"
  },

  "scene_plan": [
    {
      "scene_number": 1,
      "scene_type": "divine_realm_interior|observation_from_above|dialogue|action",
      "purpose": "叙事功能",
      "length_hint": "0-800字",
      "focus": "重点写什么，要具体到动作和细节",
      "constraint_check": "是否符合scene_hard_constraints"
    }
  ]
}
```

**scene_beats 写法要具体：**
- "林不知道什么时候站到席德背后了"（不是"林出现了"）
- "他把这行注释读了两遍"（不是"他注意到了4.7"）
- 包含物理细节：林"扔"档案（不是"递"），字体颜色是"青绿色苔藓"

**ai_trace_avoid 要针对本章：**
- 不只是"不写感情词汇"
- 要针对本章具体风险，如"耦合度悖论不用'席德意识到'引入——用他盯着那条线然后翻帮助文档"

## 注意事项

1. **窃魏也在写**：不要把文明之轮的逻辑写死进系统底层（director-write.md、skills_core.py 里的触探逻辑必须用 IF/ELSE 条件判断，不能硬编码）
2. **scene_hard_constraints 每章都要填**：这是 writer 防止席德进入人间的唯一防线，省略会出错
3. **novel_constraints 字段必须填完整**：`_format_writing_brief()` 会渲染它注入 writer，不填就不生效
4. **触探退出标记**：必须是具体感官消失，不能写"触探结束了"
5. **林多说了解释性的话** = 需要重写那段对话
6. **并发写作**：多章同时跑会并发写 continuity_ledger.json，可能冲突，单章顺序写更安全
