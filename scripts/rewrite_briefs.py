"""One-time script to rewrite ch_001 and ch_002 briefs for wenming_zhilun_001."""
import json
from pathlib import Path

BRIEFS_DIR = Path("data/novels/wenming_zhilun_001/briefs")
BRIEFS_DIR.mkdir(parents=True, exist_ok=True)

ch1 = {
    "chapter_number": 1,
    "chapter_title": "最后一局",
    "target_word_count": 3500,
    "target_tension": 8,
    "narrative_rhythm": {
        "position": "opening",
        "reasoning": "第一章=读者决定追不追更的生死章。必须用事件链拽着走，不许停下来讲道理。"
    },
    "opening": {
        "style": "crisis",
        "hook": "舞台上，席德的手指失去知觉。他还剩最后三分钟演示时间，还剩最后一口气。",
        "first_sentence_hint": "第一句=身体症状+即时危险。不要公司背景，不要人生回忆。"
    },
    "scene_plan": [
        {
            "scene": 1,
            "purpose": "舞台崩溃——席德演示到一半身体失控，但他拒绝停下",
            "length": "0-800字",
            "focus": "身体和意志的对抗，同事老陈在台下发现异常，递暗号"
        },
        {
            "scene": 2,
            "purpose": "强撑演示——用一个关键演示片段（乌鲁克城邦崩溃模拟）让读者看到主角脑力，穿插身体恶化的打断",
            "length": "800-1800字",
            "focus": "每讲200字理论就被一次身体症状打断。老陈起身要上台拦他，被席德一个眼神挡回去"
        },
        {
            "scene": 3,
            "purpose": "倒下——心脏炸开，倒台。但最后一眼看见屏幕异变",
            "length": "1800-2600字",
            "focus": "从第三人称贴近切到几乎第一视角的崩溃感。老陈冲上台、呼叫急救、其他人的反应都要写"
        },
        {
            "scene": 4,
            "purpose": "意识拉入——不是慢慢飘，是被猛拽进去。短暂看到光脉，然后直接有声音叫他名字",
            "length": "2600-3500字",
            "focus": "光脉描写不超过300字。最后500字=录用司的声音出现+席德被拖向某处+结尾钩子"
        }
    ],
    "shuangdian_nodes": [
        {"position_hint": "前300字", "type": "crisis", "description": "手指失去知觉，PPT翻页翻不动，台下有人注意到了", "intensity": 7},
        {"position_hint": "800-1200字", "type": "reveal", "description": "乌鲁克城邦演示——祭司垄断水文数据导致崩溃，信息阻塞比天灾早两代人。台下安静了，有人开始认真听", "intensity": 7},
        {"position_hint": "1800-2200字", "type": "collapse", "description": "心脏炸裂，倒下。老陈冲上来托住他，旁边人在喊叫120", "intensity": 9},
        {"position_hint": "3200-3500字", "type": "mystery", "description": "光脉中传来声音——不是回声，是有人在叫名字，像面试通知", "intensity": 8}
    ],
    "micro_hooks": [
        {"position": "200字", "event": "手指发麻翻不动PPT，老陈在台下递暗号", "effect": "读者担心他会不会当场出事"},
        {"position": "600字", "event": "视野边缘发黑，但他咬牙切到下一页", "effect": "意志力展示"},
        {"position": "1200字", "event": "台下投资人原本在玩手机，听到乌鲁克模拟突然抬头", "effect": "读者确认主角真有货"},
        {"position": "1600字", "event": "老陈站起来要上台，席德用最后的力气摇头", "effect": "人际张力"},
        {"position": "2200字", "event": "倒台，老陈接住，观众尖叫", "effect": "危机顶点"},
        {"position": "2800字", "event": "意识坠落中，屏幕上的文明树异常亮起", "effect": "超自然介入"},
        {"position": "3300字", "event": "黑暗中有声音叫出他的名字和编号", "effect": "悬念——谁在叫他？"}
    ],
    "dopamine_cycle": {
        "suppress": "身体在极限，随时会倒，但他还在撑",
        "explosion": "乌鲁克演示让读者看到这人脑子有多强",
        "harvest": "他倒了，但意识没灭，被某种更大的东西接住了——这个人不会白死"
    },
    "cliffhanger": {
        "type": "summons",
        "content": "黑暗里，一个没有温度的声音：席德，三级架构师，文明模拟项目，收录确认。请前往评估厅。",
        "next_chapter_hook": "第2章直接进录用司面试。"
    },
    "information_asymmetry": [
        {"who_knows": "席德", "who_doesnt": "观众和老陈", "what": "他知道自己要死了，三个月前的体检报告他撕了", "tension_effect": "隐瞒赌命感"},
        {"who_knows": "读者", "who_doesnt": "席德", "what": "屏幕异变不是幻觉，是真正的收录", "tension_effect": "读者领先主角半步"}
    ],
    "sensory_focus": {
        "primary": "手指发麻、胸口绞痛、视野发黑",
        "secondary": "舞台白光刺眼、PPT翻页的嗒嗒声、掌声变闷",
        "tactile": "冷汗贴背、指甲刮金属讲台的刺耳声、老陈的手抓住肩膀"
    },
    "foreshadowing": {
        "plant": [
            "席德设计的文明之轮——后文会发现它和神界结构是镜像",
            "他撕掉体检报告——职业习惯是看系统不看自己，这个缺陷会延续到神界",
            "老陈的暗号和冲上台——这个人后文不会再出现，但他代表席德在人间最后的联系"
        ],
        "payoff": []
    },
    "character_notes": {
        "席德": {
            "current_state": "濒死但拒绝停下，理性到最后一秒",
            "voice": "克制、自嘲、不煽情。内心活动短促像debug日志",
            "goal": "把最后一段演示讲完——这是他七年的作品"
        },
        "老陈": {
            "current_state": "台下焦急，看出席德不对劲",
            "voice": "不说话，用动作表达（暗号、站起来、冲上台）",
            "goal": "阻止席德继续，但被拒绝"
        }
    },
    "ai_trace_avoidance": [
        "演示内容只讲乌鲁克一个案例，不要变成文明理论讲座",
        "身体崩溃用具体症状写（手指麻、视野黑、铁锈味），不要用形容词堆",
        "光脉出现不超过300字，不要变成第二个观光场景",
        "不要出现「这意味着」「他意识到」「此刻他明白」",
        "老陈是活人不是道具，他的反应必须具体"
    ],
    "hard_constraints": [
        "文明之轮的演示内容只用乌鲁克城邦一个案例，不超过400字",
        "光脉/收录描写不超过300字，不要展开七条光脉",
        "全章必须有至少2个活人互动（席德+老陈，席德+录用司声音）",
        "不准连续3段纯思考"
    ],
    "style_anchor": {
        "description": "对标节奏——短句主导、动作密集、感官嵌在动作里、不停顿讲道理",
        "sample": "席德的手指在触控板上滑了一下。不是失误，是发麻。冷汗顺着脊背往下淌。他听见自己的心跳在耳膜里擂鼓——节奏全乱了。舞台灯光白得刺眼。他开口，声音竟比预想的稳。台下黑压压一片，前排是高管和投资人。再往后他看不清了，视野边缘开始发暗。"
    }
}

ch2 = {
    "chapter_number": 2,
    "chapter_title": "录用司",
    "target_word_count": 3200,
    "target_tension": 8,
    "narrative_rhythm": {
        "position": "opening",
        "reasoning": "第二章=建立新世界规则，但必须通过对抗和选择来展示，不是观光。"
    },
    "opening": {
        "style": "disorientation",
        "hook": "席德被摔在一个硬质平面上。不是虚无的漂浮，是实实在在的、后脑勺撞地板的疼。",
        "first_sentence_hint": "第一句=物理冲击+疼痛。他到了一个有实体的地方。"
    },
    "scene_plan": [
        {
            "scene": 1,
            "purpose": "着陆+环境——席德摔进录用司评估厅，发现自己有了某种半透明的身体。房间像审讯室不像天堂",
            "length": "0-600字",
            "focus": "具体环境细节（光源、墙面材质、温度）、他试图站起来的动作、发现手能穿透某些东西但碰到其他东西是实心的"
        },
        {
            "scene": 2,
            "purpose": "考官出现——不是慈祥引导者，更像公务员。冷淡、高效、有点不耐烦",
            "length": "600-1600字",
            "focus": "对话为主。考官念他的档案（名字、来源、收录原因），态度像在处理第10万个同类案件。席德试图提问，被打断"
        },
        {
            "scene": 3,
            "purpose": "规则揭示+选择——考官给出两个选项，席德必须当场选一个。每个选项都有代价",
            "length": "1600-2600字",
            "focus": "选项的具体内容通过对话逐步揭示，不能一次性倒出来。席德追问细节时暴露了他的分析师本能，考官态度微变"
        },
        {
            "scene": 4,
            "purpose": "选择后果——席德做出选择，立刻被送往下一站。途中短暂瞥见光脉全景（200字以内）",
            "length": "2600-3200字",
            "focus": "选择后考官说了一句暗示性的话（信息差），然后席德被传送。结尾=他落地的新环境的第一个感官印象"
        }
    ],
    "shuangdian_nodes": [
        {"position_hint": "前200字", "type": "shock", "description": "后脑勺撞地板，有痛觉=这里不是虚无", "intensity": 7},
        {"position_hint": "800-1200字", "type": "confrontation", "description": "考官冷淡念档案，席德第一次听到自己被定义为三级架构师、收录理由是捎带", "intensity": 7},
        {"position_hint": "1800-2200字", "type": "choice", "description": "两个选项都不完美，席德必须在信息不完整的情况下赌一把", "intensity": 9},
        {"position_hint": "3000-3200字", "type": "mystery", "description": "考官临别说了句预期之外的话，暗示席德的情况不只是捎带", "intensity": 8}
    ],
    "micro_hooks": [
        {"position": "100字", "event": "后脑勺撞地板，发现有痛觉", "effect": "新规则——这个地方有物理性"},
        {"position": "400字", "event": "手穿透了墙但碰到桌子是实心的", "effect": "规则不一致——什么能碰什么不能碰？"},
        {"position": "700字", "event": "考官突然出现，没有门打开的声音", "effect": "对方的能力维度"},
        {"position": "1200字", "event": "考官说收录理由是捎带，不是征召", "effect": "席德的地位比他以为的低"},
        {"position": "1800字", "event": "提出两个选项，A有明确代价，B代价未知", "effect": "选择压力"},
        {"position": "2400字", "event": "席德追问时考官第一次停顿，表情变了一瞬", "effect": "考官知道什么不说？"},
        {"position": "3100字", "event": "落地新环境——一个意想不到的地方", "effect": "下章悬念"}
    ],
    "dopamine_cycle": {
        "suppress": "被当成低级收录品处理，一切被动",
        "explosion": "席德追问选项细节时展露分析能力，考官态度微变",
        "harvest": "他做出了选择——可能是对的也可能是错的，但他主动了"
    },
    "cliffhanger": {
        "type": "arrival",
        "content": "传送结束。席德睁眼，看到的不是他预想中的任何东西。脚下是泥土。头顶是星空。远处有火光和人声。活人的人声。",
        "next_chapter_hook": "第3章——他被扔进了某个真实的文明里。"
    },
    "information_asymmetry": [
        {"who_knows": "考官", "who_doesnt": "席德", "what": "席德的文明之轮原型机为什么会触发收录协议——不是偶然", "tension_effect": "考官临别那句话暗示了这一点"},
        {"who_knows": "读者", "who_doesnt": "席德", "what": "他选的那个选项可能比他以为的凶险得多", "tension_effect": "选择后果的悬念"}
    ],
    "sensory_focus": {
        "primary": "后脑勺的痛、地板的冰冷、半透明身体的违和感",
        "secondary": "房间的光没有光源但均匀得不自然、考官的声音没有回音",
        "tactile": "桌面是实心的但墙壁手能穿过、传送时全身像被挤过一根管子"
    },
    "foreshadowing": {
        "plant": [
            "考官说的捎带理由——后文会揭示真正原因",
            "两个选项——落选的那个选项之后会被另一个角色选择",
            "考官临别暗示——后文会回扣"
        ],
        "payoff": []
    },
    "character_notes": {
        "席德": {
            "current_state": "刚到陌生环境，警惕但不慌。职业习惯驱使他先理解规则",
            "voice": "冷静追问、不卑不亢、偶尔冷幽默",
            "goal": "搞清楚规则、搞清楚自己的处境、做出最优选择"
        },
        "考官": {
            "current_state": "例行公事的巡值员，处理过无数案件",
            "voice": "公文腔、冷淡、偶尔被席德的问题引起兴趣",
            "goal": "完成评估流程、判定去向"
        }
    },
    "ai_trace_avoidance": [
        "光脉描写不超过200字，只在传送途中一闪而过",
        "不要让考官长篇解释世界观。信息通过对话互动透出来，不要灌",
        "选项内容不要一次性说完，要席德追问才逐步揭示",
        "不要写席德在那分析来分析去。他分析=他开口问考官=外部对话",
        "环境描写嵌在动作里（他站起来→发现手穿透墙），不要单独描写段"
    ],
    "hard_constraints": [
        "光脉/虚空描写合计不超过200字",
        "全章至少60%是对话或含对话的段落",
        "考官不能主动解释超过3句，其余靠席德追问",
        "选择必须在章内做出，不留到下章"
    ],
    "style_anchor": {
        "description": "对标节奏——对话主导、节奏快、问答推进、不停下来描写",
        "sample": "「席德，三级架构师。收录理由：原型机紧急协议，捎带。」考官的声音平直，像在念第一万份档案。席德站直了。膝盖还在发软。「捎带是什么意思？」「字面意思。你不是目标，你是附带品。」「那目标是什么？」考官抬了一下眼皮。这是他第一次正眼看席德。"
    }
}

(BRIEFS_DIR / "ch_001.brief.json").write_text(
    json.dumps(ch1, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("ch_001 brief written OK")

(BRIEFS_DIR / "ch_002.brief.json").write_text(
    json.dumps(ch2, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("ch_002 brief written OK")
