# 《文明之轮》项目说明

- 书名：文明之轮
- 书号：wenming_zhilun_001
- 当前状态：director 模式结构化资产已建立
- 目标体量：10 卷，220 章，80-100 万字

本目录用于给 director_mode 和后续 writer/reviewer pipeline 提供结构化输入。

核心文件：
- world_setting.json：世界观与当前时代设定
- series_architecture.json：系列定位、卷纲、节奏与开篇策略
- outline.json：全书 220 章总纲
- chapters_1_40_outline.json：前 40 章细纲，供开篇阶段直接使用
- characters.json：核心角色库与角色状态
- briefs/ch_001.brief.json ~：章节导演简报

建议启动顺序：
1. 使用 director_mode.activate("wenming_zhilun_001")
2. 从 ch_001.brief.json 开始写第 1 章
3. 章节写完后补 summaries/ 与 continuity ledger