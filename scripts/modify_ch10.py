#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Modify chapter 10 to remove 1793 mention - too early, should be after Ming gamble failure"""

import json

with open('data/novels/wenming_zhilun_001/chapters_1_40_outline.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Modify chapter 10 (index 9)
ch10 = data['chapters'][9]

# Update summary - remove 1793 mention, keep it vague about finding the right intervention point
ch10['summary'] = (
    "席德花了一整个神界工作日做一件事：把前九章积累的所有认知整理成一张结构图。"
    "他在工位上画了很久——不是用仪表盘，是用纸，神界也有纸。路径依赖、耦合度、意义系统、触探局限、"
    "欧洲局的竞争压力、美洲局的沉默——他发现自己画的不是文明史，是一个系统设计的失败案例分析。"
    "然后他发现，他画的图里有一个地方对不上：如果中华文明的问题是路径锁定，"
    "那正确的干预逻辑是在锁定之前插入一个新路径——但那个'精确的时间点'在哪里？"
    "他把这个问题写成一条标注，红色，钉在那张图的右上角。"
)

# Write back
with open('data/novels/wenming_zhilun_001/chapters_1_40_outline.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print('Done: Chapter 10 summary updated - removed premature 1793 mention')
print('1793 will be discovered after the Ming gamble failure (ch103-112)')
