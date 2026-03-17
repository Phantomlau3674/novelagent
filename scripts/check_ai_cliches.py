#!/usr/bin/env python3
"""
检查并报告 AI 味句式的脚本
"""
import re
from pathlib import Path

AI_CLICHES = [
    (r"不是 [^，,，,]+，是 [^。\.]", "不是 X，是 Y 句式"),
    (r"不是……?而是……?", "不是……而是……句式"),
    (r"换句话说", "解释癖"),
    (r"也就是说", "解释癖"),
    (r"准确地说", "解释癖"),
    (r"更准确地说", "解释癖"),
    (r"这意味着", "解释癖"),
    (r"这说明", "解释癖"),
    (r"他不禁 [感到觉得]", "情绪命名"),
    (r"他感到 [焦虑紧张害怕]", "情绪命名"),
    (r"内心五味杂陈", "情绪命名"),
    (r"眼神复杂", "情绪命名"),
    (r"仿佛凝固", "情绪命名"),
    (r"他明白了", "段尾总结"),
    (r"他终于理解", "段尾总结"),
    (r"此刻他", "段尾总结"),
]

def check_file(filepath: Path) -> list[tuple[int, str, str]]:
    """返回 (行号，问题类型，原句) 列表"""
    issues = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            for pattern, issue_type in AI_CLICHES:
                if re.search(pattern, line):
                    issues.append((line_num, issue_type, line.strip()))
    return issues

def main():
    import sys
    if len(sys.argv) < 2:
        print("用法：python check_ai_cliches.py <markdown 文件>")
        sys.exit(1)

    filepath = Path(sys.argv[1])
    if not filepath.exists():
        print(f"文件不存在：{filepath}")
        sys.exit(1)

    issues = check_file(filepath)
    if not issues:
        print("OK: 未发现 AI 味句式")
        return

    print(f"发现 {len(issues)} 处 AI 味句式：\n")
    for line_num, issue_type, sentence in issues:
        print(f"  第{line_num}行 [{issue_type}]: {sentence[:60]}")

if __name__ == "__main__":
    main()
