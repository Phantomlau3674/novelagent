from __future__ import annotations

import json
import re
from pathlib import Path

from src.models.data_models import ChapterOutline


SEGMENTED_OUTLINE_PATTERN = re.compile(r"chapters_(\d+)_(\d+)_outline\.json$")
LEGACY_SOURCE_PRIORITY = [
    "outline_mega_200.json",
    "outline_expanded.json",
    "outline.json",
]


def _strip_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def _parse_people(raw: str) -> list[str]:
    parts = re.split(r"[，、；\s]+", raw)
    out = []
    for part in parts:
        value = part.strip()
        if value and len(value) <= 30:
            out.append(value)
    return out


def _extract_raw_chapters(data: object) -> list[dict]:
    chapters: list[dict] = []
    if not isinstance(data, dict):
        return chapters

    direct = data.get("chapters")
    if isinstance(direct, list):
        chapters.extend(ch for ch in direct if isinstance(ch, dict))

    volumes = data.get("volumes")
    if isinstance(volumes, list):
        for volume in volumes:
            if not isinstance(volume, dict):
                continue
            vol_chapters = volume.get("chapters")
            if isinstance(vol_chapters, list):
                chapters.extend(ch for ch in vol_chapters if isinstance(ch, dict))

    return chapters


def _iter_outline_paths(novel_dir: Path) -> list[Path]:
    segmented: list[tuple[int, int, Path]] = []
    for path in novel_dir.glob("chapters_*_outline.json"):
        match = SEGMENTED_OUTLINE_PATTERN.fullmatch(path.name)
        if not match:
            continue
        start = int(match.group(1))
        end = int(match.group(2))
        if start > end:
            continue
        segmented.append((start, end, path))

    # Prefer broader ranges first for the same start, so 1-40 wins over 1-20.
    segmented.sort(key=lambda item: (item[0], -item[1], item[2].name))

    ordered = [path for _, _, path in segmented]
    ordered.extend(novel_dir / name for name in LEGACY_SOURCE_PRIORITY)
    return ordered


def _load_outline_json(path: Path) -> tuple[dict | None, str]:
    raw = path.read_text(encoding="utf-8")
    text = _strip_fence(raw)
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data, text
    except Exception:
        pass
    return None, text


def load_outline_payload_for_novel(novel_dir: Path) -> dict | None:
    merged: list[dict] = []
    seen_numbers: set[int] = set()

    for path in _iter_outline_paths(novel_dir):
        if not path.exists():
            continue
        data, _ = _load_outline_json(path)
        if data is None:
            continue
        for chapter in _extract_raw_chapters(data):
            number = chapter.get("chapter_number") or chapter.get("章节序号")
            if not isinstance(number, int) or number in seen_numbers:
                continue
            merged.append(chapter)
            seen_numbers.add(number)

    if not merged:
        return None

    merged.sort(key=lambda ch: ch.get("chapter_number") or ch.get("章节序号") or 0)
    return {"chapters": merged}


def _outline_from_dict(data: object) -> list[ChapterOutline]:
    outlines: list[ChapterOutline] = []
    if not isinstance(data, dict):
        return outlines

    for chapter in _extract_raw_chapters(data):
        num = chapter.get("chapter_number") or chapter.get("章节序号")
        title = chapter.get("title") or chapter.get("标题") or ""
        if not isinstance(num, int) or not title:
            continue

        summary = (
            chapter.get("summary")
            or chapter.get("核心事件")
            or chapter.get("core_thrill")
            or ""
        )
        people = chapter.get("involved_characters") or chapter.get("出场人物") or []
        cliffhanger = chapter.get("cliffhanger") or chapter.get("鍗￠挬") or ""
        tone = chapter.get("tone") or chapter.get("椋庢牸") or ""
        if isinstance(people, str):
            people = _parse_people(people)
        if not isinstance(people, list):
            people = []

        outlines.append(
            ChapterOutline(
                chapter_id=f"ch_{num:03d}",
                chapter_number=num,
                title=str(title),
                summary=str(summary),
                cliffhanger=str(cliffhanger),
                tone=str(tone),
                involved_characters=[str(x) for x in people if str(x).strip()],
            )
        )

    return outlines


def _outline_from_text(text: str) -> list[ChapterOutline]:
    outlines: list[ChapterOutline] = []
    pattern = re.compile(r'"(?:chapter_number|章节序号)"\s*:\s*(\d+).*?"(?:title|标题)"\s*:\s*"([^"]+)"', re.S)

    for match in pattern.finditer(text):
        num = int(match.group(1))
        title = match.group(2).strip()
        window = text[match.start() : min(len(text), match.start() + 1200)]

        summary = ""
        for key in ["summary", "核心事件", "core_thrill"]:
            summary_match = re.search(rf'"{key}"\s*:\s*"([^"]*)"', window)
            if summary_match:
                summary = summary_match.group(1).strip()
                break

        cliffhanger = ""
        cliffhanger_match = re.search(r'"(?:cliffhanger|鍗￠挬)"\s*:\s*"([^"]*)"', window)
        if cliffhanger_match:
            cliffhanger = cliffhanger_match.group(1).strip()

        tone = ""
        tone_match = re.search(r'"(?:tone|椋庢牸)"\s*:\s*"([^"]*)"', window)
        if tone_match:
            tone = tone_match.group(1).strip()

        people: list[str] = []
        people_match = re.search(r'"(?:出场人物|involved_characters)"\s*:\s*"([^"]*)"', window)
        if people_match:
            people = _parse_people(people_match.group(1))

        outlines.append(
            ChapterOutline(
                chapter_id=f"ch_{num:03d}",
                chapter_number=num,
                title=title,
                summary=summary,
                cliffhanger=cliffhanger,
                tone=tone,
                involved_characters=people,
            )
        )

    return outlines


def load_outlines_for_novel(novel_dir: Path) -> list[ChapterOutline]:
    payload = load_outline_payload_for_novel(novel_dir)
    if payload:
        outlines = _outline_from_dict(payload)
        if outlines:
            return sorted(outlines, key=lambda item: item.chapter_number)

    for path in _iter_outline_paths(novel_dir):
        if not path.exists():
            continue
        _, text = _load_outline_json(path)
        outlines = _outline_from_text(text)
        if outlines:
            return sorted(outlines, key=lambda item: item.chapter_number)

    return []
