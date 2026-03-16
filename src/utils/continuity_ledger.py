from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.models.data_models import ChapterOutline
from src.utils.persistence import NovelStorage

try:
    import jieba
except Exception:  # pragma: no cover - optional runtime fallback
    jieba = None


_TOKEN_RE = re.compile(r"^[A-Za-z0-9_\-\u4e00-\u9fff]+$")
_CHINESE_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_CHAPTER_ID_RE = re.compile(r"^ch_(\d+)$")
_CONFLICT_MARKERS = (
    "军",
    "兵",
    "战",
    "杀",
    "炸",
    "火雷箭",
    "火器",
    "渡河",
    "河阴",
    "堤坝",
    "攻",
    "城",
    "血",
    "尸",
    "清洗",
)

_STOPWORDS = {
    "他们",
    "我们",
    "你们",
    "自己",
    "已经",
    "还是",
    "一个",
    "没有",
    "不能",
    "不是",
    "到了",
    "这时",
    "那里",
    "这里",
    "于是",
    "然后",
    "开始",
    "终于",
    "看着",
    "事情",
    "消息",
    "众人",
    "有人",
    "本章",
    "章节",
    "summary",
    "chapter",
    "scene",
}


class ContinuityLedger:
    """Canonical hard-fact ledger for long-form continuity."""

    def __init__(self, storage: NovelStorage) -> None:
        self.storage = storage

    def load(self, novel_id: str) -> dict[str, Any]:
        raw = self.storage.load_continuity_ledger(novel_id)
        if not isinstance(raw, dict):
            return self._empty_ledger(novel_id)

        raw.setdefault("version", 1)
        raw.setdefault("novel_id", novel_id)
        raw.setdefault("updated_at", "")
        raw.setdefault("chapters", {})
        raw.setdefault("indexes", {})
        raw.setdefault("stats", {})
        if not isinstance(raw["chapters"], dict):
            raw["chapters"] = {}
        if not isinstance(raw["indexes"], dict):
            raw["indexes"] = {}
        if not isinstance(raw["stats"], dict):
            raw["stats"] = {}
        return raw

    def save(self, novel_id: str, ledger: dict[str, Any]) -> None:
        self.storage.save_continuity_ledger(novel_id, ledger)

    def rebuild(
        self,
        novel_id: str,
        outlines: Sequence[ChapterOutline] | None = None,
    ) -> dict[str, Any]:
        ledger = self._empty_ledger(novel_id)
        character_pool = self._build_character_pool(novel_id, outlines)
        outline_by_id = {
            outline.chapter_id: outline for outline in (outlines or []) if outline.chapter_id
        }
        outline_by_number = {
            outline.chapter_number: outline for outline in (outlines or [])
        }

        summaries_dir = self.storage._novel_dir(novel_id) / "summaries"
        for path in sorted(summaries_dir.glob("ch_*.json")):
            chapter_id = path.stem
            chapter_number = self._chapter_number_from_id(chapter_id)
            if chapter_number is None:
                continue

            summary = self.storage.load_summary(novel_id, chapter_id) or {}
            outline = outline_by_id.get(chapter_id) or outline_by_number.get(chapter_number)

            record = self._build_record(
                chapter_id=chapter_id,
                chapter_number=chapter_number,
                title=outline.title if outline else "",
                summary=summary,
                involved_characters=outline.involved_characters if outline else [],
                character_pool=character_pool,
            )
            ledger["chapters"][chapter_id] = record

        self._refresh_indexes(ledger)
        self.save(novel_id, ledger)
        return ledger

    def update_from_summary(
        self,
        novel_id: str,
        chapter_outline: ChapterOutline,
        summary: dict[str, Any] | Any,
    ) -> dict[str, Any]:
        summary_dict = (
            summary.model_dump() if hasattr(summary, "model_dump") else dict(summary or {})
        )
        ledger = self.load(novel_id)
        character_pool = self._unique_preserve_order(
            self._build_character_pool(novel_id)
            + list((ledger.get("indexes", {}).get("character_to_chapters", {}) or {}).keys())
            + list(chapter_outline.involved_characters)
        )
        ledger["chapters"][chapter_outline.chapter_id] = self._build_record(
            chapter_id=chapter_outline.chapter_id,
            chapter_number=chapter_outline.chapter_number,
            title=chapter_outline.title,
            summary=summary_dict,
            involved_characters=chapter_outline.involved_characters,
            character_pool=character_pool,
        )
        self._refresh_indexes(ledger)
        self.save(novel_id, ledger)
        return ledger

    def get_recent_records(
        self,
        novel_id: str,
        before_chapter_number: int,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        ledger = self.load(novel_id)
        chapters = [
            record
            for record in ledger.get("chapters", {}).values()
            if isinstance(record, dict)
            and isinstance(record.get("chapter_number"), int)
            and record["chapter_number"] < before_chapter_number
        ]
        chapters.sort(key=lambda item: item["chapter_number"])
        return chapters[-limit:]

    def find_related_records(
        self,
        novel_id: str,
        chapter_outline: ChapterOutline,
        *,
        exclude_chapters: set[int] | None = None,
        limit: int = 2,
    ) -> list[dict[str, Any]]:
        ledger = self.load(novel_id)
        character_pool = self._unique_preserve_order(
            list((ledger.get("indexes", {}).get("character_to_chapters", {}) or {}).keys())
            + self._build_character_pool(novel_id)
        )
        return self._find_related_records_from_ledger(
            ledger,
            chapter_outline,
            exclude_chapters=exclude_chapters,
            limit=limit,
            character_pool=character_pool,
        )

    def _find_related_records_from_ledger(
        self,
        ledger: dict[str, Any],
        chapter_outline: ChapterOutline,
        *,
        exclude_chapters: set[int] | None = None,
        limit: int = 2,
        character_pool: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        exclude = exclude_chapters or set()
        query_texts = [chapter_outline.title, chapter_outline.summary]
        query_texts.extend(scene.description for scene in chapter_outline.key_scenes[:2])
        query_blob = "\n".join(query_texts)
        query_is_conflict = any(marker in query_blob for marker in _CONFLICT_MARKERS)
        query_characters = {
            token.strip() for token in chapter_outline.involved_characters if str(token).strip()
        }
        query_characters.update(
            character for character in character_pool if character and character in query_blob
        )
        query_keywords = set(
            self._extract_keywords(query_texts, extra_tokens=query_characters, limit=18)
        )

        ranked: list[tuple[int, int, dict[str, Any]]] = []
        for record in ledger.get("chapters", {}).values():
            if not isinstance(record, dict):
                continue
            chapter_number = record.get("chapter_number")
            if (
                not isinstance(chapter_number, int)
                or chapter_number >= chapter_outline.chapter_number
                or chapter_number in exclude
            ):
                continue

            record_characters = set(record.get("characters", []))
            record_keywords = set(record.get("keywords", []))
            char_overlap = len(query_characters & record_characters)
            keyword_overlap = len(query_keywords & record_keywords)
            if char_overlap == 0 and keyword_overlap == 0:
                continue

            score = char_overlap * 5 + keyword_overlap * 3 + min(
                int(record.get("event_weight", 0)),
                4,
            )
            if query_is_conflict:
                score += min(int(record.get("military_weight", 0)), 4)

            hard_fact_text = " ".join(record.get("hard_facts", []))
            if query_characters and any(token in hard_fact_text for token in query_characters):
                score += 2
            if query_keywords and any(token in hard_fact_text for token in query_keywords):
                score += 1

            ranked.append((score, chapter_number, record))

        ranked.sort(key=lambda item: (-item[0], -item[1]))
        return [record for _, _, record in ranked[:limit]]

    def _empty_ledger(self, novel_id: str) -> dict[str, Any]:
        return {
            "version": 1,
            "novel_id": novel_id,
            "updated_at": "",
            "chapters": {},
            "indexes": {
                "character_to_chapters": {},
                "keyword_to_chapters": {},
            },
            "stats": {
                "chapter_count": 0,
                "keyword_count": 0,
                "character_count": 0,
            },
        }

    def _build_character_pool(
        self,
        novel_id: str,
        outlines: Sequence[ChapterOutline] | None = None,
    ) -> list[str]:
        pool: list[str] = []

        characters_raw = self.storage._load_json(
            self.storage._novel_dir(novel_id) / "characters.json"
        ) or {}
        for entry in (characters_raw.get("characters") or {}).values():
            if isinstance(entry, dict):
                pool.extend(self._expand_name_aliases(entry.get("name")))
        for bucket in ("supporting_characters", "antagonists"):
            for entry in characters_raw.get(bucket) or []:
                if isinstance(entry, dict):
                    pool.extend(self._expand_name_aliases(entry.get("name")))

        world_raw = self.storage.load_world_setting(novel_id) or {}
        for figure in world_raw.get("notable_figures") or []:
            if isinstance(figure, dict):
                pool.extend(self._expand_name_aliases(figure.get("name")))
        for faction in world_raw.get("factions") or []:
            if isinstance(faction, dict):
                pool.extend(self._expand_name_aliases(faction.get("leader")))

        for outline in outlines or []:
            pool.extend(
                str(name).strip()
                for name in outline.involved_characters
                if str(name).strip()
            )

        return self._unique_preserve_order(pool)

    def _build_record(
        self,
        *,
        chapter_id: str,
        chapter_number: int,
        title: str,
        summary: dict[str, Any],
        involved_characters: Sequence[str],
        character_pool: Sequence[str] = (),
    ) -> dict[str, Any]:
        core_events = self._normalize_text_list(summary.get("core_events"), limit=3)
        turning_points = self._normalize_text_list(summary.get("turning_points"), limit=2)
        cliffhangers = self._normalize_text_list(summary.get("cliffhangers"), limit=2)
        timeline_events = self._normalize_timeline(summary.get("timeline_events"))
        character_changes = self._normalize_character_changes(summary.get("character_changes"))

        hard_facts: list[str] = []
        for event in core_events[:2]:
            hard_facts.append(self._compact_text(event, 58))
        for point in turning_points[:1]:
            hard_facts.append("转折:" + self._compact_text(point, 52))
        if timeline_events:
            hard_facts.append("时序:" + self._compact_text(timeline_events[-1], 52))
        if not hard_facts and cliffhangers:
            hard_facts.append("钩子:" + self._compact_text(cliffhangers[0], 52))

        source_blob = "\n".join([title] + core_events + turning_points + cliffhangers + timeline_events)
        inferred_characters = [
            character
            for character in character_pool
            if character and character in source_blob
        ]
        characters = self._unique_preserve_order(
            list(involved_characters) + character_changes + inferred_characters
        )[:8]

        keyword_texts = [title] + core_events + turning_points + cliffhangers + timeline_events
        keywords = self._extract_keywords(keyword_texts, extra_tokens=characters, limit=18)
        military_blob = "\n".join([title] + hard_facts + timeline_events)
        military_weight = sum(1 for marker in _CONFLICT_MARKERS if marker in military_blob)

        event_weight = min(
            9,
            len(core_events) + len(turning_points) * 2 + len(timeline_events) * 2 + len(cliffhangers),
        )

        return {
            "chapter_id": chapter_id,
            "chapter_number": chapter_number,
            "title": title,
            "characters": characters,
            "keywords": keywords,
            "hard_facts": hard_facts,
            "open_hooks": cliffhangers,
            "timeline": timeline_events[:2],
            "event_weight": event_weight,
            "military_weight": military_weight,
        }

    def _refresh_indexes(self, ledger: dict[str, Any]) -> None:
        character_to_chapters: defaultdict[str, list[str]] = defaultdict(list)
        keyword_to_chapters: defaultdict[str, list[str]] = defaultdict(list)

        chapters = [
            record
            for record in ledger.get("chapters", {}).values()
            if isinstance(record, dict) and isinstance(record.get("chapter_number"), int)
        ]
        chapters.sort(key=lambda item: item["chapter_number"])

        for record in chapters:
            chapter_id = str(record.get("chapter_id", ""))
            if not chapter_id:
                continue
            for character in record.get("characters", []):
                if chapter_id not in character_to_chapters[character]:
                    character_to_chapters[character].append(chapter_id)
            for keyword in record.get("keywords", []):
                if chapter_id not in keyword_to_chapters[keyword]:
                    keyword_to_chapters[keyword].append(chapter_id)

        ledger["indexes"] = {
            "character_to_chapters": dict(character_to_chapters),
            "keyword_to_chapters": dict(keyword_to_chapters),
        }
        ledger["stats"] = {
            "chapter_count": len(chapters),
            "keyword_count": len(keyword_to_chapters),
            "character_count": len(character_to_chapters),
        }
        ledger["updated_at"] = datetime.now(UTC).isoformat()

    def _normalize_text_list(self, value: Any, *, limit: int = 3) -> list[str]:
        if not isinstance(value, list):
            return []
        result: list[str] = []
        for item in value:
            text = str(item).strip()
            if text:
                result.append(text)
            if len(result) >= limit:
                break
        return result

    def _normalize_timeline(self, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        result: list[str] = []
        for item in value:
            if isinstance(item, dict):
                text = str(item.get("event") or item.get("description") or "").strip()
            else:
                text = str(item).strip()
            if text:
                result.append(text)
        return result[:3]

    def _normalize_character_changes(self, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        names: list[str] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            for key in ("name", "character_name", "character_id"):
                text = str(item.get(key) or "").strip()
                if text:
                    names.append(text)
                    break
        return names

    def _extract_keywords(
        self,
        texts: Iterable[str],
        *,
        extra_tokens: Iterable[str] = (),
        limit: int = 18,
    ) -> list[str]:
        weights: defaultdict[str, int] = defaultdict(int)
        for token in extra_tokens:
            self._add_keyword(weights, str(token), bonus=5)
        for text in texts:
            for token in self._tokenize(str(text)):
                self._add_keyword(weights, token, bonus=1)
        ranked = sorted(weights.items(), key=lambda item: (-item[1], -len(item[0]), item[0]))
        return [token for token, _ in ranked[:limit]]

    def _tokenize(self, text: str) -> list[str]:
        normalized = " ".join(text.split())
        if not normalized:
            return []
        if jieba is not None:
            return list(jieba.lcut(normalized, cut_all=False))
        return re.split(r"[^\w\u4e00-\u9fff]+", normalized)

    def _add_keyword(self, weights: defaultdict[str, int], token: str, *, bonus: int) -> None:
        candidate = token.strip().strip("，。！？；：、（）()《》【】“”‘’\"'")
        if not candidate or candidate in _STOPWORDS:
            return
        if len(candidate) < 2 or candidate.isdigit():
            return
        if not _TOKEN_RE.fullmatch(candidate):
            return
        if _CHINESE_RE.fullmatch(candidate) and len(candidate) > 8:
            return
        weights[candidate] += bonus

    def _chapter_number_from_id(self, chapter_id: str) -> int | None:
        match = _CHAPTER_ID_RE.fullmatch(chapter_id)
        if not match:
            return None
        return int(match.group(1))

    def _compact_text(self, text: str, limit: int = 56) -> str:
        normalized = " ".join(text.split())
        if len(normalized) <= limit:
            return normalized
        return normalized[: limit - 1].rstrip() + "…"

    def _unique_preserve_order(self, items: Iterable[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for item in items:
            value = str(item).strip()
            if not value or value in seen:
                continue
            seen.add(value)
            result.append(value)
        return result

    def _expand_name_aliases(self, raw: Any) -> list[str]:
        text = str(raw or "").strip()
        if not text:
            return []

        candidates = [text]
        for left, right in (("（", "）"), ("(", ")")):
            if left not in text or right not in text:
                continue
            prefix, suffix = text.split(left, 1)
            inside = suffix.rsplit(right, 1)[0]
            if prefix.strip():
                candidates.append(prefix.strip())
            for part in re.split(r"[、/,，]", inside):
                part = part.strip()
                if part:
                    candidates.append(part)

        return [
            candidate
            for candidate in self._unique_preserve_order(candidates)
            if 1 < len(candidate) <= 12
        ]
