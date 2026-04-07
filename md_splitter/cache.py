"""Simple file-based cache for expensive LLM responses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from md_splitter.models import Chapter


class FileCache:
    """Persist JSON-serializable payloads on disk by key."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        path = self._path_for_key(key)
        if not path.exists():
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, key: str, value: Any) -> None:
        path = self._path_for_key(key)
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _path_for_key(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"


class DocumentSplitCache:
    """Stores prior full-document split snapshots for prefix reuse."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir / "documents"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.last_prefix_hit_chars = 0
        self.last_reused_chapters = 0

    def save_snapshot(self, text: str, chapters: list[Chapter]) -> None:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{digest}.json"
        payload = {
            "text": text,
            "chapters": [
                {
                    "index": chapter.index,
                    "title": chapter.title,
                    "char_count": chapter.char_count,
                    "summary": chapter.summary,
                    "split_reasons": list(chapter.split_reasons),
                    "start_offset": chapter.start_offset,
                    "end_offset": chapter.end_offset,
                }
                for chapter in chapters
            ],
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def find_longest_prefix_hit(self, text: str) -> dict[str, Any] | None:
        best_hit: dict[str, Any] | None = None
        best_length = -1
        for path in self.cache_dir.glob("*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            cached_text = payload.get("text", "")
            if isinstance(cached_text, str) and cached_text and text.startswith(cached_text):
                if len(cached_text) > best_length:
                    best_hit = payload
                    best_length = len(cached_text)
        if best_hit is None:
            self.last_prefix_hit_chars = 0
            self.last_reused_chapters = 0
        else:
            self.last_prefix_hit_chars = len(best_hit["text"])
            self.last_reused_chapters = len(best_hit.get("chapters", []))
        return best_hit
