"""Rule-based split engine implementation."""

from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256

from md_splitter.cache import FileCache
from md_splitter.llm_adapter import LiteLLMAdapter
from md_splitter.models import CandidateBreak, Chapter, Document
from md_splitter.prompts import (
    build_break_scoring_prompt,
    build_chapter_summary_prompt,
    build_global_summary_prompt,
    build_outline_reduce_prompt,
)

BREAK_TYPE_PRIORITY = {
    "assistant_turn": 1.02,
    "heading_2": 1.0,
    "heading_1": 0.98,
    "heading_3": 0.92,
    "separator": 0.88,
    "blank_run": 0.72,
    "time_jump": 0.68,
    "location_change": 0.62,
    "combat_signal": 0.35,
    "roll_signal": 0.15,
    "user_turn": 0.05,
}

PREFERRED_BREAK_TYPES = {
    "assistant_turn",
    "heading_1",
    "heading_2",
    "heading_3",
    "separator",
    "time_jump",
    "location_change",
}

ASSISTANT_TURN_PREFIXES = (
    "**gemini:**",
    "**assistant:**",
    "**claude:**",
    "**chatgpt:**",
    "**gpt:**",
    "**ai:**",
    "**模型:**",
    "**助手:**",
)


@dataclass
class RuleSplitter:
    """Choose chapter boundaries from parser-produced candidate breaks."""

    min_chars: int = 6000
    ideal_chars: int = 9000
    max_chars: int = 15000

    def split(
        self,
        document: Document,
        candidates: list[CandidateBreak],
        *,
        start_offset: int = 0,
        start_index: int = 1,
    ) -> list[Chapter]:
        """Split a document into chapters while preserving exact source text."""
        if not document.text or start_offset >= len(document.text):
            return []

        chapters: list[Chapter] = []
        current_start = start_offset
        chapter_index = start_index
        line_offsets = _line_offsets(document.text, document.lines)

        while current_start < len(document.text):
            remaining = len(document.text) - current_start
            if remaining <= self.max_chars:
                chapters.append(
                    self._build_chapter(
                        document=document,
                        chapter_index=chapter_index,
                        start_offset=current_start,
                        end_offset=len(document.text),
                        reason="final_chunk",
                    )
                )
                break

            chosen_break = self._choose_break(document, candidates, current_start)
            if chosen_break is None:
                end_offset = _fallback_break_offset(document.text, current_start, self.max_chars)
                reason = "fallback_newline"
            else:
                end_offset = chosen_break.char_offset
                reason = f"{chosen_break.break_type}: {chosen_break.reason}"

            if end_offset <= current_start:
                end_offset = min(len(document.text), current_start + self.max_chars)
                reason = "forced_max_boundary"

            chapters.append(
                self._build_chapter(
                    document=document,
                    chapter_index=chapter_index,
                    start_offset=current_start,
                    end_offset=end_offset,
                    reason=reason,
                )
            )
            chapter_index += 1
            current_start = end_offset

        return [
            Chapter(
                index=chapter.index,
                title=chapter.title,
                content=chapter.content,
                char_count=chapter.char_count,
                summary=chapter.summary,
                split_reasons=chapter.split_reasons
                + (
                    f"start_line={_line_number_for_offset(line_offsets, chapter.start_offset)}",
                    f"end_line={_line_number_for_offset(line_offsets, chapter.end_offset)}",
                ),
                start_offset=chapter.start_offset,
                end_offset=chapter.end_offset,
            )
            for chapter in chapters
        ]

    def _choose_break(
        self,
        document: Document,
        candidates: list[CandidateBreak],
        current_start: int,
    ) -> CandidateBreak | None:
        lower_bound = current_start + self.min_chars
        upper_bound = min(len(document.text), current_start + self.max_chars)
        overflow_bound = min(
            len(document.text),
            len(document.text),
        )

        eligible_candidates = [
            candidate
            for candidate in candidates
            if lower_bound <= candidate.char_offset <= upper_bound
            and self._is_valid_boundary(document, candidates, current_start, candidate)
        ]
        target_offset = current_start + self.ideal_chars
        preferred_candidates = [
            candidate for candidate in eligible_candidates if self._is_preferred_boundary(candidate)
        ]
        if preferred_candidates:
            return max(
                preferred_candidates,
                key=lambda candidate: self._candidate_score(candidate, target_offset),
            )

        overflow_candidates = [
            candidate
            for candidate in candidates
            if upper_bound < candidate.char_offset <= overflow_bound
            and self._is_preferred_boundary(candidate)
            and self._is_valid_boundary(document, candidates, current_start, candidate)
        ]
        if overflow_candidates:
            return min(
                overflow_candidates,
                key=lambda candidate: (
                    candidate.char_offset - upper_bound,
                    -self._candidate_score(candidate, target_offset),
                ),
            )

        if eligible_candidates:
            return max(
                eligible_candidates,
                key=lambda candidate: self._candidate_score(candidate, target_offset),
            )

        return None

    def _candidate_score(self, candidate: CandidateBreak, target_offset: int) -> float:
        priority = BREAK_TYPE_PRIORITY.get(candidate.break_type, 0.2)
        distance = abs(candidate.char_offset - target_offset)
        distance_penalty = distance / max(self.ideal_chars, 1)
        return (priority * 10) + candidate.confidence - distance_penalty

    def _is_preferred_boundary(self, candidate: CandidateBreak) -> bool:
        return candidate.break_type in PREFERRED_BREAK_TYPES

    def _is_valid_boundary(
        self,
        document: Document,
        candidates: list[CandidateBreak],
        current_start: int,
        candidate: CandidateBreak,
    ) -> bool:
        if candidate.break_type != "assistant_turn":
            if candidate.break_type.startswith("heading_"):
                return not self._heading_belongs_to_first_assistant_reply(
                    document,
                    candidates,
                    current_start,
                    candidate,
                )
            if candidate.break_type == "separator":
                return not self._separator_starts_user_prompt(candidates, candidate)
            return True
        return self._assistant_turn_is_transition(document, candidates, current_start, candidate)

    def _assistant_turn_is_transition(
        self,
        document: Document,
        candidates: list[CandidateBreak],
        current_start: int,
        candidate: CandidateBreak,
    ) -> bool:
        if self._chunk_starts_with_assistant_turn(document, current_start):
            return True

        return any(
            other.break_type == "assistant_turn"
            and current_start < other.char_offset < candidate.char_offset
            for other in candidates
        )

    def _heading_belongs_to_first_assistant_reply(
        self,
        document: Document,
        candidates: list[CandidateBreak],
        current_start: int,
        candidate: CandidateBreak,
    ) -> bool:
        if self._chunk_starts_with_assistant_turn(document, current_start):
            return False

        assistant_offsets = sorted(
            other.char_offset
            for other in candidates
            if other.break_type == "assistant_turn"
            and current_start < other.char_offset < candidate.char_offset
        )
        if len(assistant_offsets) != 1:
            return False
        return (candidate.char_offset - assistant_offsets[0]) <= 120

    def _chunk_starts_with_assistant_turn(self, document: Document, current_start: int) -> bool:
        probe = document.text[current_start : current_start + 200]
        for line in probe.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            lowered = stripped.lower()
            return lowered.startswith(ASSISTANT_TURN_PREFIXES)
        return False

    def _separator_starts_user_prompt(
        self,
        candidates: list[CandidateBreak],
        candidate: CandidateBreak,
    ) -> bool:
        next_user = min(
            (
                other.char_offset
                for other in candidates
                if other.break_type == "user_turn" and candidate.char_offset < other.char_offset <= candidate.char_offset + 80
            ),
            default=None,
        )
        if next_user is None:
            return False
        next_assistant = min(
            (
                other.char_offset
                for other in candidates
                if other.break_type == "assistant_turn" and next_user < other.char_offset <= candidate.char_offset + 500
            ),
            default=None,
        )
        return next_assistant is not None

    def _build_chapter(
        self,
        document: Document,
        chapter_index: int,
        start_offset: int,
        end_offset: int,
        reason: str,
    ) -> Chapter:
        content = document.text[start_offset:end_offset]
        title = _derive_chapter_title(content, chapter_index)
        return Chapter(
            index=chapter_index,
            title=title,
            content=content,
            char_count=len(content),
            summary=None,
            split_reasons=(reason,),
            start_offset=start_offset,
            end_offset=end_offset,
        )


def _derive_chapter_title(content: str, chapter_index: int) -> str:
    first_heading: str | None = None
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            first_heading = stripped.lstrip("#").strip()
            break
    if first_heading:
        return first_heading
    for line in content.splitlines():
        stripped = line.strip()
        if stripped:
            return f"Chapter {chapter_index}"
    return f"Chapter {chapter_index}"


def _line_offsets(text: str, lines: tuple[str, ...]) -> list[int]:
    del lines
    offsets = [0]
    for index, character in enumerate(text):
        if character == "\n":
            offsets.append(index + 1)
    if offsets[-1] != len(text):
        offsets.append(len(text))
    return offsets


def _line_number_for_offset(line_offsets: list[int], offset: int) -> int:
    line_index = bisect_right(line_offsets, offset) - 1
    return max(line_index + 1, 1)


def _fallback_break_offset(text: str, current_start: int, max_chars: int) -> int:
    max_end = min(len(text), current_start + max_chars)
    newline_index = text.rfind("\n", current_start + 1, max_end)
    if newline_index == -1:
        return max_end
    return newline_index + 1


@dataclass
class LLMSplitter(RuleSplitter):
    """Rule splitter enhanced with LLM-generated outline and break scores."""

    adapter: LiteLLMAdapter | None = None
    summary_chunk_chars: int = 4000
    window_chars: int = 5000
    overlap_chars: int = 500
    cache: FileCache | None = None

    def __post_init__(self) -> None:
        self._llm_scores: dict[int, float] = {}
        self._llm_reasons: dict[int, str] = {}
        self._outline: str = ""
        self._stats = {
            "prompt_cache_hits": 0,
            "llm_requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "response_cost": 0.0,
        }

    @property
    def outline(self) -> str:
        return self._outline

    @property
    def stats(self) -> dict[str, float | int]:
        return dict(self._stats)

    def split(
        self,
        document: Document,
        candidates: list[CandidateBreak],
        *,
        start_offset: int = 0,
        start_index: int = 1,
    ) -> list[Chapter]:
        if self.adapter is None:
            return super().split(
                document,
                candidates,
                start_offset=start_offset,
                start_index=start_index,
            )

        self._outline = self.generate_outline(document)
        merged_candidates = self.score_candidates(document, candidates, self._outline)
        chapters = super().split(
            document,
            merged_candidates,
            start_offset=start_offset,
            start_index=start_index,
        )
        return self.summarize_chapters(chapters, self._outline)

    def generate_outline(self, document: Document) -> str:
        if self.adapter is None:
            return ""

        chunks = _chunk_text(document.text, self.summary_chunk_chars)
        chunk_summaries = [
            self._cached_generate(
                "summary_chunk",
                build_global_summary_prompt(chunk),
            ).content.strip()
            for chunk in chunks
            if chunk.strip()
        ]
        if not chunk_summaries:
            return ""
        if len(chunk_summaries) == 1:
            return chunk_summaries[0]

        return self._cached_generate(
            "summary_reduce",
            build_outline_reduce_prompt(chunk_summaries),
        ).content.strip()

    def score_candidates(
        self,
        document: Document,
        candidates: list[CandidateBreak],
        outline: str,
    ) -> list[CandidateBreak]:
        if self.adapter is None:
            return candidates

        line_offsets = _line_offsets(document.text, document.lines)
        aggregated_scores: dict[int, list[float]] = {}
        aggregated_reasons: dict[int, list[str]] = {}
        merged_candidates = {candidate.char_offset: candidate for candidate in candidates}

        for window_start, window_end in _window_ranges(
            len(document.text),
            self.window_chars,
            self.overlap_chars,
        ):
            window_candidates = [
                candidate
                for candidate in merged_candidates.values()
                if window_start <= candidate.char_offset <= window_end
            ]
            if not window_candidates:
                continue

            response = self._cached_generate(
                "score_window",
                build_break_scoring_prompt(
                    outline=outline,
                    window_text=document.text[window_start:window_end],
                    candidates=window_candidates,
                    start_line=_line_number_for_offset(line_offsets, window_start),
                    end_line=_line_number_for_offset(line_offsets, window_end),
                )
            )
            parsed = _parse_scoring_payload(response.content)

            for item in parsed["scores"]:
                char_offset = item.get("char_offset")
                score = item.get("score")
                if not isinstance(char_offset, int) or not isinstance(score, (int, float)):
                    continue
                aggregated_scores.setdefault(char_offset, []).append(float(score))
                if item.get("reason"):
                    aggregated_reasons.setdefault(char_offset, []).append(str(item["reason"]))

            for suggestion in parsed["suggested_breaks"]:
                char_offset = suggestion.get("char_offset")
                line_number = suggestion.get("line_number")
                if not isinstance(char_offset, int) or not isinstance(line_number, int):
                    continue
                if char_offset in merged_candidates:
                    continue
                merged_candidates[char_offset] = CandidateBreak(
                    line_number=line_number,
                    char_offset=char_offset,
                    break_type=str(suggestion.get("break_type") or "llm_suggestion"),
                    confidence=float(suggestion.get("confidence") or 0.5),
                    reason=str(suggestion.get("reason") or "Suggested by LLM"),
                )

        self._llm_scores = {
            char_offset: sum(scores) / len(scores)
            for char_offset, scores in aggregated_scores.items()
        }
        self._llm_reasons = {
            char_offset: reasons[-1]
            for char_offset, reasons in aggregated_reasons.items()
            if reasons
        }

        enriched_candidates: list[CandidateBreak] = []
        for candidate in merged_candidates.values():
            llm_reason = self._llm_reasons.get(candidate.char_offset)
            llm_score = self._llm_scores.get(candidate.char_offset)
            if llm_reason is None and llm_score is None:
                enriched_candidates.append(candidate)
                continue
            suffix_parts = []
            if llm_score is not None:
                suffix_parts.append(f"llm_score={llm_score:.2f}")
            if llm_reason:
                suffix_parts.append(f"llm_reason={llm_reason}")
            enriched_candidates.append(
                CandidateBreak(
                    line_number=candidate.line_number,
                    char_offset=candidate.char_offset,
                    break_type=candidate.break_type,
                    confidence=candidate.confidence,
                    reason=f"{candidate.reason}; {'; '.join(suffix_parts)}",
                )
            )

        enriched_candidates.sort(key=lambda candidate: (candidate.line_number, -candidate.confidence))
        return enriched_candidates

    def _candidate_score(self, candidate: CandidateBreak, target_offset: int) -> float:
        base_score = super()._candidate_score(candidate, target_offset)
        llm_score = self._llm_scores.get(candidate.char_offset)
        if llm_score is None:
            return base_score
        return base_score + llm_score

    def _cached_generate(self, stage: str, prompt: str):
        if self.adapter is None:
            raise RuntimeError("LLM adapter is required for cached generation.")
        if self.cache is None:
            return self.adapter.generate(prompt)

        key = sha256(
            f"{stage}|{self.adapter.config.model}|{prompt}".encode("utf-8")
        ).hexdigest()
        cached = self.cache.get(key)
        if cached is not None:
            from md_splitter.models import LLMResult

            self._stats["prompt_cache_hits"] += 1
            return LLMResult(**cached)

        result = self.adapter.generate(prompt)
        self._stats["llm_requests"] += 1
        self._stats["prompt_tokens"] += result.prompt_tokens or 0
        self._stats["completion_tokens"] += result.completion_tokens or 0
        self._stats["response_cost"] += result.response_cost or 0.0
        self.cache.set(
            key,
            {
                "content": result.content,
                "model": result.model,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
                "response_cost": result.response_cost,
                "finish_reason": result.finish_reason,
            },
        )
        return result

    def summarize_chapters(self, chapters: list[Chapter], outline: str) -> list[Chapter]:
        if self.adapter is None:
            return chapters

        summarized: list[Chapter] = []
        for chapter in chapters:
            prompt = build_chapter_summary_prompt(chapter.title, outline, chapter.content)
            summary = self._cached_generate("chapter_summary", prompt).content.strip()
            summarized.append(
                Chapter(
                    index=chapter.index,
                    title=chapter.title,
                    content=chapter.content,
                    char_count=chapter.char_count,
                    summary=summary,
                    split_reasons=chapter.split_reasons,
                    start_offset=chapter.start_offset,
                    end_offset=chapter.end_offset,
                )
            )
        return summarized


@dataclass
class FastLLMSplitter(LLMSplitter):
    """Fast LLM-assisted splitter that skips full-document summarization work."""

    def split(
        self,
        document: Document,
        candidates: list[CandidateBreak],
        *,
        start_offset: int = 0,
        start_index: int = 1,
    ) -> list[Chapter]:
        if self.adapter is None:
            return super(LLMSplitter, self).split(
                document,
                candidates,
                start_offset=start_offset,
                start_index=start_index,
            )

        self._outline = ""
        self._llm_scores = {}
        self._llm_reasons = {}
        chapters: list[Chapter] = []
        current_start = start_offset
        chapter_index = start_index
        line_offsets = _line_offsets(document.text, document.lines)

        while current_start < len(document.text):
            remaining = len(document.text) - current_start
            if remaining <= self.max_chars:
                chapters.append(
                    self._build_chapter(
                        document=document,
                        chapter_index=chapter_index,
                        start_offset=current_start,
                        end_offset=len(document.text),
                        reason="final_chunk",
                    )
                )
                break

            chosen_break = self._choose_break_fast(
                document,
                candidates,
                current_start,
                line_offsets,
            )
            if chosen_break is None:
                end_offset = _fallback_break_offset(document.text, current_start, self.max_chars)
                reason = "fallback_newline"
            else:
                end_offset = chosen_break.char_offset
                reason = f"{chosen_break.break_type}: {chosen_break.reason}"

            if end_offset <= current_start:
                end_offset = min(len(document.text), current_start + self.max_chars)
                reason = "forced_max_boundary"

            chapters.append(
                self._build_chapter(
                    document=document,
                    chapter_index=chapter_index,
                    start_offset=current_start,
                    end_offset=end_offset,
                    reason=reason,
                )
            )
            chapter_index += 1
            current_start = end_offset

        return [
            Chapter(
                index=chapter.index,
                title=chapter.title,
                content=chapter.content,
                char_count=chapter.char_count,
                summary=None,
                split_reasons=chapter.split_reasons
                + (
                    f"start_line={_line_number_for_offset(line_offsets, chapter.start_offset)}",
                    f"end_line={_line_number_for_offset(line_offsets, chapter.end_offset)}",
                ),
                start_offset=chapter.start_offset,
                end_offset=chapter.end_offset,
            )
            for chapter in chapters
        ]

    def _choose_break_fast(
        self,
        document: Document,
        candidates: list[CandidateBreak],
        current_start: int,
        line_offsets: list[int],
    ) -> CandidateBreak | None:
        eligible_candidates = [
            candidate
            for candidate in candidates
            if current_start + self.min_chars <= candidate.char_offset <= current_start + self.max_chars
        ]
        if not eligible_candidates:
            return None

        window_end = min(len(document.text), current_start + self.max_chars + self.overlap_chars)
        response = self._cached_generate(
            "fast_score_window",
            build_break_scoring_prompt(
                outline="快速模式：无全局摘要，请仅根据当前窗口判断最自然的章节边界。",
                window_text=document.text[current_start:window_end],
                candidates=eligible_candidates,
                start_line=_line_number_for_offset(line_offsets, current_start),
                end_line=_line_number_for_offset(line_offsets, window_end),
            ),
        )
        parsed = _parse_scoring_payload(response.content)
        self._llm_scores = {
            int(item["char_offset"]): float(item["score"])
            for item in parsed["scores"]
            if isinstance(item.get("char_offset"), int) and isinstance(item.get("score"), (int, float))
        }
        self._llm_reasons = {
            int(item["char_offset"]): str(item["reason"])
            for item in parsed["scores"]
            if isinstance(item.get("char_offset"), int) and item.get("reason")
        }

        target_offset = current_start + self.ideal_chars
        return max(
            eligible_candidates,
            key=lambda candidate: self._candidate_score(candidate, target_offset),
        )


def _chunk_text(text: str, chunk_chars: int) -> list[str]:
    if chunk_chars <= 0:
        return [text]
    return [text[index : index + chunk_chars] for index in range(0, len(text), chunk_chars)]


def _window_ranges(total_chars: int, window_chars: int, overlap_chars: int) -> list[tuple[int, int]]:
    if total_chars <= 0:
        return []
    if window_chars <= 0:
        return [(0, total_chars)]

    ranges: list[tuple[int, int]] = []
    step = max(window_chars - overlap_chars, 1)
    start = 0
    while start < total_chars:
        end = min(total_chars, start + window_chars)
        ranges.append((start, end))
        if end >= total_chars:
            break
        start += step
    return ranges


def _parse_scoring_payload(content: str) -> dict[str, list[dict[str, object]]]:
    try:
        payload = json.loads(_extract_json_payload(content))
    except json.JSONDecodeError:
        return {"scores": [], "suggested_breaks": []}

    if not isinstance(payload, dict):
        return {"scores": [], "suggested_breaks": []}

    scores = payload.get("scores", [])
    suggestions = payload.get("suggested_breaks", [])
    return {
        "scores": scores if isinstance(scores, list) else [],
        "suggested_breaks": suggestions if isinstance(suggestions, list) else [],
    }


def _extract_json_payload(content: str) -> str:
    stripped = content.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return "{}"
    return stripped[start : end + 1]
