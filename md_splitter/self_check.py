"""Post-split quality checks and human-readable timeline summaries."""

from __future__ import annotations

import re

from md_splitter.models import CandidateBreak, Chapter, Document, SplitIssue

DIALOGUE_TAIL_PATTERN = re.compile(r"[“\"「『].{0,60}$")
DIALOGUE_HEAD_PATTERN = re.compile(r"^[”\"」』].{0,60}|^[“\"「『].{0,60}")
ROLL_PATTERN = re.compile(r"(d20|检定|判定|掷骰)")
COMBAT_PATTERN = re.compile(r"(战斗开始|进入战斗|先攻|战斗结束)")
HEADING_LINE_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
SAFE_BREAK_TYPES = {"heading_1", "heading_2", "heading_3", "separator", "blank_run", "time_jump", "location_change"}


def run_self_check(
    chapters: list[Chapter],
    *,
    min_chars: int,
    max_chars: int,
) -> list[SplitIssue]:
    """Inspect chapter boundaries and lengths for obvious split risks."""
    issues: list[SplitIssue] = []

    for chapter in chapters:
        if chapter.char_count < min_chars:
            issues.append(
                SplitIssue(
                    chapter_index=chapter.index,
                    issue_type="too_short",
                    severity="warning",
                    message=f"Chapter length {chapter.char_count} is shorter than min_chars={min_chars}.",
                    recommendation="Merge this chapter with the following chapter unless the result becomes too large.",
                )
            )
        if chapter.char_count > max_chars:
            issues.append(
                SplitIssue(
                    chapter_index=chapter.index,
                    issue_type="too_long",
                    severity="warning",
                    message=f"Chapter length {chapter.char_count} exceeds max_chars={max_chars}.",
                    recommendation="Split this chapter at the next best internal candidate break.",
                )
            )

        if ROLL_PATTERN.search(chapter.content[:120]) and ROLL_PATTERN.search(chapter.content[-120:]):
            issues.append(
                SplitIssue(
                    chapter_index=chapter.index,
                    issue_type="roll_dense_zone",
                    severity="info",
                    message="Chapter begins and ends near roll/check language; verify no resolution was split awkwardly.",
                    recommendation="Prefer moving the boundary to a nearby non-roll candidate break.",
                )
            )
        if COMBAT_PATTERN.search(chapter.content[:120]) and COMBAT_PATTERN.search(chapter.content[-120:]):
            issues.append(
                SplitIssue(
                    chapter_index=chapter.index,
                    issue_type="combat_dense_zone",
                    severity="info",
                    message="Chapter spans combat-heavy language; confirm the break does not interrupt battle flow.",
                    recommendation="Prefer moving the boundary to a nearby non-combat candidate break.",
                )
            )

        expected_title = _first_heading_title(chapter.content)
        if expected_title and (
            chapter.title.startswith("Chapter ")
            or _normalize_title(chapter.title) != _normalize_title(expected_title)
        ):
            issues.append(
                SplitIssue(
                    chapter_index=chapter.index,
                    issue_type="title_mismatch",
                    severity="info",
                    message="Chapter title does not align with the first visible heading in the chapter.",
                    recommendation="Refresh the derived chapter title from the first markdown heading if available.",
                )
            )

    for current, following in zip(chapters, chapters[1:]):
        tail = current.content.rstrip()[-80:]
        head = following.content.lstrip()[:80]
        if DIALOGUE_TAIL_PATTERN.search(tail) or DIALOGUE_HEAD_PATTERN.search(head):
            issues.append(
                SplitIssue(
                    chapter_index=current.index,
                    issue_type="dialogue_boundary_risk",
                    severity="warning",
                    message=(
                        f"Dialogue-like text appears across the boundary between Chapter {current.index} "
                        f"and Chapter {following.index}."
                    ),
                    recommendation="Move the boundary to the nearest safe blank line or heading.",
                )
            )
        if ROLL_PATTERN.search(tail) or ROLL_PATTERN.search(head):
            issues.append(
                SplitIssue(
                    chapter_index=current.index,
                    issue_type="roll_dense_zone",
                    severity="warning",
                    message=f"Roll/check language appears across the boundary between Chapter {current.index} and Chapter {following.index}.",
                    recommendation="Move the boundary away from the roll/check exchange if a safe candidate exists.",
                )
            )
        if COMBAT_PATTERN.search(tail) or COMBAT_PATTERN.search(head):
            issues.append(
                SplitIssue(
                    chapter_index=current.index,
                    issue_type="combat_dense_zone",
                    severity="warning",
                    message=f"Combat language appears across the boundary between Chapter {current.index} and Chapter {following.index}.",
                    recommendation="Move the boundary outside the combat beat if a safe candidate exists.",
                )
            )
        if not _ends_cleanly(tail) and not _starts_new_unit(head):
            issues.append(
                SplitIssue(
                    chapter_index=current.index,
                    issue_type="continuity_boundary_risk",
                    severity="info",
                    message=(
                        f"The boundary between Chapter {current.index} and Chapter {following.index} "
                        "may interrupt a continuous scene or sentence."
                    ),
                    recommendation="Prefer a boundary that follows a finished sentence, heading, or separator.",
                )
            )

    return issues


def apply_auto_fixes(
    document: Document,
    chapters: list[Chapter],
    candidates: list[CandidateBreak],
    issues: list[SplitIssue],
    *,
    min_chars: int,
    ideal_chars: int,
    max_chars: int,
) -> tuple[list[Chapter], list[str]]:
    """Apply conservative boundary-only fixes based on detected issues."""
    boundaries = [chapter.end_offset for chapter in chapters[:-1]]
    notes: list[str] = []

    for issue in sorted(issues, key=lambda item: (item.chapter_index, item.issue_type)):
        index = issue.chapter_index - 1
        if issue.issue_type == "too_short" and index < len(boundaries):
            merged_size = chapters[index].char_count + chapters[index + 1].char_count
            if merged_size <= max(max_chars, ideal_chars * 2):
                removed = boundaries.pop(index)
                notes.append(f"Merged Chapter {issue.chapter_index} into Chapter {issue.chapter_index + 1} at offset {removed}.")
                chapters = _rebuild_chapters(document, boundaries)
        elif issue.issue_type == "too_long" and index < len(chapters):
            chapter = chapters[index]
            split_point = _find_internal_split_point(chapter, candidates, min_chars, ideal_chars)
            if split_point is not None and split_point not in boundaries:
                boundaries.append(split_point)
                boundaries.sort()
                notes.append(f"Inserted secondary split inside Chapter {issue.chapter_index} at offset {split_point}.")
                chapters = _rebuild_chapters(document, boundaries)
        elif issue.issue_type in {"dialogue_boundary_risk", "roll_dense_zone", "combat_dense_zone"} and index < len(boundaries):
            moved = _shift_boundary(
                chapter_index=index,
                chapters=chapters,
                boundaries=boundaries,
                candidates=candidates,
                min_chars=min_chars,
                prefer_forward=issue.issue_type in {"roll_dense_zone", "combat_dense_zone"},
            )
            if moved is not None:
                notes.append(f"Shifted boundary after Chapter {issue.chapter_index} from {moved[0]} to {moved[1]}.")
                chapters = _rebuild_chapters(document, boundaries)

    return chapters, notes


def build_timeline_summary(chapter: Chapter) -> str:
    """Generate a 50-150 char human-readable timeline summary from chapter text."""
    content_lines = [line.strip() for line in chapter.content.splitlines() if line.strip()]
    body_lines = [line for line in content_lines if not line.startswith("#")]
    compact = " ".join(body_lines or content_lines)
    compact = re.sub(r"\s+", " ", compact).strip()
    compact = compact.replace("##", "").replace("###", "").replace("####", "").strip()

    if compact:
        compact = f"本章主要描写{compact}"

    if len(compact) <= 150:
        summary = compact
    else:
        cutoff = compact[:150]
        split_points = [cutoff.rfind(mark) for mark in "。！？.!?；;，,"]
        split_points = [point for point in split_points if point >= 50]
        if split_points:
            summary = cutoff[: max(split_points) + 1]
        else:
            summary = cutoff.rstrip() + "..."

    if len(summary) < 50 and len(compact) > len(summary):
        summary = compact[:50]
    return summary


def _normalize_title(value: str) -> str:
    return value.lstrip("#").strip()


def _first_heading_title(content: str) -> str | None:
    for line in content.splitlines():
        match = HEADING_LINE_PATTERN.match(line.strip())
        if match:
            return match.group(2).strip()
    return None


def _ends_cleanly(text: str) -> bool:
    return text.rstrip().endswith(("。", "！", "？", ".", "!", "?", "”", "」", "』"))


def _starts_new_unit(text: str) -> bool:
    stripped = text.lstrip()
    return stripped.startswith(("#", "-", "*", "“", "\"", "「", "『"))


def _rebuild_chapters(document: Document, boundaries: list[int]) -> list[Chapter]:
    from md_splitter.splitter import RuleSplitter

    splitter = RuleSplitter()
    offsets = [0] + sorted(boundaries) + [len(document.text)]
    chapters: list[Chapter] = []
    for chapter_index, (start_offset, end_offset) in enumerate(zip(offsets, offsets[1:]), start=1):
        chapters.append(
            splitter._build_chapter(
                document=document,
                chapter_index=chapter_index,
                start_offset=start_offset,
                end_offset=end_offset,
                reason="auto_fix_adjusted" if end_offset != len(document.text) else "final_chunk",
            )
        )
    return chapters


def _find_internal_split_point(
    chapter: Chapter,
    candidates: list[CandidateBreak],
    min_chars: int,
    ideal_chars: int,
) -> int | None:
    chapter_start = chapter.start_offset
    chapter_end = chapter.end_offset
    target = chapter_start + ideal_chars
    eligible = [
        candidate
        for candidate in candidates
        if chapter_start + min_chars <= candidate.char_offset <= chapter_end - min_chars
        and candidate.break_type in SAFE_BREAK_TYPES
    ]
    if not eligible:
        return None
    best = min(eligible, key=lambda candidate: abs(candidate.char_offset - target))
    return best.char_offset


def _shift_boundary(
    *,
    chapter_index: int,
    chapters: list[Chapter],
    boundaries: list[int],
    candidates: list[CandidateBreak],
    min_chars: int,
    prefer_forward: bool,
) -> tuple[int, int] | None:
    current_boundary = boundaries[chapter_index]
    left_limit = chapters[chapter_index].start_offset + min_chars
    right_limit = chapters[chapter_index + 1].end_offset - min_chars
    eligible = [
        candidate
        for candidate in candidates
        if left_limit <= candidate.char_offset <= right_limit
        and candidate.char_offset != current_boundary
        and candidate.break_type in SAFE_BREAK_TYPES
    ]
    if not eligible:
        return None

    if prefer_forward:
        eligible.sort(key=lambda candidate: (candidate.char_offset < current_boundary, abs(candidate.char_offset - current_boundary)))
    else:
        eligible.sort(key=lambda candidate: abs(candidate.char_offset - current_boundary))

    new_boundary = eligible[0].char_offset
    boundaries[chapter_index] = new_boundary
    boundaries.sort()
    return current_boundary, new_boundary
