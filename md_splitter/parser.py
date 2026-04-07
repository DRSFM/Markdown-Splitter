"""Markdown parser implementation."""

from __future__ import annotations

import re
from pathlib import Path

from md_splitter.models import CandidateBreak, Document

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
SEPARATOR_PATTERN = re.compile(r"^(?:-{3,}|\*{3,}|={3,})\s*$")
TIME_JUMP_PATTERN = re.compile(r"(第二天|次日|清晨|几小时后|过了一段时间)")
LOCATION_CHANGE_PATTERN = re.compile(r"(来到|进入|回到|前往)")
ROLL_PATTERN = re.compile(r"(d20|检定|判定|掷骰)")
COMBAT_PATTERN = re.compile(r"(战斗开始|进入战斗|先攻|战斗结束)")
USER_TURN_PATTERN = re.compile(r"^\*\*(?:You|User|用户|提问者)\:\*\*\s*$", re.IGNORECASE)
ASSISTANT_TURN_PATTERN = re.compile(
    r"^\*\*(?:Gemini|Assistant|Claude|ChatGPT|GPT|AI|模型|助手)\:\*\*\s*$",
    re.IGNORECASE,
)


def analyze_markdown(path: Path, *, encoding: str = "auto") -> tuple[Document, list[CandidateBreak]]:
    """Read a markdown file and produce basic candidate break signals."""
    text, resolved_encoding = read_markdown_text(path, encoding=encoding)
    lines = tuple(text.splitlines())
    document = Document(
        path=path,
        text=text,
        lines=lines,
        char_count=len(text),
        encoding=resolved_encoding,
    )
    candidates = _collect_candidate_breaks(text)
    return document, candidates


def read_markdown_text(path: Path, *, encoding: str = "auto") -> tuple[str, str]:
    """Read markdown text with explicit or auto-detected encoding."""
    raw = path.read_bytes()
    if encoding != "auto":
        return raw.decode(encoding), encoding

    for candidate_encoding in ("utf-8", "utf-8-sig", "gbk"):
        try:
            return raw.decode(candidate_encoding), candidate_encoding
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("auto", raw, 0, 1, "Unable to decode file with utf-8/utf-8-sig/gbk")


def _collect_candidate_breaks(text: str) -> list[CandidateBreak]:
    candidates: list[CandidateBreak] = []
    lines_with_endings = tuple(text.splitlines(keepends=True))
    char_offset = 0
    blank_run_start: int | None = None
    blank_run_length = 0
    line_offsets: list[int] = []

    for index, raw_line in enumerate(lines_with_endings, start=1):
        line_offsets.append(char_offset)
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()

        heading_match = HEADING_PATTERN.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2)
            candidates.append(
                CandidateBreak(
                    line_number=index,
                    char_offset=char_offset,
                    break_type=f"heading_{level}",
                    confidence=max(0.95 - ((level - 1) * 0.1), 0.5),
                    reason=f"Markdown heading detected: {title}",
                )
            )

        if SEPARATOR_PATTERN.match(line):
            candidates.append(
                CandidateBreak(
                    line_number=index,
                    char_offset=char_offset,
                    break_type="separator",
                    confidence=0.88,
                    reason="Markdown separator detected",
                )
            )

        if USER_TURN_PATTERN.match(stripped):
            candidates.append(
                CandidateBreak(
                    line_number=index,
                    char_offset=char_offset,
                    break_type="user_turn",
                    confidence=0.7,
                    reason="User turn marker detected",
                )
            )

        if ASSISTANT_TURN_PATTERN.match(stripped):
            candidates.append(
                CandidateBreak(
                    line_number=index,
                    char_offset=char_offset,
                    break_type="assistant_turn",
                    confidence=0.97,
                    reason="Assistant turn marker detected",
                )
            )

        if TIME_JUMP_PATTERN.search(line):
            candidates.append(
                CandidateBreak(
                    line_number=index,
                    char_offset=char_offset,
                    break_type="time_jump",
                    confidence=0.72,
                    reason="Possible time transition signal",
                )
            )

        if LOCATION_CHANGE_PATTERN.search(line):
            candidates.append(
                CandidateBreak(
                    line_number=index,
                    char_offset=char_offset,
                    break_type="location_change",
                    confidence=0.65,
                    reason="Possible location transition signal",
                )
            )

        if COMBAT_PATTERN.search(line):
            candidates.append(
                CandidateBreak(
                    line_number=index,
                    char_offset=char_offset,
                    break_type="combat_signal",
                    confidence=0.55,
                    reason="Combat-related scene signal",
                )
            )

        if ROLL_PATTERN.search(line):
            candidates.append(
                CandidateBreak(
                    line_number=index,
                    char_offset=char_offset,
                    break_type="roll_signal",
                    confidence=0.35,
                    reason="Dice or check signal; usually avoid hard split here",
                )
            )

        if stripped:
            if blank_run_length >= 2 and blank_run_start is not None:
                candidates.append(
                    CandidateBreak(
                        line_number=blank_run_start,
                        char_offset=line_offsets[blank_run_start - 1],
                        break_type="blank_run",
                        confidence=0.6,
                        reason=f"Detected {blank_run_length} consecutive blank lines",
                    )
                )
            blank_run_start = None
            blank_run_length = 0
        else:
            if blank_run_start is None:
                blank_run_start = index
            blank_run_length += 1

        char_offset += len(raw_line)

    if blank_run_length >= 2 and blank_run_start is not None:
        candidates.append(
            CandidateBreak(
                line_number=blank_run_start,
                char_offset=line_offsets[blank_run_start - 1],
                break_type="blank_run",
                confidence=0.6,
                reason=f"Detected {blank_run_length} consecutive blank lines",
            )
        )

    candidates.sort(key=lambda candidate: (candidate.line_number, -candidate.confidence))
    return candidates
