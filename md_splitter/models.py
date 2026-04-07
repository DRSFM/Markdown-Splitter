"""Core data models for document parsing and splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    """Immutable source document representation."""

    path: Path
    text: str
    lines: tuple[str, ...]
    char_count: int
    encoding: str


@dataclass(frozen=True)
class CandidateBreak:
    """A possible chapter break discovered during parsing."""

    line_number: int
    char_offset: int
    break_type: str
    confidence: float
    reason: str


@dataclass(frozen=True)
class Chapter:
    """A chapter slice cut from the source document."""

    index: int
    title: str
    content: str
    char_count: int
    summary: str | None
    split_reasons: tuple[str, ...]
    start_offset: int
    end_offset: int


@dataclass(frozen=True)
class LLMResult:
    """Normalized LLM completion result."""

    content: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    response_cost: float | None
    finish_reason: str | None


@dataclass(frozen=True)
class SplitIssue:
    """A quality issue detected after chapter splitting."""

    chapter_index: int
    issue_type: str
    severity: str
    message: str
    recommendation: str | None = None
