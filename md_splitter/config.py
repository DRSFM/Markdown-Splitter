"""Configuration resolution for md_splitter."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


@dataclass(frozen=True)
class SplitConfig:
    """Resolved runtime configuration for split commands."""

    mode: str = "fast"
    min_chars: int = 6000
    ideal_chars: int = 9000
    max_chars: int = 15000
    encoding: str = "auto"
    cache_dir: Path = Path(".md_splitter_cache")
    llm_timeout: float = 60.0


def resolve_split_config(cli_values: dict[str, Any], *, cwd: Path | None = None) -> SplitConfig:
    """Resolve configuration precedence: CLI > env/.env > splitter.toml > defaults."""
    if os.getenv("MD_SPLITTER_DISABLE_DOTENV") != "1":
        load_dotenv()

    working_dir = cwd or Path.cwd()
    config_file_values = _load_splitter_toml(working_dir / "splitter.toml")

    mode = _pick_value(cli_values.get("mode"), os.getenv("MD_SPLITTER_MODE"), config_file_values.get("mode"), "fast")
    min_chars = int(
        _pick_value(
            cli_values.get("min_chars"),
            os.getenv("MD_SPLITTER_MIN_CHARS"),
            config_file_values.get("min_chars"),
            6000,
        )
    )
    ideal_chars = int(
        _pick_value(
            cli_values.get("ideal_chars"),
            os.getenv("MD_SPLITTER_IDEAL_CHARS"),
            config_file_values.get("ideal_chars"),
            9000,
        )
    )
    max_chars = int(
        _pick_value(
            cli_values.get("max_chars"),
            os.getenv("MD_SPLITTER_MAX_CHARS"),
            config_file_values.get("max_chars"),
            15000,
        )
    )
    encoding = str(
        _pick_value(
            cli_values.get("encoding"),
            os.getenv("MD_SPLITTER_ENCODING"),
            config_file_values.get("encoding"),
            "auto",
        )
    )
    cache_dir_value = _pick_value(
        cli_values.get("cache_dir"),
        os.getenv("MD_SPLITTER_CACHE_DIR"),
        config_file_values.get("cache_dir"),
        ".md_splitter_cache",
    )
    llm_timeout = float(
        _pick_value(
            cli_values.get("llm_timeout"),
            os.getenv("MD_SPLITTER_LLM_TIMEOUT"),
            config_file_values.get("llm_timeout"),
            60.0,
        )
    )

    return SplitConfig(
        mode=str(mode),
        min_chars=min_chars,
        ideal_chars=ideal_chars,
        max_chars=max_chars,
        encoding=encoding,
        cache_dir=Path(str(cache_dir_value)),
        llm_timeout=llm_timeout,
    )


def _load_splitter_toml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _pick_value(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None
