from pathlib import Path

from md_splitter.config import resolve_split_config


def test_config_file_values_are_used_when_cli_missing(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "splitter.toml"
    config_path.write_text(
        "\n".join(
            [
                'mode = "balanced"',
                "min_chars = 1111",
                "ideal_chars = 2222",
                "max_chars = 3333",
                'encoding = "gbk"',
                'cache_dir = ".custom_cache"',
                "llm_timeout = 99.0",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    config = resolve_split_config({})

    assert config.mode == "balanced"
    assert config.min_chars == 1111
    assert config.ideal_chars == 2222
    assert config.max_chars == 3333
    assert config.encoding == "gbk"
    assert config.cache_dir == Path(".custom_cache")
    assert config.llm_timeout == 99.0


def test_cli_values_override_config_file(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "splitter.toml"
    config_path.write_text('mode = "balanced"\nmin_chars = 1111\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    config = resolve_split_config({"mode": "fast", "min_chars": 2222})

    assert config.mode == "fast"
    assert config.min_chars == 2222
