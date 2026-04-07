from click.testing import CliRunner

from md_splitter.cli import main


def test_split_command_supports_cache_dir_and_self_check(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MD_SPLITTER_DISABLE_DOTENV", "1")
    monkeypatch.delenv("MD_SPLITTER_MODEL", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_KEY", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_BASE_URL", raising=False)

    runner = CliRunner()
    output_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"

    result = runner.invoke(
        main,
        [
            "split",
            "tests/fixtures/sample.md",
            "-o",
            str(output_dir),
            "--cache-dir",
            str(cache_dir),
            "--self-check",
            "--min-chars",
            "60",
            "--ideal-chars",
            "120",
            "--max-chars",
            "180",
        ],
    )

    assert result.exit_code == 0
    assert "Wrote split output to:" in result.output
    assert cache_dir.exists()


def test_split_fast_mode_dry_run(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MD_SPLITTER_DISABLE_DOTENV", "1")
    monkeypatch.delenv("MD_SPLITTER_MODEL", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_KEY", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_BASE_URL", raising=False)

    runner = CliRunner()
    cache_dir = tmp_path / "cache"

    result = runner.invoke(
        main,
        [
            "split",
            "tests/fixtures/sample.md",
            "--dry-run",
            "--mode",
            "fast",
            "--cache-dir",
            str(cache_dir),
            "--min-chars",
            "60",
            "--ideal-chars",
            "120",
            "--max-chars",
            "180",
        ],
    )

    assert result.exit_code == 0
    assert "Dry run only" in result.output


def test_split_supports_verbose_and_auto_fix(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MD_SPLITTER_DISABLE_DOTENV", "1")
    monkeypatch.delenv("MD_SPLITTER_MODEL", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_KEY", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_BASE_URL", raising=False)

    runner = CliRunner()
    output_dir = tmp_path / "out"

    result = runner.invoke(
        main,
        [
            "split",
            "tests/fixtures/sample.md",
            "-o",
            str(output_dir),
            "--verbose",
            "--auto-fix",
            "--min-chars",
            "100",
            "--ideal-chars",
            "120",
            "--max-chars",
            "180",
        ],
    )

    assert result.exit_code == 0
    assert "[progress]" in result.output
    assert "self_check_issues:" in result.output
