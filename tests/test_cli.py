from click.testing import CliRunner

from md_splitter.cli import main


def test_cli_help_displays_commands() -> None:
    runner = CliRunner()

    result = runner.invoke(main, ["--help"])

    assert result.exit_code == 0
    assert "analyze" in result.output


def test_analyze_command_echoes_requested_inputs(monkeypatch) -> None:
    monkeypatch.setenv("MD_SPLITTER_DISABLE_DOTENV", "1")
    monkeypatch.delenv("MD_SPLITTER_MODEL", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_KEY", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_BASE_URL", raising=False)
    runner = CliRunner()

    result = runner.invoke(
        main,
        [
            "analyze",
            "tests/fixtures/sample.md",
            "--min-chars",
            "100",
            "--ideal-chars",
            "200",
            "--max-chars",
            "300",
        ],
    )

    assert result.exit_code == 0
    assert "Document statistics:" in result.output
    assert "Candidate breaks:" in result.output
    assert "line 1" in result.output
    assert "heading_1" in result.output
    assert "min=100, ideal=200, max=300" in result.output


def test_split_dry_run_prints_a_chapter_plan(monkeypatch) -> None:
    monkeypatch.setenv("MD_SPLITTER_DISABLE_DOTENV", "1")
    monkeypatch.delenv("MD_SPLITTER_MODEL", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_KEY", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_BASE_URL", raising=False)
    runner = CliRunner()

    result = runner.invoke(
        main,
        [
            "split",
            "tests/fixtures/sample.md",
            "--dry-run",
            "--min-chars",
            "60",
            "--ideal-chars",
            "120",
            "--max-chars",
            "180",
        ],
    )

    assert result.exit_code == 0
    assert "Split plan:" in result.output
    assert "Chapter 1" in result.output
    assert "heading_2" in result.output


def test_split_writes_output_files(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MD_SPLITTER_DISABLE_DOTENV", "1")
    monkeypatch.delenv("MD_SPLITTER_MODEL", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_KEY", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_BASE_URL", raising=False)
    runner = CliRunner()

    result = runner.invoke(
        main,
        [
            "split",
            "tests/fixtures/sample.md",
            "-o",
            str(tmp_path),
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
    assert (tmp_path / "chapters_index.json").exists()
    assert (tmp_path / "split_report.md").exists()


def test_split_falls_back_to_rule_mode_without_api_key(monkeypatch) -> None:
    monkeypatch.setenv("MD_SPLITTER_DISABLE_DOTENV", "1")
    monkeypatch.delenv("MD_SPLITTER_MODEL", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_KEY", raising=False)
    monkeypatch.delenv("MD_SPLITTER_API_BASE_URL", raising=False)
    runner = CliRunner()

    result = runner.invoke(
        main,
        [
            "split",
            "tests/fixtures/sample.md",
            "--dry-run",
            "--model",
            "openai/gpt-4o-mini",
            "--min-chars",
            "60",
            "--ideal-chars",
            "120",
            "--max-chars",
            "180",
        ],
    )

    assert result.exit_code == 0
    assert "mode: rule-based" in result.output
    assert "llm_enabled" not in result.output
