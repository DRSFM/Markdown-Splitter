from md_splitter.llm_adapter import LiteLLMAdapter, load_llm_config
from md_splitter.prompts import build_break_scoring_prompt, build_global_summary_prompt


class FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeChoice:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.message = FakeMessage(content)
        self.finish_reason = finish_reason


class FakeUsage:
    prompt_tokens = 120
    completion_tokens = 45
    total_tokens = 165


class FakeResponse:
    def __init__(self) -> None:
        self.choices = [FakeChoice("structured answer")]
        self.usage = FakeUsage()
        self.model = "openai/gpt-4o-mini"
        self._hidden_params = {"response_cost": 0.0123}


def test_litellm_adapter_normalizes_response_shape() -> None:
    captured_kwargs = {}

    def fake_completion(**kwargs):
        captured_kwargs.update(kwargs)
        return FakeResponse()

    adapter = LiteLLMAdapter(
        load_llm_config(model="openai/gpt-4o-mini", api_key="test-key", max_tokens=256),
        completion_fn=fake_completion,
    )

    result = adapter.generate("hello", system_prompt="system rules")

    assert captured_kwargs["model"] == "openai/gpt-4o-mini"
    assert captured_kwargs["api_key"] == "test-key"
    assert captured_kwargs["messages"][0]["role"] == "system"
    assert captured_kwargs["messages"][1]["content"] == "hello"
    assert result.content == "structured answer"
    assert result.total_tokens == 165
    assert result.response_cost == 0.0123


def test_load_llm_config_reads_api_key_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("MD_SPLITTER_API_KEY", "env-key")
    monkeypatch.setenv("MD_SPLITTER_API_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("MD_SPLITTER_DISABLE_DOTENV", "1")

    config = load_llm_config(model="openai/gpt-4o-mini")

    assert config.api_key == "env-key"
    assert config.api_base == "https://example.com/v1"
    assert config.temperature == 0.0


def test_load_llm_config_cleans_prefixed_values_and_normalizes_openai_compatible_model(
    monkeypatch,
) -> None:
    monkeypatch.setenv("MD_SPLITTER_DISABLE_DOTENV", "1")
    monkeypatch.setenv("MD_SPLITTER_MODEL", "MD_SPLITTER_MODEL=minimax-m2.5")
    monkeypatch.setenv("MD_SPLITTER_API_KEY", "MD_SPLITTER_API_KEY=test-key")
    monkeypatch.setenv("MD_SPLITTER_API_BASE_URL", "MD_SPLITTER_API_BASE_URL=https://example.com/v1")

    config = load_llm_config(model=None)

    assert config.model == "openai/minimax-m2.5"
    assert config.api_key == "test-key"
    assert config.api_base == "https://example.com/v1"


def test_prompt_builders_return_expected_sections() -> None:
    summary_prompt = build_global_summary_prompt("片段内容")
    scoring_prompt = build_break_scoring_prompt(
        outline="事件大纲",
        window_text="窗口正文",
        candidates=[],
        start_line=10,
        end_line=30,
    )

    assert "跑团记录分析专家" in summary_prompt
    assert "[文本片段]" in summary_prompt
    assert "全文大纲" in scoring_prompt
    assert "输出 JSON 格式" in scoring_prompt
