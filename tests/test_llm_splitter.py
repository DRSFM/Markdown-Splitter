from pathlib import Path

from md_splitter.llm_adapter import LiteLLMAdapter, load_llm_config
from md_splitter.parser import analyze_markdown
from md_splitter.splitter import FastLLMSplitter, LLMSplitter


def test_llm_splitter_generates_outline_and_uses_llm_scores() -> None:
    prompts: list[str] = []

    def fake_completion(**kwargs):
        prompts.append(kwargs["messages"][-1]["content"])
        prompt = kwargs["messages"][-1]["content"]
        if "候选切分点" in prompt:
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"scores":[{"char_offset":168,"score":9.5,"reason":"章节标题切分自然"}],'
                                '"suggested_breaks":[]}'
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                "model": "openai/gpt-4o-mini",
                "_hidden_params": {"response_cost": 0.01},
            }
        if "章节时间线摘要" in prompt:
            return {
                "choices": [{"message": {"content": "本章概述了关键角色在场景中的冲突升级与局势推进。"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 90, "completion_tokens": 18, "total_tokens": 108},
                "model": "openai/gpt-4o-mini",
                "_hidden_params": {"response_cost": 0.008},
            }
        return {
            "choices": [{"message": {"content": "事件1\n事件2"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 10, "total_tokens": 90},
            "model": "openai/gpt-4o-mini",
            "_hidden_params": {"response_cost": 0.005},
        }

    adapter = LiteLLMAdapter(
        load_llm_config(model="openai/gpt-4o-mini", api_key="test-key"),
        completion_fn=fake_completion,
    )
    document, candidates = analyze_markdown(Path("tests/fixtures/sample.md"))

    splitter = LLMSplitter(
        min_chars=60,
        ideal_chars=120,
        max_chars=180,
        adapter=adapter,
        summary_chunk_chars=500,
        window_chars=220,
        overlap_chars=20,
    )
    chapters = splitter.split(document, candidates)

    assert splitter.outline == "事件1\n事件2"
    assert len(chapters) >= 2
    assert all(chapter.summary for chapter in chapters)
    assert any("llm_score=9.50" in reason for chapter in chapters for reason in chapter.split_reasons)
    assert any("候选切分点" in prompt for prompt in prompts)
    assert any("章节时间线摘要" in prompt for prompt in prompts)


def test_llm_splitter_accepts_llm_suggested_breaks() -> None:
    def fake_completion(**kwargs):
        prompt = kwargs["messages"][-1]["content"]
        if "候选切分点" in prompt:
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"scores":[{"char_offset":168,"score":7.0,"reason":"原候选可用"}],'
                                '"suggested_breaks":[{"line_number":10,"char_offset":168,'
                                '"break_type":"llm_suggestion","confidence":0.8,"reason":"补充切点"}]}'
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                "model": "openai/gpt-4o-mini",
                "_hidden_params": {"response_cost": 0.01},
            }
        if "章节时间线摘要" in prompt:
            return {
                "choices": [{"message": {"content": "本章概述了研究推进与角色局势变化。"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 90, "completion_tokens": 18, "total_tokens": 108},
                "model": "openai/gpt-4o-mini",
                "_hidden_params": {"response_cost": 0.008},
            }
        return {
            "choices": [{"message": {"content": "摘要"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 10, "total_tokens": 90},
            "model": "openai/gpt-4o-mini",
            "_hidden_params": {"response_cost": 0.005},
        }

    adapter = LiteLLMAdapter(
        load_llm_config(model="openai/gpt-4o-mini", api_key="test-key"),
        completion_fn=fake_completion,
    )
    document, candidates = analyze_markdown(Path("tests/fixtures/sample.md"))
    splitter = LLMSplitter(min_chars=60, ideal_chars=120, max_chars=180, adapter=adapter)

    enriched = splitter.score_candidates(document, candidates, "摘要")

    assert any(candidate.break_type == "llm_suggestion" for candidate in enriched) is False
    assert any("llm_score=7.00" in candidate.reason for candidate in enriched)


def test_fast_llm_splitter_skips_outline_and_chapter_summaries() -> None:
    prompts: list[str] = []

    def fake_completion(**kwargs):
        prompt = kwargs["messages"][-1]["content"]
        prompts.append(prompt)
        return {
            "choices": [
                {
                    "message": {
                        "content": '{"scores":[{"char_offset":168,"score":9.0,"reason":"局部窗口切分自然"}],"suggested_breaks":[]}'
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            "model": "openai/gpt-4o-mini",
            "_hidden_params": {"response_cost": 0.005},
        }

    adapter = LiteLLMAdapter(
        load_llm_config(model="openai/gpt-4o-mini", api_key="test-key"),
        completion_fn=fake_completion,
    )
    document, candidates = analyze_markdown(Path("tests/fixtures/sample.md"))
    splitter = FastLLMSplitter(min_chars=60, ideal_chars=120, max_chars=180, adapter=adapter)

    chapters = splitter.split(document, candidates)

    assert len(chapters) >= 2
    assert all(chapter.summary is None for chapter in chapters)
    assert all("全文大纲" not in prompt or "快速模式" in prompt for prompt in prompts)
