"""LiteLLM adapter for summary and split-scoring requests."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

from dotenv import load_dotenv

from md_splitter.models import LLMResult


@dataclass(frozen=True)
class LLMConfig:
    """Runtime configuration for LiteLLM-backed requests."""

    model: str
    api_key: str | None = None
    api_base: str | None = None
    temperature: float = 0.0
    max_tokens: int = 800
    timeout: float | None = 60.0
    num_retries: int = 2


class LiteLLMAdapter:
    """Small wrapper around LiteLLM to keep the rest of the app testable."""

    def __init__(
        self,
        config: LLMConfig,
        completion_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        self._completion_fn = completion_fn

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> LLMResult:
        """Run a single non-streaming completion request."""
        response = self._completion()(
            model=self.config.model,
            messages=_build_messages(prompt, system_prompt),
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            timeout=self.config.timeout,
            num_retries=self.config.num_retries,
            api_key=self.config.api_key,
            api_base=self.config.api_base,
        )
        return _normalize_response(response, self.config.model)

    def _completion(self) -> Callable[..., Any]:
        if self._completion_fn is not None:
            return self._completion_fn

        completion = get_litellm_completion()
        return completion


def get_litellm_completion() -> Callable[..., Any]:
    """Import LiteLLM lazily so callers can degrade gracefully when unavailable."""
    try:
        from litellm import completion
    except ImportError as exc:
        raise RuntimeError(
            "LiteLLM is not installed. Install project dependencies before using LLM features."
        ) from exc
    return completion


def load_llm_config(
    *,
    model: str | None,
    api_key: str | None = None,
    api_base: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 800,
    timeout: float | None = 60.0,
    num_retries: int = 2,
) -> LLMConfig:
    """Create config from direct values, falling back to environment variables."""
    if os.getenv("MD_SPLITTER_DISABLE_DOTENV") != "1":
        load_dotenv()
    resolved_model = _clean_env_value("MD_SPLITTER_MODEL", model or os.getenv("MD_SPLITTER_MODEL"))
    if not resolved_model:
        raise RuntimeError("No LLM model configured. Set MD_SPLITTER_MODEL or pass --model.")
    resolved_api_key = (
        _clean_env_value("MD_SPLITTER_API_KEY", api_key or os.getenv("MD_SPLITTER_API_KEY"))
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
    )
    resolved_api_base = (
        _clean_env_value(
            "MD_SPLITTER_API_BASE_URL",
            api_base or os.getenv("MD_SPLITTER_API_BASE_URL"),
        )
        or os.getenv("OPENAI_API_BASE")
    )
    normalized_model = _normalize_model_name(resolved_model, resolved_api_base)
    return LLMConfig(
        model=normalized_model,
        api_key=resolved_api_key,
        api_base=resolved_api_base,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        num_retries=num_retries,
    )


def _build_messages(prompt: str, system_prompt: str | None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def _normalize_response(response: Any, fallback_model: str) -> LLMResult:
    choices = getattr(response, "choices", None) or response["choices"]
    first_choice = choices[0]
    message = getattr(first_choice, "message", None) or first_choice.get("message", {})
    usage = getattr(response, "usage", None) or response.get("usage", {})
    hidden_params = getattr(response, "_hidden_params", None) or response.get("_hidden_params", {})

    content = getattr(message, "content", None) or message.get("content", "")
    finish_reason = getattr(first_choice, "finish_reason", None) or first_choice.get("finish_reason")
    model = getattr(response, "model", None) or response.get("model", fallback_model)
    response_cost = hidden_params.get("response_cost")

    prompt_tokens = _usage_value(usage, "prompt_tokens")
    completion_tokens = _usage_value(usage, "completion_tokens")
    total_tokens = _usage_value(usage, "total_tokens")

    return LLMResult(
        content=content,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        response_cost=response_cost,
        finish_reason=finish_reason,
    )


def _usage_value(usage: Any, key: str) -> int | None:
    if usage is None:
        return None
    value = getattr(usage, key, None)
    if value is not None:
        return value
    if isinstance(usage, dict):
        return usage.get(key)
    return None


def _clean_env_value(var_name: str, value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().strip("\"'")
    prefix = f"{var_name}="
    if cleaned.startswith(prefix):
        cleaned = cleaned[len(prefix) :].strip().strip("\"'")
    return cleaned or None


def _normalize_model_name(model: str, api_base: str | None) -> str:
    if "/" in model:
        return model
    if api_base:
        return f"openai/{model}"
    return model
