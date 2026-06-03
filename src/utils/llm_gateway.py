"""Reusable LLM chat helpers."""

from __future__ import annotations

import os
from typing import Any


def _is_retryable_error(exc: Exception) -> bool:
    """Best-effort retry policy for transient API/network failures."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    retry_keywords = (
        "timeout",
        "timed out",
        "connection",
        "temporar",
        "rate limit",
        "too many requests",
        "503",
        "502",
        "504",
        "server error",
        "service unavailable",
    )
    return any(k in msg for k in retry_keywords)


def run_chat_completion_with_retry(
    messages: list[dict[str, Any]],
    base_url: str | None = None,
    api_key: str | None = None,
    max_num_retries: int = 3,
    llm_model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 32,
    response_format: dict[str, Any] | None = None,
) -> str:
    """
    Call an OpenAI-compatible chat-completions endpoint with retries.

    Returns the model response text.
    """
    api_key = api_key or os.getenv("LLM_API_KEY")
    if not base_url:
        raise ValueError("API base URL is required (base_url).")
    if not api_key:
        raise RuntimeError("Missing API key: set LLM_API_KEY before running.")
    if not llm_model:
        raise ValueError("Model name is required.")

    try:
        from openai import OpenAI

        client = OpenAI(
            base_url=base_url,
            api_key=api_key,
        )
    except Exception as exc:
        raise RuntimeError("LLM client is not initialized.") from exc

    attempt = 0
    while attempt < max_num_retries:
        try:
            request_kwargs: dict[str, Any] = {
                "model": llm_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if response_format is not None:
                request_kwargs["response_format"] = response_format

            response = client.chat.completions.create(
                **request_kwargs,
            )
            msg = response.choices[0].message
            content = msg.content
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                text_parts: list[str] = []
                for part in content:
                    if isinstance(part, dict):
                        text = part.get("text")
                        if isinstance(text, str):
                            text_parts.append(text)
                return "\n".join(text_parts).strip()
            if content is None:
                return ""
            return str(content).strip()
        except Exception as exc:
            if not _is_retryable_error(exc):
                raise RuntimeError(f"Model call failed with non-retryable error: {exc}") from exc
            attempt += 1
            print(f"[Retry {attempt}/{max_num_retries}] Transient error: {exc}", flush=True)

    raise RuntimeError(f"Calling model failed after {max_num_retries} retries.")
