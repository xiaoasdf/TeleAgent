from __future__ import annotations

import os
from typing import Any, Generator, Iterable

from .config import settings


class LLMClient:
    """Optional OpenAI-compatible client, configured for DeepSeek by default.

    The core project works without an LLM. When `DEEPSEEK_API_KEY` is set and the
    `openai` package is installed, this client calls DeepSeek's OpenAI-compatible
    chat-completions API.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        thinking: str | None = None,
    ) -> None:
        self.model = model or os.environ.get("TELEAGENT_DEEPSEEK_MODEL", "deepseek-v4-flash")
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        self.base_url = base_url or os.environ.get("TELEAGENT_DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.thinking = thinking or os.environ.get("TELEAGENT_DEEPSEEK_THINKING", "disabled")

    @property
    def available(self) -> bool:
        if not self.api_key:
            return False
        try:
            import openai  # noqa: F401
        except Exception:
            return False
        return True

    def _create_client(self):
        if not self.available:
            raise RuntimeError("DEEPSEEK_API_KEY or openai package is not available")
        from openai import OpenAI

        return OpenAI(api_key=self.api_key, base_url=self.base_url)

    @staticmethod
    def _request_timeout() -> int:
        return int(os.environ.get("TELEAGENT_REQUEST_TIMEOUT", "20"))

    def complete(self, system: str, user: str) -> str:
        client = self._create_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
            stream=False,
            extra_body={"thinking": {"type": self.thinking}},
            timeout=self._request_timeout(),
        )
        return response.choices[0].message.content or ""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        client = self._create_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
            "extra_body": {"thinking": {"type": self.thinking}},
            "timeout": self._request_timeout(),
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        response = client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        tool_calls: list[dict[str, Any]] = []
        for call in getattr(message, "tool_calls", None) or []:
            function = getattr(call, "function", None)
            tool_calls.append(
                {
                    "id": getattr(call, "id", "") or "",
                    "name": getattr(function, "name", "") if function else "",
                    "arguments_json": getattr(function, "arguments", "") if function else "",
                }
            )
        return {
            "content": message.content or "",
            "tool_calls": tool_calls,
            "raw": message,
        }

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        temperature: float = 0.2,
    ) -> Generator[dict[str, Any], None, None]:
        client = self._create_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
            "extra_body": {"thinking": {"type": self.thinking}},
            "timeout": self._request_timeout(),
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        stream = client.chat.completions.create(**kwargs)
        content_parts: list[str] = []
        tool_buffers: dict[int, dict[str, str]] = {}
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue
            text = getattr(delta, "content", None)
            if text:
                content_parts.append(text)
                yield {"type": "delta", "text": text}
            for tc_delta in getattr(delta, "tool_calls", None) or []:
                index = getattr(tc_delta, "index", 0) or 0
                buffer = tool_buffers.setdefault(
                    index, {"id": "", "name": "", "arguments_json": ""}
                )
                if getattr(tc_delta, "id", None):
                    buffer["id"] = tc_delta.id
                function = getattr(tc_delta, "function", None)
                if function is not None:
                    name_part = getattr(function, "name", None)
                    if name_part:
                        buffer["name"] += name_part
                    args_part = getattr(function, "arguments", None)
                    if args_part:
                        buffer["arguments_json"] += args_part
        tool_calls = [tool_buffers[index] for index in sorted(tool_buffers)]
        yield {
            "type": "done",
            "content": "".join(content_parts),
            "tool_calls": tool_calls,
        }

    def summarize_chunks(self, chunks: Iterable[str], instruction: str) -> str:
        content = "\n\n".join(chunks)
        return self.complete(
            "You are a communication systems research assistant. Answer in Chinese.",
            f"{instruction}\n\n{content}",
        )


class QwenEmbedder:
    """Qwen text-embedding via DashScope OpenAI-compatible /embeddings endpoint."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.model = model or settings.qwen_embedding_model
        self.api_key = api_key if api_key is not None else os.environ.get("DASHSCOPE_API_KEY", "")
        self.base_url = base_url or settings.qwen_base_url
        self.batch_size = batch_size or settings.qwen_embedding_batch_size

    @property
    def available(self) -> bool:
        if not self.api_key:
            return False
        try:
            import openai  # noqa: F401
        except Exception:
            return False
        return True

    @property
    def dimension(self) -> int:
        return settings.qwen_embedding_dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.available:
            raise RuntimeError("DASHSCOPE_API_KEY or openai package is not available")
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [text or " " for text in texts[start:start + self.batch_size]]
            response = client.embeddings.create(
                model=self.model,
                input=batch,
                timeout=int(os.environ.get("TELEAGENT_REQUEST_TIMEOUT", "20")),
            )
            for item in response.data:
                vectors.append(list(item.embedding))
        return vectors
