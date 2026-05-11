from __future__ import annotations

import re
from typing import Any


def fallback_conversation_title(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    return cleaned[:30] or "新对话"


def clean_generated_title(text: str) -> str:
    title = re.sub(r"[\r\n]+", " ", text or "").strip()
    title = re.sub(r"^标题[:：]\s*", "", title)
    title = title.strip(" \"'`“”‘’[]（）()")
    title = re.sub(r"[。！？!?；;，,：:]+$", "", title).strip()
    if len(title) > 24:
        title = title[:24].rstrip()
    return title


def generate_conversation_title(llm: Any, first_message: str) -> str:
    fallback = fallback_conversation_title(first_message)
    if not getattr(llm, "available", False):
        return fallback
    try:
        response = llm.complete(
            "你是对话标题生成器。只输出标题，不解释。",
            (
                "请根据用户的第一条消息生成一个会话 topic 标题。"
                "要求：6-16 个中文字符或简短中英混合标题；不要引号；不要标点；不要解释。\n\n"
                f"用户消息：{first_message}"
            ),
        )
        return clean_generated_title(response) or fallback
    except Exception:
        return fallback
