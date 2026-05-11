from __future__ import annotations

import hashlib
import json
import re
from collections import Counter


SECTION_PATTERNS = [
    re.compile(r"^\s*(?:[IVX]+|[0-9]+)\.?\s+[A-Z][A-Za-z0-9 ,:/\-()]{3,}$"),
    re.compile(r"^\s*(Abstract|Introduction|Related Work|System Model|Method|Experiments|Conclusion)\s*$", re.I),
]


def stable_id(*parts: str, length: int = 16) -> str:
    raw = "::".join(part for part in parts if part)
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:length]


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def detect_section(line: str) -> str | None:
    candidate = normalize_space(line)
    if len(candidate) < 4 or len(candidate) > 90:
        return None
    for pattern in SECTION_PATTERNS:
        if pattern.match(candidate):
            return candidate
    return None


def chunk_text(text: str, max_chars: int = 1800, overlap: int = 180) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(current) + len(paragraph) + 2 <= max_chars:
            current = f"{current}\n\n{paragraph}".strip()
            continue
        if current:
            chunks.append(current)
        if len(paragraph) <= max_chars:
            current = paragraph
        else:
            start = 0
            while start < len(paragraph):
                end = min(start + max_chars, len(paragraph))
                chunks.append(paragraph[start:end].strip())
                next_start = end - overlap if end < len(paragraph) else end
                start = next_start if next_start > start else end
            current = ""
    if current:
        chunks.append(current)
    return chunks


def extract_keywords(text: str, candidates: list[str], limit: int = 8) -> list[str]:
    lowered = text.lower()
    found = [topic for topic in candidates if topic.lower() in lowered]
    return found[:limit]


def score_relevance(text: str, candidates: list[str]) -> float:
    lowered = text.lower()
    if not lowered:
        return 0.0
    score = 0.0
    for topic in candidates:
        if topic.lower() in lowered:
            score += 1.0
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{2,}", lowered)
    counts = Counter(tokens)
    for bonus in ["wireless", "communication", "communications", "network", "spectrum", "standard", "6g", "5g"]:
        score += min(counts.get(bonus, 0), 3) * 0.15
    return round(score, 3)


def parse_json_object(text: str) -> dict:
    text = (text or "").strip()
    if not text:
        return {}
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def first_sentences(text: str, max_sentences: int = 2, max_chars: int = 420) -> str:
    text = normalize_space(text)
    if not text:
        return ""
    sentences = re.split(r"(?<=[.!?。！？])\s+", text)
    selected = " ".join(sentences[:max_sentences]).strip()
    if len(selected) > max_chars:
        selected = selected[: max_chars - 1].rstrip() + "..."
    return selected
