from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .config import COMMUNICATION_TOPICS
from .llm import LLMClient
from .models import PaperRecord
from .text_utils import extract_keywords, normalize_space


TOPIC_KEYWORDS = {
    "MIMO/Beamforming": ["mimo", "massive mimo", "beamforming", "precoding", "antenna array"],
    "RIS": ["ris", "reconfigurable intelligent surface", "irs", "intelligent reflecting surface"],
    "ISAC": ["isac", "integrated sensing and communication", "joint sensing", "radar communication"],
    "Semantic Communication": ["semantic communication", "semantic communications", "semantics-native"],
    "Channel Estimation": ["channel estimation", "csi", "pilot", "channel state information"],
    "Satellite/NTN": ["satellite", "non-terrestrial", "ntn", "leo", "geo satellite"],
    "OFDM": ["ofdm", "orthogonal frequency", "subcarrier", "waveform"],
    "6G/5G-A": ["6g", "5g-advanced", "5g-a", "beyond 5g"],
    "Network/O-RAN": ["o-ran", "oran", "network slicing", "core network", "radio access network"],
}

GENERAL_TOPIC = "General Communications"
TOPIC_PRIORITY = {
    "RIS": 0,
    "ISAC": 1,
    "Semantic Communication": 2,
    "Satellite/NTN": 3,
    "Channel Estimation": 4,
    "MIMO/Beamforming": 5,
    "OFDM": 6,
    "6G/5G-A": 7,
    "Network/O-RAN": 8,
}


@dataclass
class TopicResult:
    primary_topic: str
    tags: list[str]


class TopicClassifier:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()

    def classify(self, record: PaperRecord, use_llm: bool = True) -> TopicResult:
        text = self._paper_text(record)
        if use_llm and self.llm.available:
            try:
                result = self._classify_with_llm(record, text)
                if result.primary_topic:
                    return result
            except Exception:
                pass
        return self._classify_locally(text)

    def _classify_with_llm(self, record: PaperRecord, text: str) -> TopicResult:
        allowed_topics = list(TOPIC_KEYWORDS) + [GENERAL_TOPIC]
        response = self.llm.complete(
            "You classify communication systems research papers. Return only valid JSON.",
            (
                "Classify this paper into exactly one primary_topic and 3-8 concise tags. "
                f"Allowed primary_topic values: {', '.join(allowed_topics)}. "
                "Return JSON with keys primary_topic and tags.\n\n"
                f"Title: {record.metadata.title}\n"
                f"Abstract: {record.metadata.abstract}\n"
                f"Content:\n{text[:6000]}"
            ),
        )
        payload = _json_from_response(response)
        primary_topic = str(payload.get("primary_topic", "")).strip()
        tags = [str(tag).strip() for tag in payload.get("tags", []) if str(tag).strip()]
        if primary_topic not in allowed_topics:
            primary_topic = GENERAL_TOPIC
        if not tags:
            tags = self._classify_locally(text).tags
        return TopicResult(primary_topic=primary_topic, tags=tags[:8])

    @staticmethod
    def _classify_locally(text: str) -> TopicResult:
        lowered = text.lower()
        scores: dict[str, int] = {}
        for topic, keywords in TOPIC_KEYWORDS.items():
            scores[topic] = sum(lowered.count(keyword) for keyword in keywords)
        primary_topic = GENERAL_TOPIC
        if scores and max(scores.values()) > 0:
            max_score = max(scores.values())
            close_candidates = [topic for topic, score in scores.items() if score >= max_score - 1]
            primary_topic = sorted(close_candidates, key=lambda topic: TOPIC_PRIORITY.get(topic, 99))[0]
        tags = extract_keywords(text, COMMUNICATION_TOPICS, limit=8)
        if primary_topic != GENERAL_TOPIC and primary_topic not in tags:
            tags = [primary_topic, *tags]
        if not tags:
            tags = [primary_topic]
        return TopicResult(primary_topic=primary_topic, tags=list(dict.fromkeys(tags))[:8])

    @staticmethod
    def _paper_text(record: PaperRecord) -> str:
        parts = [record.metadata.title, record.metadata.abstract]
        parts.extend(chunk.text for chunk in record.chunks[:8])
        parts.extend(figure.caption or figure.brief for figure in record.figures[:5])
        parts.extend(table.caption or table.brief for table in record.tables[:3])
        return normalize_space("\n".join(part for part in parts if part))


def _json_from_response(response: str) -> dict[str, object]:
    response = response.strip()
    try:
        parsed = json.loads(response)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", response, re.S)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}
