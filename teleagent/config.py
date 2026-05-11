from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


COMMUNICATION_TOPICS = [
    "6G",
    "5G",
    "5G-Advanced",
    "5G-A",
    "wireless communication",
    "telecommunications",
    "telecom",
    "MIMO",
    "massive MIMO",
    "beamforming",
    "RIS",
    "reconfigurable intelligent surface",
    "ISAC",
    "integrated sensing and communication",
    "semantic communication",
    "channel estimation",
    "satellite communication",
    "non-terrestrial network",
    "NTN",
    "mmWave",
    "THz communication",
    "OFDM",
    "network slicing",
    "O-RAN",
    "Open RAN",
    "RAN",
    "AI-RAN",
    "AI-native",
    "U6GHz",
    "spectrum",
    "broadband",
    "fiber",
    "optical networking",
    "fixed wireless access",
    "FWA",
    "通信",
    "通信网络",
    "电信",
    "运营商",
    "移动通信",
    "无线通信",
    "卫星通信",
    "光通信",
    "光网络",
    "宽带",
    "频谱",
    "标准化",
    "AI原生网络",
    "算力网络",
    "低空经济",
    "智算",
    "物联网",
    "中国移动",
    "中国联通",
    "中国电信",
    "工信部",
]

ARXIV_CATEGORIES = ["eess.SP", "cs.IT", "cs.NI"]


@dataclass(frozen=True)
class NewsSource:
    name: str
    url: str
    source_type: str = "html"


NEWS_SOURCES = [
    NewsSource("Telecoms Tech News", "https://www.telecomstechnews.com/feed/", "feed"),
    NewsSource("Reuters Media & Telecom", "https://www.reuters.com/business/media-telecom/"),
    NewsSource("Telecoms.com", "https://www.telecoms.com/"),
    NewsSource("Light Reading", "https://www.lightreading.com/"),
    NewsSource(
        "新浪新闻",
        "https://search.sina.com.cn/?q=%E9%80%9A%E4%BF%A1%205G%206G&c=news&from=index&range=all&sort=time",
    ),
]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("TELEAGENT_DATA_DIR", "data"))
    )
    request_timeout: int = int(os.environ.get("TELEAGENT_REQUEST_TIMEOUT", "20"))
    user_agent: str = os.environ.get(
        "TELEAGENT_USER_AGENT",
        "TeleAgent/0.1 research assistant; contact: local-user",
    )
    qwen_model: str = os.environ.get("TELEAGENT_QWEN_MODEL", "qwen3.6-plus")
    qwen_base_url: str = os.environ.get(
        "TELEAGENT_QWEN_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    pdf_parse_mode: str = os.environ.get("TELEAGENT_PDF_PARSE_MODE", "paddleocr_md_qwen_with_fallback")
    qwen_markdown_max_chars: int = int(os.environ.get("TELEAGENT_QWEN_MARKDOWN_MAX_CHARS", "60000"))
    paddleocr_lang: str = os.environ.get("TELEAGENT_PADDLEOCR_LANG", "en")
    paddleocr_enabled: bool = os.environ.get("TELEAGENT_PADDLEOCR_ENABLED", "true").lower() not in {
        "0",
        "false",
        "no",
    }
    paddleocr_api_url: str = os.environ.get("TELEAGENT_PADDLEOCR_API_URL", "")
    paddleocr_api_token: str = os.environ.get("TELEAGENT_PADDLEOCR_API_TOKEN", "")
    paddleocr_model: str = os.environ.get("TELEAGENT_PADDLEOCR_MODEL", "PaddleOCR-VL-1.5")
    paddleocr_api_timeout: int = int(
        os.environ.get("TELEAGENT_PADDLEOCR_API_TIMEOUT", os.environ.get("TELEAGENT_REQUEST_TIMEOUT", "20"))
    )
    paddleocr_poll_interval: float = float(os.environ.get("TELEAGENT_PADDLEOCR_POLL_INTERVAL", "5"))
    paddleocr_max_wait: int = int(os.environ.get("TELEAGENT_PADDLEOCR_MAX_WAIT", "300"))
    qwen_embedding_model: str = os.environ.get("TELEAGENT_QWEN_EMBEDDING_MODEL", "text-embedding-v3")
    qwen_embedding_dim: int = int(os.environ.get("TELEAGENT_QWEN_EMBEDDING_DIM", "1024"))
    qwen_embedding_batch_size: int = int(os.environ.get("TELEAGENT_QWEN_EMBEDDING_BATCH_SIZE", "16"))
    hybrid_lex_weight: float = float(os.environ.get("TELEAGENT_HYBRID_LEX_WEIGHT", "0.4"))
    tavily_endpoint: str = os.environ.get("TAVILY_ENDPOINT", "https://api.tavily.com/search")

    @property
    def raw_pdf_dir(self) -> Path:
        return self.data_dir / "raw_pdfs"

    @property
    def extracted_dir(self) -> Path:
        return self.data_dir / "extracted"

    @property
    def store_dir(self) -> Path:
        return self.data_dir / "store"

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "vector_db"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    def ensure_dirs(self) -> None:
        for path in [
            self.raw_pdf_dir,
            self.extracted_dir,
            self.store_dir,
            self.vector_dir,
            self.cache_dir,
            self.data_dir / "generated",
        ]:
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
