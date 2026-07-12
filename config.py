"""Application configuration loaded from environment variables."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Runtime settings with safe local defaults."""

    openai_api_key: str | None
    openai_model: str
    s2_api_key: str | None
    log_level: str
    max_search_results_per_query: int
    request_timeout_seconds: float
    output_dir: Path
    app_user_agent: str = "ai-research-map-agent/0.1 (+local portfolio project)"

    @classmethod
    def from_env(cls) -> Settings:
        root = Path(__file__).resolve().parent
        return cls(
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            s2_api_key=os.getenv("S2_API_KEY") or None,
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            max_search_results_per_query=int(os.getenv("MAX_SEARCH_RESULTS_PER_QUERY", "10")),
            request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "30")),
            output_dir=Path(os.getenv("OUTPUT_DIR", str(root / "outputs"))),
        )


def configure_logging(settings: Settings) -> None:
    """Configure standard logging without exposing secrets."""

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
