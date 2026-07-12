"""Reusable OpenAI Responses API wrapper."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import Settings

LOGGER = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMUnavailableError(RuntimeError):
    """Raised when LLM analysis is requested without a usable API key."""


class OpenAIResponsesClient:
    """Thin wrapper around the official OpenAI Responses API."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.available = bool(settings.openai_api_key)
        self._client: OpenAI | None
        if self.available:
            self._client = OpenAI(api_key=settings.openai_api_key, timeout=settings.request_timeout_seconds)
        else:
            self._client = None

    def require_available(self) -> OpenAI:
        if not self._client:
            raise LLMUnavailableError(
                "OPENAI_API_KEY is not set. Search can run, but LLM analysis requires an API key."
            )
        return self._client

    @retry(
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def structured_response(self, system_prompt: str, user_prompt: str, schema: type[T]) -> T:
        """Request a structured Pydantic response from the model."""

        client = self.require_available()
        response = client.responses.parse(
            model=self.settings.openai_model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            text_format=schema,
        )
        parsed = response.output_parsed
        if isinstance(parsed, schema):
            return parsed
        if isinstance(parsed, dict):
            return schema.model_validate(parsed)
        raise ValidationError.from_exception_data(schema.__name__, [])


def load_prompt(name: str) -> str:
    """Load a prompt template from the prompts directory."""

    prompt_path = Path(__file__).resolve().parent.parent / "prompts" / name
    return prompt_path.read_text(encoding="utf-8")


def compact_json(data: dict[str, Any]) -> str:
    """Serialize prompt payloads without hidden data or secrets."""

    return json.dumps(data, ensure_ascii=False, indent=2)
