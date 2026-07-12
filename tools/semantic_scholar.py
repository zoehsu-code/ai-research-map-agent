"""Semantic Scholar Graph API client."""

from __future__ import annotations

import logging
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import Settings
from models.schemas import PaperMetadata

LOGGER = logging.getLogger(__name__)
S2_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_FIELDS = "paperId,title,abstract,authors,year,venue,citationCount,url,externalIds,publicationDate"


def normalize_s2_paper(item: dict[str, Any]) -> PaperMetadata | None:
    """Normalize one Semantic Scholar search item."""

    title = (item.get("title") or "").strip()
    paper_id = (item.get("paperId") or "").strip()
    if not title or not paper_id:
        return None
    external = item.get("externalIds") or {}
    doi = external.get("DOI")
    arxiv_id = external.get("ArXiv")
    authors = [author.get("name", "").strip() for author in item.get("authors", []) if author.get("name")]
    return PaperMetadata(
        paper_id=paper_id,
        title=title,
        authors=authors,
        year=item.get("year"),
        abstract=item.get("abstract"),
        venue=item.get("venue"),
        citation_count=item.get("citationCount"),
        url=item.get("url"),
        doi=doi,
        arxiv_id=arxiv_id,
        source=["semantic_scholar"],
        publication_date=item.get("publicationDate"),
    )


class SemanticScholarClient:
    """Small resilient client for Semantic Scholar search."""

    def __init__(self, settings: Settings):
        self.settings = settings

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError)),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def search(self, query: str, limit: int) -> list[PaperMetadata]:
        headers = {"User-Agent": self.settings.app_user_agent}
        if self.settings.s2_api_key:
            headers["x-api-key"] = self.settings.s2_api_key
        params: dict[str, str | int] = {"query": query, "limit": limit, "fields": S2_FIELDS}
        try:
            async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds, headers=headers) as client:
                response = await client.get(S2_URL, params=params)
                if response.status_code == 429:
                    LOGGER.warning("Semantic Scholar rate limited query: %s", query)
                    return []
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            LOGGER.warning("Semantic Scholar search failed for query %r: %s", query, exc)
            return []
        papers = [paper for item in payload.get("data", []) if (paper := normalize_s2_paper(item))]
        return papers
