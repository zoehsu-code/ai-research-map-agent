"""arXiv API client and Atom XML parser."""

from __future__ import annotations

import logging
import re
import urllib.parse
import xml.etree.ElementTree as ET

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import Settings
from models.schemas import PaperMetadata

LOGGER = logging.getLogger(__name__)
ARXIV_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _clean(text: str | None) -> str | None:
    if text is None:
        return None
    return " ".join(text.split()) or None


def _extract_arxiv_id(entry_id: str) -> str:
    match = re.search(r"/abs/([^v]+)(?:v\d+)?$", entry_id)
    return match.group(1) if match else entry_id.rsplit("/", 1)[-1]


def parse_arxiv_xml(xml_text: str) -> list[PaperMetadata]:
    """Parse arXiv Atom XML into normalized metadata."""

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        LOGGER.warning("Malformed arXiv XML response")
        return []
    papers: list[PaperMetadata] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        title = _clean(entry.findtext("atom:title", namespaces=ATOM_NS))
        abstract = _clean(entry.findtext("atom:summary", namespaces=ATOM_NS))
        entry_id = entry.findtext("atom:id", namespaces=ATOM_NS) or ""
        if not title or not entry_id:
            continue
        arxiv_id = _extract_arxiv_id(entry_id)
        authors = [
            name.text.strip()
            for name in entry.findall("atom:author/atom:name", ATOM_NS)
            if name.text and name.text.strip()
        ]
        published = entry.findtext("atom:published", namespaces=ATOM_NS)
        year = int(published[:4]) if published and published[:4].isdigit() else None
        doi = entry.findtext("arxiv:doi", namespaces=ATOM_NS)
        papers.append(
            PaperMetadata(
                paper_id=f"arxiv:{arxiv_id}",
                title=title,
                authors=authors,
                year=year,
                abstract=abstract,
                venue="arXiv",
                citation_count=None,
                url=entry_id,
                doi=doi,
                arxiv_id=arxiv_id,
                source=["arxiv"],
                publication_date=published,
            )
        )
    return papers


class ArxivClient:
    """Small resilient client for arXiv search."""

    def __init__(self, settings: Settings):
        self.settings = settings

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError)),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def search(self, query: str, limit: int) -> list[PaperMetadata]:
        encoded = urllib.parse.quote(f'all:"{query}"')
        url = f"{ARXIV_URL}?search_query={encoded}&start=0&max_results={limit}&sortBy=relevance&sortOrder=descending"
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.request_timeout_seconds,
                headers={"User-Agent": self.settings.app_user_agent},
            ) as client:
                response = await client.get(url)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            LOGGER.warning("arXiv search failed for query %r: %s", query, exc)
            return []
        return parse_arxiv_xml(response.text)

