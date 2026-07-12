"""Paper deduplication and metadata merging utilities."""

from __future__ import annotations

import re
import string
from typing import cast

from models.schemas import PaperMetadata

_VERSION_SUFFIX_RE = re.compile(r"\b(v\d+|version\s+\d+|preprint)\b", flags=re.IGNORECASE)


def normalize_title(title: str) -> str:
    """Normalize a title for conservative duplicate detection."""

    lowered = _VERSION_SUFFIX_RE.sub("", title.lower())
    table = cast(dict[str | int, str | int | None], {char: " " for char in string.punctuation})
    no_punct = lowered.translate(str.maketrans(table))
    return " ".join(no_punct.split())


def dedupe_key(paper: PaperMetadata) -> str:
    """Return the strongest available stable key for a paper."""

    if paper.doi:
        return f"doi:{paper.doi.lower().strip()}"
    if paper.arxiv_id:
        return f"arxiv:{paper.arxiv_id.lower().strip()}"
    if paper.paper_id and not paper.paper_id.startswith("title:"):
        return f"paper:{paper.paper_id.lower().strip()}"
    return f"title:{normalize_title(paper.title)}"


def _richer_abstract(left: str | None, right: str | None) -> str | None:
    if not left:
        return right
    if not right:
        return left
    return right if len(right) > len(left) else left


def merge_papers(existing: PaperMetadata, incoming: PaperMetadata) -> PaperMetadata:
    """Merge duplicate papers while preserving richer metadata."""

    data = existing.model_dump()
    incoming_data = incoming.model_dump()
    for key, value in incoming_data.items():
        if key == "abstract":
            data[key] = _richer_abstract(existing.abstract, incoming.abstract)
        elif key == "source":
            data[key] = sorted(set(existing.source + incoming.source))
        elif key == "authors":
            data[key] = existing.authors or incoming.authors
        elif key == "citation_count":
            data[key] = max(existing.citation_count or 0, incoming.citation_count or 0) or None
        elif data.get(key) in (None, "", []):
            data[key] = value
    if incoming.doi and not existing.doi:
        data["doi"] = incoming.doi
    if incoming.arxiv_id and not existing.arxiv_id:
        data["arxiv_id"] = incoming.arxiv_id
    return PaperMetadata(**data)


def deduplicate_papers(papers: list[PaperMetadata]) -> list[PaperMetadata]:
    """Deduplicate papers using identifiers and normalized titles."""

    by_key: dict[str, PaperMetadata] = {}
    title_keys: dict[str, str] = {}
    for paper in papers:
        key = dedupe_key(paper)
        title_key = f"title:{normalize_title(paper.title)}"
        existing_key = key if key in by_key else title_keys.get(title_key)
        if existing_key and existing_key in by_key:
            by_key[existing_key] = merge_papers(by_key[existing_key], paper)
            title_keys[title_key] = existing_key
        else:
            by_key[key] = paper
            title_keys[title_key] = key
    return list(by_key.values())
