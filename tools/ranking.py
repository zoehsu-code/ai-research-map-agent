"""Transparent deterministic ranking for candidate papers."""

from __future__ import annotations

import math
import re

from models.schemas import PaperMetadata, ResearchRequest


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(token) > 2}


def rank_papers(papers: list[PaperMetadata], request: ResearchRequest) -> list[PaperMetadata]:
    """Rank papers by topic fit, metadata quality, recency, and restrained citations."""

    topic_tokens = _tokens(request.topic)
    question_tokens = _tokens(request.research_question or "")
    ranked = []
    for paper in papers:
        title_tokens = _tokens(paper.title)
        abstract_tokens = _tokens(paper.abstract or "")
        title_overlap = len(topic_tokens & title_tokens) * 3.0
        abstract_overlap = len((topic_tokens | question_tokens) & abstract_tokens) * 1.2
        phrase_bonus = 4.0 if request.topic.lower() in (paper.title + " " + (paper.abstract or "")).lower() else 0.0
        abstract_bonus = 3.0 if paper.abstract else -2.0
        year_bonus = 0.0
        if paper.year:
            year_bonus = max(0.0, min(5.0, (paper.year - 2018) * 0.6))
        citation_bonus = min(4.0, math.log1p(paper.citation_count or 0) * 0.6)
        score = title_overlap + abstract_overlap + phrase_bonus + abstract_bonus + year_bonus + citation_bonus
        explanation = (
            f"score={score:.2f}; title_overlap={title_overlap:.1f}; "
            f"abstract_overlap={abstract_overlap:.1f}; year_bonus={year_bonus:.1f}; "
            f"citation_bonus={citation_bonus:.1f}"
        )
        ranked.append(paper.model_copy(update={"ranking_score": score, "ranking_explanation": explanation}))
    ranked.sort(
        key=(
            (lambda p: (p.year or 0, p.ranking_score or 0))
            if request.sort_by == "recency"
            else (lambda p: (p.ranking_score or 0, p.year or 0))
        ),
        reverse=True,
    )
    return ranked

