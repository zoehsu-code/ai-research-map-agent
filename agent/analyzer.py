"""Per-paper LLM analysis with deterministic fallback records."""

from __future__ import annotations

import logging
from typing import Literal

from agent.llm import OpenAIResponsesClient, compact_json, load_prompt
from agent.state import AgentState
from agent.validator import ValidationResult, validate_paper_analysis
from models.schemas import PaperAnalysis, PaperMetadata, ResearchRequest

LOGGER = logging.getLogger(__name__)
NOT_SPECIFIED = "Not specified in the available abstract"


def title_only_analysis(paper: PaperMetadata, request: ResearchRequest, warning: str) -> PaperAnalysis:
    """Create a cautious low-confidence record when analysis cannot use an LLM."""

    evidence_level: Literal["title_only", "metadata_and_abstract"] = (
        "metadata_and_abstract" if paper.abstract else "title_only"
    )
    return PaperAnalysis(
        paper_id=paper.paper_id,
        title=paper.title,
        problem=paper.abstract[:220] if paper.abstract else NOT_SPECIFIED,
        motivation=NOT_SPECIFIED,
        method_summary=NOT_SPECIFIED,
        key_components=[],
        main_contributions=[],
        datasets_or_benchmarks=[],
        evaluation_summary=NOT_SPECIFIED,
        limitations=[NOT_SPECIFIED],
        relationship_to_topic=f"Potentially relevant to {request.topic} based on title and available metadata.",
        evidence_level=evidence_level,
        confidence=0.25 if paper.abstract else 0.1,
        unsupported_claim_warnings=[warning],
    )


def analyze_paper(
    paper: PaperMetadata,
    request: ResearchRequest,
    state: AgentState,
    llm: OpenAIResponsesClient,
) -> tuple[PaperAnalysis | None, ValidationResult]:
    """Analyze one paper, validate it, and retry once on validation failure."""

    if not llm.available:
        analysis = title_only_analysis(
            paper,
            request,
            "OPENAI_API_KEY missing; generated a cautious metadata-only record.",
        )
        return analysis, validate_paper_analysis(analysis, paper)
    system_prompt = load_prompt("paper_analyzer.txt")
    payload = compact_json(
        {
            "request": request.model_dump(),
            "paper": paper.model_dump(
                include={
                    "paper_id",
                    "title",
                    "authors",
                    "year",
                    "abstract",
                    "venue",
                    "citation_count",
                    "url",
                    "doi",
                    "arxiv_id",
                    "source",
                    "publication_date",
                }
            ),
        }
    )
    try:
        state.llm_call_count += 1
        analysis = llm.structured_response(system_prompt, payload, PaperAnalysis)
        result = validate_paper_analysis(analysis, paper)
        if result.valid:
            return analysis, result
        correction_prompt = (
            f"{payload}\n\nValidation errors to correct without adding unsupported facts:\n"
            + "\n".join(f"- {error}" for error in result.errors)
        )
        state.llm_call_count += 1
        corrected = llm.structured_response(system_prompt, correction_prompt, PaperAnalysis)
        corrected_result = validate_paper_analysis(corrected, paper)
        return (corrected if corrected_result.valid else None), corrected_result
    except Exception as exc:
        LOGGER.warning("Paper analysis failed for %s: %s", paper.paper_id, exc)
        return None, ValidationResult(valid=False, errors=[str(exc)], warnings=[])
