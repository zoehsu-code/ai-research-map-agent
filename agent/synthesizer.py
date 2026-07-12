"""Topic-level research map synthesis."""

from __future__ import annotations

from datetime import UTC, datetime

from agent.llm import OpenAIResponsesClient, compact_json, load_prompt
from agent.state import AgentState
from models.schemas import PaperAnalysis, ResearchMap, ResearchRequest, ResearchTheme

DEFAULT_LIMITATIONS = [
    "The system may rely only on titles, metadata, and abstracts rather than full papers.",
    "Semantic Scholar and arXiv may not cover every relevant publication.",
    "LLM-generated summaries can contain errors and require human verification before academic citation.",
    "Citation counts may be incomplete or time-sensitive.",
    "Search relevance is approximate and is not a systematic-review methodology.",
]


def fallback_synthesis(request: ResearchRequest, analyses: list[PaperAnalysis]) -> ResearchMap:
    """Deterministic synthesis used when LLM synthesis is unavailable."""

    theme = ResearchTheme(
        name=f"{request.topic} evidence map",
        description="A cautious cluster built from the validated paper analyses available in this run.",
        paper_ids=[paper.paper_id for paper in analyses],
        shared_approaches=sorted({item for paper in analyses for item in paper.key_components})[:8],
        open_questions=["More full-text review is needed to verify methods, datasets, and limitations."],
    )
    datasets = sorted({item for paper in analyses for item in paper.datasets_or_benchmarks if item})
    methods = sorted({paper.method_summary for paper in analyses if paper.method_summary})[:8]
    return ResearchMap(
        topic=request.topic,
        research_question=request.research_question,
        executive_summary=(
            f"Found {len(analyses)} analyzable papers related to {request.topic}. "
            "This synthesis is cautious because it is based on available metadata and abstracts."
        ),
        themes=[theme] if analyses else [],
        common_methods=methods or ["Not specified in the available abstracts"],
        common_datasets=datasets or ["Not specified in the available abstracts"],
        major_challenges=["Evidence is limited to metadata and abstracts for this MVP run."],
        research_gaps=["Full-text review and expert verification are needed."],
        promising_directions=["Use this map as a starting point for deeper literature review."],
        papers=analyses,
        generated_at=datetime.now(UTC).isoformat(),
        limitations_of_report=DEFAULT_LIMITATIONS,
    )


def synthesize_research_map(
    request: ResearchRequest,
    analyses: list[PaperAnalysis],
    state: AgentState,
    llm: OpenAIResponsesClient,
) -> ResearchMap:
    """Synthesize validated paper analyses into a topic-level ResearchMap."""

    if not llm.available or not analyses:
        return fallback_synthesis(request, analyses)
    payload = compact_json(
        {
            "request": request.model_dump(),
            "validated_paper_analyses": [analysis.model_dump() for analysis in analyses],
        }
    )
    try:
        state.llm_call_count += 1
        research_map = llm.structured_response(load_prompt("research_synthesizer.txt"), payload, ResearchMap)
        if not research_map.limitations_of_report:
            research_map.limitations_of_report = DEFAULT_LIMITATIONS
        return research_map
    except Exception as exc:
        state.warnings.append(f"LLM synthesis failed; used deterministic synthesis instead: {exc}")
        return fallback_synthesis(request, analyses)
