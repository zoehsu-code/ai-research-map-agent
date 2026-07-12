"""Search planning for user research requests."""

from __future__ import annotations

import logging

from agent.llm import LLMUnavailableError, OpenAIResponsesClient, compact_json, load_prompt
from agent.state import AgentState
from models.schemas import ResearchRequest, SearchPlan

LOGGER = logging.getLogger(__name__)


def fallback_plan(request: ResearchRequest) -> SearchPlan:
    """Deterministic planner used when no OpenAI key is configured."""

    topic = request.topic
    base = [
        topic,
        f"{topic} survey",
        f"{topic} methods",
        f"{topic} benchmark evaluation",
        f"{topic} multimodal learning",
    ]
    if request.research_question:
        base.append(f"{topic} {request.research_question[:80]}")
    return SearchPlan(
        interpreted_topic=topic,
        research_goal=request.research_question or f"Find recent academic papers about {topic}.",
        queries=base[:6],
        inclusion_criteria=[
            "Relevant title or abstract",
            "Academic paper metadata available",
            "Prefer papers with abstracts",
        ],
        exclusion_criteria=["Unrelated domain usage", "Papers without enough metadata for cautious analysis"],
    )


def build_search_plan(request: ResearchRequest, state: AgentState, llm: OpenAIResponsesClient) -> SearchPlan:
    """Build a SearchPlan using the LLM when possible, otherwise a fallback."""

    if not llm.available:
        state.warnings.append(
            "OPENAI_API_KEY is missing; using deterministic search planning. LLM analysis will be skipped."
        )
        return fallback_plan(request)
    prompt = load_prompt("query_planner.txt")
    payload = compact_json(request.model_dump())
    try:
        state.llm_call_count += 1
        return llm.structured_response(prompt, payload, SearchPlan)
    except (LLMUnavailableError, Exception) as exc:
        LOGGER.warning("LLM planner failed; falling back to deterministic plan: %s", exc)
        state.warnings.append("LLM planner failed; used deterministic search planning instead.")
        return fallback_plan(request)
