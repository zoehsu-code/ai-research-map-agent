"""End-to-end research map agent orchestration."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Protocol, cast

from agent.analyzer import analyze_paper
from agent.llm import OpenAIResponsesClient
from agent.planner import build_search_plan
from agent.state import AgentState
from agent.synthesizer import synthesize_research_map
from agent.validator import validate_research_map, validate_unique_analyses
from config import Settings
from models.schemas import AgentStage, ExportBundle, PaperMetadata, ResearchRequest, RunMetadata
from tools.arxiv_search import ArxivClient
from tools.deduplication import deduplicate_papers
from tools.exporters import export_json, export_markdown
from tools.ranking import rank_papers
from tools.semantic_scholar import SemanticScholarClient

LOGGER = logging.getLogger(__name__)


class SearchClient(Protocol):
    """Protocol for injectable academic search clients."""

    async def search(self, query: str, limit: int) -> list[PaperMetadata]:
        """Search for papers."""


class ResearchMapAgent:
    """Coordinates planning, tool use, validation, synthesis, and export."""

    def __init__(
        self,
        settings: Settings,
        semantic_scholar: SearchClient | None = None,
        arxiv: SearchClient | None = None,
        llm: OpenAIResponsesClient | None = None,
    ):
        self.settings = settings
        self.semantic_scholar = semantic_scholar or SemanticScholarClient(settings)
        self.arxiv = arxiv or ArxivClient(settings)
        self.llm = llm or OpenAIResponsesClient(settings)

    async def run(self, request: ResearchRequest) -> AsyncIterator[tuple[str, ExportBundle | None]]:
        """Run the agent and yield operational progress updates."""

        state = AgentState(run_id=uuid.uuid4().hex[:8], request=request)
        adapter = logging.LoggerAdapter(LOGGER, {"run_id": state.run_id})
        try:
            state.set_stage(AgentStage.PLANNING)
            yield "Planning focused academic searches", None
            state.search_plan = build_search_plan(request, state, self.llm)
            adapter.info("Generated %d queries", len(state.search_plan.queries))

            state.set_stage(AgentStage.SEARCHING)
            results: list[PaperMetadata] = []
            for query in state.search_plan.queries:
                yield f"Searching Semantic Scholar and arXiv for: {query}", None
                s2_task = self.semantic_scholar.search(query, self.settings.max_search_results_per_query)
                arxiv_task = self.arxiv.search(query, self.settings.max_search_results_per_query)
                query_results = await asyncio.gather(s2_task, arxiv_task, return_exceptions=True)
                for provider_result in query_results:
                    state.tool_call_count += 1
                    if isinstance(provider_result, BaseException):
                        state.warnings.append(f"A search provider failed for query '{query}': {provider_result}")
                        continue
                    results.extend(cast(list[PaperMetadata], provider_result))
            state.raw_search_results = results
            if not results:
                raise RuntimeError("No papers found. Try broader keywords or check network/API availability.")

            state.set_stage(AgentStage.DEDUPLICATING)
            yield "Deduplicating and merging paper metadata", None
            deduped = deduplicate_papers(results)
            if request.earliest_year:
                deduped = [paper for paper in deduped if paper.year is None or paper.year >= request.earliest_year]
            state.normalized_papers = deduped
            if not deduped:
                raise RuntimeError("Papers were found, but none passed the year and metadata filters.")

            state.set_stage(AgentStage.RANKING)
            yield "Ranking candidate papers", None
            ranked = rank_papers(deduped, request)
            selected_with_abstracts = [paper for paper in ranked if paper.abstract]
            selected = (selected_with_abstracts or ranked)[: request.max_papers]
            if not selected_with_abstracts:
                state.warnings.append(
                    "No selected papers had abstracts; analysis is title/metadata-only and low confidence."
                )
            state.selected_papers = selected

            state.set_stage(AgentStage.ANALYZING)
            for index, paper in enumerate(selected, start=1):
                yield f"Analyzing paper {index} of {len(selected)}: {paper.title[:80]}", None
                analysis, validation = analyze_paper(paper, request, state, self.llm)
                state.warnings.extend(validation.warnings)
                if analysis and validation.valid:
                    state.completed_analyses.append(analysis)
                else:
                    state.failed_papers.append(paper.paper_id)
                    state.warnings.extend(validation.errors)

            state.set_stage(AgentStage.VALIDATING)
            yield "Validating completed analyses", None
            unique_result = validate_unique_analyses(state.completed_analyses)
            if not unique_result.valid:
                raise RuntimeError("; ".join(unique_result.errors))

            state.set_stage(AgentStage.SYNTHESIZING)
            yield "Building the topic-level research map", None
            research_map = synthesize_research_map(request, state.completed_analyses, state, self.llm)
            map_validation = validate_research_map(research_map)
            if not map_validation.valid:
                state.warnings.extend(map_validation.errors)
                research_map = synthesize_research_map(
                    request,
                    state.completed_analyses,
                    state,
                    OpenAIResponsesClient(self.settings),
                )

            state.set_stage(AgentStage.EXPORTING)
            yield "Exporting Markdown and JSON files", None
            state.finish()
            metadata = RunMetadata(
                run_id=state.run_id,
                search_result_count=len(state.raw_search_results),
                deduplicated_count=len(state.normalized_papers),
                analyzed_count=len(state.completed_analyses),
                failed_count=len(state.failed_papers),
                tool_call_count=state.tool_call_count,
                llm_call_count=state.llm_call_count,
                runtime_seconds=state.runtime_seconds,
                warnings=state.warnings,
            )
            md_path = export_markdown(research_map, metadata, self.settings.output_dir)
            json_path = export_json(research_map, metadata, self.settings.output_dir)
            bundle = ExportBundle(
                research_map=research_map,
                metadata=metadata,
                markdown_path=str(md_path),
                json_path=str(json_path),
                selected_papers=state.selected_papers,
                failed_papers=state.failed_papers,
                warnings=state.warnings,
            )
            yield "Completed research map", bundle
        except Exception as exc:
            state.fail(str(exc))
            adapter.exception("Agent failed")
            raise
