"""Orchestrator tests with mocked tools."""

from __future__ import annotations

from agent.orchestrator import ResearchMapAgent
from models.schemas import PaperMetadata


class FakeSearch:
    def __init__(self, papers: list[PaperMetadata] | None = None, fail: bool = False):
        self.papers = papers or []
        self.fail = fail

    async def search(self, query: str, limit: int) -> list[PaperMetadata]:
        if self.fail:
            raise RuntimeError("provider down")
        return self.papers


async def collect(agent: ResearchMapAgent, research_request):  # type: ignore[no-untyped-def]
    bundle = None
    async for _, maybe_bundle in agent.run(research_request):
        if maybe_bundle:
            bundle = maybe_bundle
    return bundle


async def test_orchestrator_completion_with_mocked_tools(settings, research_request, paper) -> None:  # type: ignore[no-untyped-def]
    agent = ResearchMapAgent(settings, semantic_scholar=FakeSearch([paper]), arxiv=FakeSearch([]))
    bundle = await collect(agent, research_request)
    assert bundle is not None
    assert bundle.metadata.analyzed_count == 1
    assert bundle.markdown_path.endswith(".md")


async def test_missing_api_key_behavior(settings, research_request, paper) -> None:  # type: ignore[no-untyped-def]
    agent = ResearchMapAgent(settings, semantic_scholar=FakeSearch([paper]), arxiv=FakeSearch([]))
    bundle = await collect(agent, research_request)
    assert bundle is not None
    assert any("OPENAI_API_KEY" in warning for warning in bundle.warnings)


async def test_search_provider_partial_failure(settings, research_request, paper) -> None:  # type: ignore[no-untyped-def]
    agent = ResearchMapAgent(settings, semantic_scholar=FakeSearch(fail=True), arxiv=FakeSearch([paper]))
    bundle = await collect(agent, research_request)
    assert bundle is not None
    assert bundle.metadata.search_result_count >= 1
    assert bundle.warnings


async def test_partial_paper_analysis_failure(settings, research_request, paper) -> None:  # type: ignore[no-untyped-def]
    bad = paper.model_copy(update={"abstract": None})
    agent = ResearchMapAgent(settings, semantic_scholar=FakeSearch([bad]), arxiv=FakeSearch([]))
    bundle = await collect(agent, research_request)
    assert bundle is not None
    assert bundle.metadata.analyzed_count == 1
