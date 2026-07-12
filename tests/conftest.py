"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import Settings
from models.schemas import PaperAnalysis, PaperMetadata, ResearchRequest


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        openai_api_key=None,
        openai_model="test-model",
        s2_api_key=None,
        log_level="INFO",
        max_search_results_per_query=3,
        request_timeout_seconds=5,
        output_dir=tmp_path,
    )


@pytest.fixture
def research_request() -> ResearchRequest:
    return ResearchRequest(
        topic="video-to-music generation",
        research_question="How are video semantics aligned?",
        max_papers=2,
    )


@pytest.fixture
def paper() -> PaperMetadata:
    return PaperMetadata(
        paper_id="p1",
        title="Video-to-Music Generation with Temporal Alignment",
        authors=["A. Researcher"],
        year=2024,
        abstract=(
            "We propose a video-to-music generation method using temporal alignment "
            "and evaluate it on 2 datasets."
        ),
        venue="TestConf",
        citation_count=12,
        url="https://example.com/p1",
        doi="10.1000/test",
        arxiv_id=None,
        source=["semantic_scholar"],
        publication_date="2024-01-01",
    )


@pytest.fixture
def analysis(paper: PaperMetadata) -> PaperAnalysis:
    return PaperAnalysis(
        paper_id=paper.paper_id,
        title=paper.title,
        problem="Aligning visual semantics with music generation.",
        motivation="Video-conditioned music requires temporal alignment.",
        method_summary="A temporal alignment method for video-to-music generation.",
        key_components=["temporal alignment"],
        main_contributions=["video-conditioned music generation"],
        datasets_or_benchmarks=["2 datasets"],
        evaluation_summary="Evaluated on 2 datasets.",
        limitations=["Not specified in the available abstract"],
        relationship_to_topic="Directly relevant to video-to-music generation.",
        evidence_level="metadata_and_abstract",
        confidence=0.72,
        unsupported_claim_warnings=[],
    )
