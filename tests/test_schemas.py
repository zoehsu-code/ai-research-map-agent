"""Schema validation tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from models.schemas import ResearchMap, ResearchRequest, ResearchTheme


def test_research_request_validation_trims_topic() -> None:
    request = ResearchRequest(topic="  diffusion music  ", max_papers=3, earliest_year=2020)
    assert request.topic == "diffusion music"


def test_research_request_rejects_blank_topic() -> None:
    with pytest.raises(ValidationError):
        ResearchRequest(topic="   ")


def test_research_request_rejects_bad_max_papers() -> None:
    with pytest.raises(ValidationError):
        ResearchRequest(topic="music", max_papers=20)


def test_research_theme_unknown_paper_id_rejected(analysis) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValidationError):
        ResearchMap(
            topic="x",
            research_question=None,
            executive_summary="summary",
            themes=[ResearchTheme(name="Theme", description="desc", paper_ids=["missing"])],
            common_methods=[],
            common_datasets=[],
            major_challenges=[],
            research_gaps=[],
            promising_directions=[],
            papers=[analysis],
            generated_at="now",
            limitations_of_report=["limited"],
        )

