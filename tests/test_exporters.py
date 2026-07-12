"""Exporter tests."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from models.schemas import ResearchMap, ResearchTheme, RunMetadata
from tools.exporters import export_json, export_markdown, research_map_to_markdown


def make_map(analysis) -> ResearchMap:  # type: ignore[no-untyped-def]
    return ResearchMap(
        topic="video music",
        research_question=None,
        executive_summary="A cautious map.",
        themes=[ResearchTheme(name="Alignment", description="Temporal alignment.", paper_ids=[analysis.paper_id])],
        common_methods=["alignment"],
        common_datasets=["2 datasets"],
        major_challenges=["limited evidence"],
        research_gaps=["full text review"],
        promising_directions=["better benchmarks"],
        papers=[analysis],
        generated_at=datetime.now(UTC).isoformat(),
        limitations_of_report=["abstract-based"],
    )


def make_metadata() -> RunMetadata:
    return RunMetadata(
        run_id="abc123",
        search_result_count=2,
        deduplicated_count=1,
        analyzed_count=1,
        failed_count=0,
        tool_call_count=2,
        llm_call_count=1,
        runtime_seconds=1.0,
        warnings=[],
    )


def test_markdown_export(analysis, tmp_path) -> None:  # type: ignore[no-untyped-def]
    research_map = make_map(analysis)
    metadata = make_metadata()
    path = export_markdown(research_map, metadata, tmp_path)
    assert path.exists()
    assert "# Research Map" in path.read_text(encoding="utf-8")


def test_markdown_table_does_not_claim_full_read(analysis) -> None:  # type: ignore[no-untyped-def]
    text = research_map_to_markdown(make_map(analysis), make_metadata())
    assert "full PDFs" in text


def test_json_export(analysis, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = export_json(make_map(analysis), make_metadata(), tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["research_map"]["topic"] == "video music"
    assert "OPENAI_API_KEY" not in path.read_text(encoding="utf-8")

