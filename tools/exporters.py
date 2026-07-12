"""Markdown and JSON export utilities."""

from __future__ import annotations

import json
import re
from pathlib import Path

from models.schemas import ResearchMap, RunMetadata


def safe_slug(text: str, max_length: int = 80) -> str:
    """Create a conservative filesystem slug."""

    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", text.strip().lower()).strip("-")
    return (slug or "research-map")[:max_length]


def escape_md_table(value: str) -> str:
    """Escape Markdown table separators."""

    return value.replace("|", "\\|").replace("\n", " ")


def research_map_to_markdown(research_map: ResearchMap, metadata: RunMetadata) -> str:
    """Render a professional Markdown report."""

    lines = [
        f"# Research Map: {research_map.topic}",
        "",
        f"Generated at: `{research_map.generated_at}`",
        f"Run ID: `{metadata.run_id}`",
        "",
        "## Research Request",
        "",
        f"- Topic: {research_map.topic}",
        f"- Research question: {research_map.research_question or 'Not provided'}",
        "",
        "## Search Methodology",
        "",
        (
            "The agent planned focused academic queries, searched Semantic Scholar and arXiv, "
            "deduplicated papers by identifiers and title, ranked candidates, analyzed available "
            "metadata and abstracts, validated outputs, and exported this report. It did not read "
            "full PDFs."
        ),
        "",
        "## Executive Summary",
        "",
        research_map.executive_summary,
        "",
        "## Research Themes",
        "",
    ]
    for theme in research_map.themes:
        lines.extend(
            [
                f"### {theme.name}",
                "",
                theme.description,
                "",
                f"- Papers: {', '.join(theme.paper_ids) or 'None'}",
                f"- Shared approaches: {', '.join(theme.shared_approaches) or 'Not specified'}",
                f"- Open questions: {', '.join(theme.open_questions) or 'Not specified'}",
                "",
            ]
        )
    lines.extend(
        [
            "## Comparison Table",
            "",
            "| Paper | Year | Problem | Main method | Topic relevance | Evidence level | Confidence |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for paper in research_map.papers:
        lines.append(
            "| "
            + " | ".join(
                [
                    escape_md_table(paper.title),
                    "",
                    escape_md_table(paper.problem),
                    escape_md_table(paper.method_summary),
                    escape_md_table(paper.relationship_to_topic),
                    paper.evidence_level,
                    f"{paper.confidence:.2f}",
                ]
            )
            + " |"
        )
    lines.extend(["", "## Individual Paper Notes", ""])
    for paper in research_map.papers:
        lines.extend(
            [
                f"### {paper.title}",
                "",
                f"- Paper ID: `{paper.paper_id}`",
                f"- Evidence level: {paper.evidence_level}",
                f"- Confidence: {paper.confidence:.2f}",
                f"- Problem: {paper.problem}",
                f"- Motivation: {paper.motivation}",
                f"- Method: {paper.method_summary}",
                f"- Contributions: {', '.join(paper.main_contributions) or 'Not specified in the available abstract'}",
                (
                    "- Datasets or benchmarks: "
                    f"{', '.join(paper.datasets_or_benchmarks) or 'Not specified in the available abstract'}"
                ),
                f"- Evaluation: {paper.evaluation_summary}",
                f"- Limitations: {', '.join(paper.limitations) or 'Not specified in the available abstract'}",
                f"- Warnings: {', '.join(paper.unsupported_claim_warnings) or 'None'}",
                "",
            ]
        )
    for heading, values in [
        ("Major Challenges", research_map.major_challenges),
        ("Research Gaps", research_map.research_gaps),
        ("Promising Directions", research_map.promising_directions),
        ("Report Limitations", research_map.limitations_of_report),
    ]:
        lines.extend([f"## {heading}", ""])
        lines.extend([f"- {value}" for value in values] or ["- Not specified"])
        lines.append("")
    lines.extend(["## Source Links", ""])
    lines.append("Source links are included in the companion JSON export when available from search metadata.")
    return "\n".join(lines).strip() + "\n"


def export_markdown(research_map: ResearchMap, metadata: RunMetadata, output_dir: Path) -> Path:
    """Write Markdown report under the configured output directory."""

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{metadata.run_id}-{safe_slug(research_map.topic)}.md"
    path.write_text(research_map_to_markdown(research_map, metadata), encoding="utf-8")
    return path


def export_json(research_map: ResearchMap, metadata: RunMetadata, output_dir: Path) -> Path:
    """Write JSON artifact under the configured output directory."""

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{metadata.run_id}-{safe_slug(research_map.topic)}.json"
    payload = {"research_map": research_map.model_dump(), "metadata": metadata.model_dump()}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
