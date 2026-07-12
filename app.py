"""Gradio web interface for the AI Research Map Agent."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Literal, cast

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "ai-research-map-agent-mpl"))

import gradio as gr
import pandas as pd
from pydantic import ValidationError

from agent.orchestrator import ResearchMapAgent
from config import Settings, configure_logging
from models.schemas import ExportBundle, ResearchRequest

settings = Settings.from_env()
configure_logging(settings)
LOGGER = logging.getLogger(__name__)


def _empty_outputs(status: str) -> tuple[str, str, pd.DataFrame, str, str | None, str | None, str]:
    return status, "", pd.DataFrame(), "", None, None, ""


def _themes_markdown(bundle: ExportBundle) -> str:
    lines: list[str] = []
    for theme in bundle.research_map.themes:
        lines.append(f"### {theme.name}")
        lines.append(theme.description)
        lines.append(f"**Papers:** {', '.join(theme.paper_ids) or 'None'}")
        lines.append("")
    return "\n".join(lines).strip()


def _paper_table(bundle: ExportBundle) -> pd.DataFrame:
    years = {paper.paper_id: paper.year for paper in bundle.selected_papers}
    return pd.DataFrame(
        [
            {
                "Paper": paper.title,
                "Year": years.get(paper.paper_id),
                "Problem": paper.problem,
                "Main method": paper.method_summary,
                "Topic relevance": paper.relationship_to_topic,
                "Evidence": paper.evidence_level,
                "Confidence": round(paper.confidence, 2),
            }
            for paper in bundle.research_map.papers
        ]
    )


def _technical_summary(bundle: ExportBundle) -> str:
    meta = bundle.metadata
    return (
        f"- Run ID: `{meta.run_id}`\n"
        f"- Search results: {meta.search_result_count}\n"
        f"- After deduplication: {meta.deduplicated_count}\n"
        f"- Analyzed: {meta.analyzed_count}\n"
        f"- Failed: {meta.failed_count}\n"
        f"- Tool calls: {meta.tool_call_count}\n"
        f"- LLM calls: {meta.llm_call_count}\n"
        f"- Runtime: {meta.runtime_seconds:.2f}s"
    )


async def run_agent(
    topic: str,
    research_question: str,
    earliest_year: float | None,
    max_papers: float,
    sort_by: str,
) -> Any:
    """Gradio async generator that streams progress and final artifacts."""

    try:
        sort_preference = cast(
            Literal["relevance", "recency"],
            sort_by if sort_by in ("relevance", "recency") else "relevance",
        )
        request = ResearchRequest(
            topic=topic,
            research_question=research_question,
            earliest_year=int(earliest_year) if earliest_year else None,
            max_papers=int(max_papers),
            sort_by=sort_preference,
        )
    except ValidationError as exc:
        yield _empty_outputs(f"Input error: {exc.errors()[0]['msg']}")
        return

    agent = ResearchMapAgent(settings)
    try:
        async for message, bundle in agent.run(request):
            if bundle is None:
                yield _empty_outputs(message)
            else:
                warnings = "\n".join(f"- {warning}" for warning in bundle.warnings) or "No warnings."
                if bundle.failed_papers:
                    warnings += "\n\nFailed papers:\n" + "\n".join(f"- {paper_id}" for paper_id in bundle.failed_papers)
                yield (
                    message,
                    bundle.research_map.executive_summary,
                    _paper_table(bundle),
                    _themes_markdown(bundle),
                    bundle.markdown_path,
                    bundle.json_path,
                    warnings + "\n\n" + _technical_summary(bundle),
                )
    except Exception as exc:
        LOGGER.exception("Research map run failed")
        yield _empty_outputs(f"Run failed: {exc}")


with gr.Blocks(title="AI Research Map Agent") as demo:
    gr.Markdown("# AI Research Map Agent")
    gr.Markdown("Search academic papers, validate abstract-based analysis, and export a research map.")
    with gr.Row():
        with gr.Column(scale=1):
            topic_input = gr.Textbox(label="Research topic", placeholder="Video-to-music generation")
            question_input = gr.Textbox(
                label="Optional research question",
                lines=4,
                placeholder="How can video semantics, motion, and temporal structure be aligned with generated music?",
            )
            year_input = gr.Number(label="Earliest publication year", value=2022, precision=0)
            max_papers_input = gr.Slider(label="Maximum papers", minimum=1, maximum=15, value=8, step=1)
            sort_input = gr.Dropdown(label="Sort preference", choices=["relevance", "recency"], value="relevance")
            run_button = gr.Button("Run research agent", variant="primary")
        with gr.Column(scale=2):
            status_output = gr.Markdown(label="Status")
            summary_output = gr.Markdown(label="Executive summary")
            table_output = gr.Dataframe(label="Paper comparison", wrap=True)
            themes_output = gr.Markdown(label="Research themes")
            with gr.Row():
                markdown_file = gr.File(label="Download Markdown")
                json_file = gr.File(label="Download JSON")
            technical_output = gr.Markdown(label="Warnings and technical run summary")

    run_button.click(
        run_agent,
        inputs=[topic_input, question_input, year_input, max_papers_input, sort_input],
        outputs=[
            status_output,
            summary_output,
            table_output,
            themes_output,
            markdown_file,
            json_file,
            technical_output,
        ],
    )


if __name__ == "__main__":
    demo.launch()
