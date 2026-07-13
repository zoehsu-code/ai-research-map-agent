"""Streamlit interface for Streamlit Community Cloud deployment."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Literal, cast

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from agent.orchestrator import ResearchMapAgent
from config import Settings, configure_logging
from models.schemas import ExportBundle, ResearchRequest

STREAMLIT_SECRET_KEYS = (
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "S2_API_KEY",
    "LOG_LEVEL",
    "MAX_SEARCH_RESULTS_PER_QUERY",
    "REQUEST_TIMEOUT_SECONDS",
)


def apply_streamlit_secrets() -> None:
    """Expose Streamlit secrets as environment variables for shared config code."""

    for key in STREAMLIT_SECRET_KEYS:
        if os.getenv(key):
            continue
        try:
            value = st.secrets.get(key)
        except Exception:
            value = None
        if value:
            os.environ[key] = str(value)


def paper_table(bundle: ExportBundle) -> pd.DataFrame:
    """Create a compact paper comparison table for Streamlit."""

    years = {paper.paper_id: paper.year for paper in bundle.selected_papers}
    urls = {paper.paper_id: paper.url for paper in bundle.selected_papers}
    return pd.DataFrame(
        [
            {
                "Paper": paper.title,
                "Year": years.get(paper.paper_id),
                "Evidence": paper.evidence_level,
                "Confidence": round(paper.confidence, 2),
                "Problem": paper.problem,
                "Method": paper.method_summary,
                "Topic relevance": paper.relationship_to_topic,
                "Source": urls.get(paper.paper_id),
            }
            for paper in bundle.research_map.papers
        ]
    )


def run_research_agent(request: ResearchRequest) -> tuple[list[str], ExportBundle | None, str | None]:
    """Run the async agent from Streamlit's synchronous execution model."""

    async def collect() -> tuple[list[str], ExportBundle | None]:
        settings = Settings.from_env()
        configure_logging(settings)
        agent = ResearchMapAgent(settings)
        updates: list[str] = []
        final_bundle: ExportBundle | None = None
        async for message, maybe_bundle in agent.run(request):
            updates.append(message)
            if maybe_bundle is not None:
                final_bundle = maybe_bundle
        return updates, final_bundle

    try:
        updates, bundle = asyncio.run(collect())
    except Exception as exc:
        return [], None, str(exc)
    return updates, bundle, None


def render_download_button(label: str, path: str, mime: str) -> None:
    """Render a Streamlit download button for an exported artifact."""

    artifact = Path(path)
    st.download_button(
        label=label,
        data=artifact.read_bytes(),
        file_name=artifact.name,
        mime=mime,
        use_container_width=True,
    )


def main() -> None:
    """Render the Streamlit app."""

    apply_streamlit_secrets()
    st.set_page_config(page_title="AI Research Map Agent", page_icon="🧭", layout="wide")
    st.title("AI Research Map Agent")
    st.caption("Search academic papers, validate abstract-based analysis, and export a research map.")

    with st.sidebar:
        st.header("Research request")
        topic = st.text_input("Research topic", value="Video-to-music generation")
        research_question = st.text_area(
            "Optional research question",
            value=(
                "How can video semantics, motion, and temporal structure be aligned with generated music "
                "when paired video-music data are limited?"
            ),
            height=140,
        )
        earliest_year = st.number_input("Earliest publication year", min_value=1900, max_value=2100, value=2022, step=1)
        max_papers = st.slider("Maximum papers", min_value=1, max_value=15, value=8, step=1)
        sort_by_raw = st.selectbox("Sort preference", options=["relevance", "recency"], index=0)
        run_button = st.button("Run research agent", type="primary", use_container_width=True)

    if not os.getenv("OPENAI_API_KEY"):
        st.warning(
            "OPENAI_API_KEY is not configured. Search and fallback exports can run, but full LLM analysis requires "
            "adding the key in Streamlit Community Cloud secrets."
        )

    if not run_button:
        st.info("Enter a topic and click Run research agent.")
        return

    sort_by = cast(Literal["relevance", "recency"], sort_by_raw)
    try:
        request = ResearchRequest(
            topic=topic,
            research_question=research_question,
            earliest_year=int(earliest_year) if earliest_year else None,
            max_papers=max_papers,
            sort_by=sort_by,
        )
    except ValidationError as exc:
        st.error(f"Input error: {exc.errors()[0]['msg']}")
        return

    with st.status("Running research workflow...", expanded=True) as status:
        updates, bundle, error = run_research_agent(request)
        for update in updates:
            st.write(update)
        if error:
            status.update(label="Run failed", state="error")
            st.error(error)
            return
        status.update(label="Research map completed", state="complete")

    if bundle is None:
        st.error("The run completed without an export bundle.")
        return

    st.subheader("Executive Summary")
    st.write(bundle.research_map.executive_summary)

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Paper Comparison")
        st.dataframe(paper_table(bundle), use_container_width=True, hide_index=True)
    with right:
        st.subheader("Downloads")
        render_download_button("Download Markdown", bundle.markdown_path, "text/markdown")
        render_download_button("Download JSON", bundle.json_path, "application/json")

    st.subheader("Research Themes")
    for theme in bundle.research_map.themes:
        with st.expander(theme.name, expanded=True):
            st.write(theme.description)
            st.markdown(f"**Papers:** {', '.join(theme.paper_ids) or 'None'}")
            st.markdown(f"**Shared approaches:** {', '.join(theme.shared_approaches) or 'Not specified'}")
            st.markdown(f"**Open questions:** {', '.join(theme.open_questions) or 'Not specified'}")

    with st.expander("Warnings, failed papers, and run metadata"):
        if bundle.warnings:
            st.markdown("\n".join(f"- {warning}" for warning in bundle.warnings))
        else:
            st.write("No warnings.")
        if bundle.failed_papers:
            st.markdown("**Failed papers**")
            st.markdown("\n".join(f"- `{paper_id}`" for paper_id in bundle.failed_papers))
        st.json(bundle.metadata.model_dump())


if __name__ == "__main__":
    main()

