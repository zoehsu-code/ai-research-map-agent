"""Structured data models used throughout the research map workflow."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ResearchRequest(BaseModel):
    """User-supplied research task."""

    topic: str
    research_question: str | None = None
    earliest_year: int | None = None
    max_papers: int = Field(default=8, ge=1, le=15)
    sort_by: Literal["relevance", "recency"] = "relevance"

    @field_validator("topic")
    @classmethod
    def topic_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("topic cannot be blank")
        return value

    @field_validator("research_question")
    @classmethod
    def trim_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("earliest_year")
    @classmethod
    def year_is_reasonable(cls, value: int | None) -> int | None:
        if value is None:
            return None
        current_year = datetime.now(UTC).year
        if value < 1900 or value > current_year + 1:
            raise ValueError(f"earliest_year must be between 1900 and {current_year + 1}")
        return value


class SearchPlan(BaseModel):
    """LLM or fallback generated plan for academic search."""

    interpreted_topic: str
    research_goal: str
    queries: list[str] = Field(min_length=1, max_length=8)
    inclusion_criteria: list[str] = Field(default_factory=list)
    exclusion_criteria: list[str] = Field(default_factory=list)

    @field_validator("queries")
    @classmethod
    def clean_queries(cls, value: list[str]) -> list[str]:
        cleaned = []
        for query in value:
            query = " ".join(query.strip().split())
            if query and query not in cleaned:
                cleaned.append(query)
        if not cleaned:
            raise ValueError("at least one search query is required")
        return cleaned[:6]


class PaperMetadata(BaseModel):
    """Normalized paper metadata from academic search tools."""

    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    abstract: str | None = None
    venue: str | None = None
    citation_count: int | None = None
    url: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    source: list[str] = Field(default_factory=list)
    publication_date: str | None = None
    ranking_score: float | None = None
    ranking_explanation: str | None = None

    @field_validator("title", "paper_id")
    @classmethod
    def required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("required text field cannot be blank")
        return value

    @field_validator("abstract", "venue", "url", "doi", "arxiv_id", "publication_date", "ranking_explanation")
    @classmethod
    def normalize_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = " ".join(value.strip().split())
        return value or None

    @field_validator("source")
    @classmethod
    def source_required(cls, value: list[str]) -> list[str]:
        cleaned = sorted({item.strip() for item in value if item.strip()})
        if not cleaned:
            raise ValueError("source must contain at least one provider")
        return cleaned


EvidenceLevel = Literal["title_only", "abstract_only", "metadata_and_abstract"]


class PaperAnalysis(BaseModel):
    """Structured analysis for one paper, based only on supplied metadata."""

    paper_id: str
    title: str
    problem: str
    motivation: str
    method_summary: str
    key_components: list[str] = Field(default_factory=list)
    main_contributions: list[str] = Field(default_factory=list)
    datasets_or_benchmarks: list[str] = Field(default_factory=list)
    evaluation_summary: str
    limitations: list[str] = Field(default_factory=list)
    relationship_to_topic: str
    evidence_level: EvidenceLevel
    confidence: float = Field(ge=0.0, le=1.0)
    unsupported_claim_warnings: list[str] = Field(default_factory=list)

    @field_validator(
        "paper_id",
        "title",
        "problem",
        "motivation",
        "method_summary",
        "evaluation_summary",
        "relationship_to_topic",
    )
    @classmethod
    def no_blank_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("required analysis text cannot be blank")
        return value


class ResearchTheme(BaseModel):
    """A topic-level cluster of related papers."""

    name: str
    description: str
    paper_ids: list[str] = Field(default_factory=list)
    shared_approaches: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


class ResearchMap(BaseModel):
    """Final research map artifact."""

    topic: str
    research_question: str | None
    executive_summary: str
    themes: list[ResearchTheme]
    common_methods: list[str]
    common_datasets: list[str]
    major_challenges: list[str]
    research_gaps: list[str]
    promising_directions: list[str]
    papers: list[PaperAnalysis]
    generated_at: str
    limitations_of_report: list[str]

    @model_validator(mode="after")
    def validate_theme_paper_ids(self) -> ResearchMap:
        paper_ids = {paper.paper_id for paper in self.papers}
        invalid = sorted({pid for theme in self.themes for pid in theme.paper_ids if pid not in paper_ids})
        if invalid:
            raise ValueError(f"themes reference unknown paper IDs: {', '.join(invalid)}")
        return self


class AgentStage(StrEnum):
    """Controlled workflow stages for observability and UI progress."""

    INITIALIZED = "initialized"
    PLANNING = "planning"
    SEARCHING = "searching"
    DEDUPLICATING = "deduplicating"
    RANKING = "ranking"
    ANALYZING = "analyzing"
    VALIDATING = "validating"
    SYNTHESIZING = "synthesizing"
    EXPORTING = "exporting"
    COMPLETED = "completed"
    FAILED = "failed"


class RunMetadata(BaseModel):
    """Safe, non-secret run metadata exported with the JSON artifact."""

    run_id: str
    search_result_count: int
    deduplicated_count: int
    analyzed_count: int
    failed_count: int
    tool_call_count: int
    llm_call_count: int
    runtime_seconds: float
    warnings: list[str]


class ExportBundle(BaseModel):
    """Paths and display data returned by the orchestrator."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    research_map: ResearchMap
    metadata: RunMetadata
    markdown_path: str
    json_path: str
    selected_papers: list[PaperMetadata]
    failed_papers: list[str]
    warnings: list[str]
