"""Mutable run state for the research map agent."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from models.schemas import AgentStage, PaperAnalysis, PaperMetadata, ResearchRequest, SearchPlan


class AgentState(BaseModel):
    """Tracks workflow progress, counters, warnings, and intermediate artifacts."""

    run_id: str
    request: ResearchRequest
    search_plan: SearchPlan | None = None
    raw_search_results: list[PaperMetadata] = Field(default_factory=list)
    normalized_papers: list[PaperMetadata] = Field(default_factory=list)
    selected_papers: list[PaperMetadata] = Field(default_factory=list)
    completed_analyses: list[PaperAnalysis] = Field(default_factory=list)
    failed_papers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    current_stage: AgentStage = AgentStage.INITIALIZED
    tool_call_count: int = 0
    llm_call_count: int = 0
    start_time: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completion_time: datetime | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    def set_stage(self, stage: AgentStage) -> None:
        self.current_stage = stage

    def finish(self) -> None:
        self.current_stage = AgentStage.COMPLETED
        self.completion_time = datetime.now(UTC)

    def fail(self, message: str) -> None:
        self.current_stage = AgentStage.FAILED
        self.warnings.append(message)
        self.completion_time = datetime.now(UTC)

    @property
    def runtime_seconds(self) -> float:
        end = self.completion_time or datetime.now(UTC)
        return round((end - self.start_time).total_seconds(), 3)

