"""Validation logic for LLM-produced analysis and synthesis."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from models.schemas import PaperAnalysis, PaperMetadata, ResearchMap

FULL_TEXT_CLAIMS = ("full paper", "full text", "pdf", "we read", "the paper states")


@dataclass
class ValidationResult:
    """Content validation result with recoverable warnings."""

    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?%?\b", text))


def validate_paper_analysis(analysis: PaperAnalysis, paper: PaperMetadata) -> ValidationResult:
    """Validate schema-compatible analysis against source metadata."""

    errors: list[str] = []
    warnings: list[str] = []
    if analysis.paper_id != paper.paper_id:
        errors.append("paper_id does not match source metadata")
    if analysis.title.strip().lower() != paper.title.strip().lower():
        errors.append("title does not match source metadata")
    if not paper.abstract and analysis.evidence_level != "title_only":
        errors.append("evidence_level must be title_only when no abstract is available")
    if paper.abstract and analysis.evidence_level == "title_only":
        warnings.append("analysis used title_only despite an available abstract")
    combined = " ".join(
        [
            analysis.problem,
            analysis.motivation,
            analysis.method_summary,
            analysis.evaluation_summary,
            analysis.relationship_to_topic,
            " ".join(analysis.main_contributions),
            " ".join(analysis.datasets_or_benchmarks),
            " ".join(analysis.limitations),
        ]
    ).lower()
    if any(claim in combined for claim in FULL_TEXT_CLAIMS):
        errors.append("analysis implies full-text access")
    source_numbers = _numbers(paper.abstract or "")
    claimed_numbers = _numbers(combined)
    unsupported_numbers = claimed_numbers - source_numbers
    if unsupported_numbers:
        warnings.append(f"numeric claims not found in abstract: {', '.join(sorted(unsupported_numbers))}")
    if analysis.datasets_or_benchmarks and not paper.abstract:
        warnings.append("dataset claims are unsupported because no abstract is available")
    return ValidationResult(valid=not errors, errors=errors, warnings=warnings)


def validate_unique_analyses(analyses: list[PaperAnalysis]) -> ValidationResult:
    """Ensure no paper is analyzed twice."""

    ids = [analysis.paper_id for analysis in analyses]
    duplicates = sorted({paper_id for paper_id in ids if ids.count(paper_id) > 1})
    if duplicates:
        return ValidationResult(valid=False, errors=[f"duplicate paper analyses: {', '.join(duplicates)}"])
    return ValidationResult(valid=True)


def validate_research_map(research_map: ResearchMap) -> ValidationResult:
    """Programmatic synthesis checks beyond Pydantic validation."""

    paper_ids = {paper.paper_id for paper in research_map.papers}
    invalid = sorted({pid for theme in research_map.themes for pid in theme.paper_ids if pid not in paper_ids})
    if invalid:
        return ValidationResult(valid=False, errors=[f"unknown theme paper IDs: {', '.join(invalid)}"])
    return ValidationResult(valid=True)
