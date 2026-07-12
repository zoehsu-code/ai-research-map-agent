"""Analysis validation tests."""

from __future__ import annotations

from agent.validator import validate_paper_analysis


def test_invalid_paper_analysis_rejection(paper, analysis) -> None:  # type: ignore[no-untyped-def]
    bad = analysis.model_copy(update={"paper_id": "wrong"})
    result = validate_paper_analysis(bad, paper)
    assert not result.valid


def test_evidence_level_validation(paper, analysis) -> None:  # type: ignore[no-untyped-def]
    no_abstract = paper.model_copy(update={"abstract": None})
    bad = analysis.model_copy(update={"evidence_level": "metadata_and_abstract"})
    result = validate_paper_analysis(bad, no_abstract)
    assert not result.valid


def test_unsupported_numeric_claim_warning_logic(paper, analysis) -> None:  # type: ignore[no-untyped-def]
    claim = analysis.model_copy(update={"evaluation_summary": "Achieves 99.9% accuracy."})
    result = validate_paper_analysis(claim, paper)
    assert result.valid
    assert result.warnings


def test_full_text_claim_rejected(paper, analysis) -> None:  # type: ignore[no-untyped-def]
    claim = analysis.model_copy(update={"method_summary": "After reading the full paper, the method is clear."})
    result = validate_paper_analysis(claim, paper)
    assert not result.valid

