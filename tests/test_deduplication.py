"""Deduplication tests."""

from __future__ import annotations

from models.schemas import PaperMetadata
from tools.deduplication import deduplicate_papers, normalize_title


def make_paper(title: str, paper_id: str, doi: str | None = None, arxiv_id: str | None = None) -> PaperMetadata:
    return PaperMetadata(paper_id=paper_id, title=title, doi=doi, arxiv_id=arxiv_id, source=["test"])


def test_title_normalization() -> None:
    assert normalize_title("Video-to-Music Generation: Version 2!") == "video to music generation"


def test_doi_based_deduplication() -> None:
    papers = [make_paper("A", "p1", doi="10/X"), make_paper("A revised", "p2", doi="10/x")]
    assert len(deduplicate_papers(papers)) == 1


def test_arxiv_id_deduplication() -> None:
    papers = [make_paper("A", "p1", arxiv_id="2401.00001"), make_paper("A other", "p2", arxiv_id="2401.00001")]
    assert len(deduplicate_papers(papers)) == 1


def test_slight_title_punctuation_deduplication() -> None:
    papers = [make_paper("Video to Music Generation", "title:1"), make_paper("Video-to-Music Generation!", "title:2")]
    assert len(deduplicate_papers(papers)) == 1


def test_superficially_similar_titles_not_merged() -> None:
    papers = [make_paper("Video Music Generation", "p1"), make_paper("Video Music Retrieval", "p2")]
    assert len(deduplicate_papers(papers)) == 2


def test_metadata_merging_preserves_richer_abstract() -> None:
    first = make_paper("A", "p1", doi="10/a").model_copy(update={"abstract": "short", "source": ["semantic_scholar"]})
    second = make_paper("A", "p2", doi="10/a").model_copy(
        update={"abstract": "a much longer abstract", "source": ["arxiv"]}
    )
    merged = deduplicate_papers([first, second])[0]
    assert merged.abstract == "a much longer abstract"
    assert merged.source == ["arxiv", "semantic_scholar"]
