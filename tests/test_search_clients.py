"""Search client parsing and normalization tests."""

from __future__ import annotations

from tools.arxiv_search import parse_arxiv_xml
from tools.semantic_scholar import normalize_s2_paper


def test_semantic_scholar_response_normalization() -> None:
    paper = normalize_s2_paper(
        {
            "paperId": "abc",
            "title": "A Paper",
            "abstract": "Abstract",
            "authors": [{"name": "Zoe"}],
            "year": 2024,
            "venue": "Conf",
            "citationCount": 7,
            "url": "https://example.com",
            "externalIds": {"DOI": "10/test", "ArXiv": "2401.1"},
            "publicationDate": "2024-01-01",
        }
    )
    assert paper is not None
    assert paper.paper_id == "abc"
    assert paper.doi == "10/test"
    assert paper.source == ["semantic_scholar"]


def test_semantic_scholar_empty_result_handling() -> None:
    assert normalize_s2_paper({"paperId": "", "title": ""}) is None


def test_arxiv_xml_parsing() -> None:
    xml = """<?xml version="1.0"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>http://arxiv.org/abs/2401.00001v2</id>
        <published>2024-01-01T00:00:00Z</published>
        <title> Video Music </title>
        <summary> A method. </summary>
        <author><name>Alice</name></author>
        <arxiv:doi>10.123/test</arxiv:doi>
      </entry>
    </feed>"""
    papers = parse_arxiv_xml(xml)
    assert len(papers) == 1
    assert papers[0].arxiv_id == "2401.00001"
    assert papers[0].authors == ["Alice"]


def test_arxiv_malformed_xml_returns_empty() -> None:
    assert parse_arxiv_xml("<bad") == []

