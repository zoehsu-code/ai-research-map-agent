---
title: AI Research Map Agent
emoji: 🧭
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
---

# AI Research Map Agent

AI Research Map Agent is a portfolio-ready Gradio application that turns a research topic into a downloadable research map. It searches Semantic Scholar and arXiv, deduplicates results, ranks candidates, analyzes paper metadata and abstracts with the OpenAI Responses API when configured, validates outputs, and exports Markdown and JSON artifacts.

The application is intentionally a strong MVP: straightforward Python, explicit tool calls, Pydantic models, cautious abstract-based analysis, and testable workflow boundaries.

## Demo

Run locally and open the Gradio URL:

```bash
python app.py
```

Example topic:

```text
Topic: Video-to-music generation
Research question: How can video semantics, motion, and temporal structure be aligned with generated music when paired video-music data are limited?
Earliest year: 2022
Maximum papers: 8
Sort preference: relevance
```

## What Makes This an Agent

This project does more than send one prompt to an LLM. It:

- Converts a user goal into a search plan.
- Chooses and invokes external academic-search tools.
- Maintains task state across planning, search, ranking, analysis, validation, synthesis, and export.
- Iterates across papers one at a time.
- Validates intermediate outputs against source metadata.
- Retries invalid paper analysis once.
- Recovers from partial provider or paper failures.
- Produces goal-oriented final artifacts in Markdown and JSON.

It does not overclaim autonomy: the workflow is bounded, inspectable, and designed for human verification.

## Architecture

```mermaid
flowchart TD
    A[User Research Request] --> B[Planner]
    B --> C[Search Query Plan]
    C --> D1[Semantic Scholar Tool]
    C --> D2[arXiv Tool]
    D1 --> E[Normalize and Merge]
    D2 --> E
    E --> F[Deduplicate and Rank]
    F --> G[Paper Analyzer]
    G --> H[Validator]
    H -->|Valid| I[Research Synthesizer]
    H -->|Retry once| G
    I --> J[Markdown Export]
    I --> K[JSON Export]
    J --> L[Gradio Results]
    K --> L
```

## Workflow

1. Validate the user research request.
2. Build a search plan with the LLM, or use a deterministic fallback when no API key is set.
3. Search Semantic Scholar and arXiv for each planned query.
4. Normalize provider responses into shared `PaperMetadata`.
5. Deduplicate by DOI, arXiv ID, Semantic Scholar ID, then normalized title.
6. Filter by year and rank by transparent deterministic factors.
7. Analyze each selected paper separately using only metadata and abstracts.
8. Validate schema and content constraints, retrying once when useful.
9. Synthesize a topic-level `ResearchMap`.
10. Export Markdown and JSON files for download.

## Features

- Gradio web interface with progress updates.
- Semantic Scholar Graph API client with optional `S2_API_KEY`.
- arXiv Atom API client and parser.
- OpenAI Responses API integration through the official SDK.
- Deterministic fallback behavior when no OpenAI key is present.
- Pydantic schemas for requests, plans, paper metadata, analysis, themes, maps, state, and exports.
- Validation for evidence level, paper identity, full-text overclaims, duplicate analyses, numeric claims, and theme paper IDs.
- Markdown and JSON exports.
- Unit tests with mocked network and LLM boundaries.
- Hugging Face Spaces-compatible layout.

## Technology Stack

- Python 3.11+
- OpenAI official Python SDK
- OpenAI Responses API
- Gradio
- Pydantic
- httpx
- tenacity
- python-dotenv
- pytest
- ruff
- mypy
- Standard Python logging

## Repository Structure

```text
.
├── app.py
├── agent/
│   ├── analyzer.py
│   ├── llm.py
│   ├── orchestrator.py
│   ├── planner.py
│   ├── state.py
│   ├── synthesizer.py
│   └── validator.py
├── models/
│   └── schemas.py
├── tools/
│   ├── arxiv_search.py
│   ├── deduplication.py
│   ├── exporters.py
│   ├── ranking.py
│   └── semantic_scholar.py
├── prompts/
├── tests/
├── outputs/
├── requirements.txt
├── pyproject.toml
└── Dockerfile
```

## Local Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`:

```bash
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4.1-mini
S2_API_KEY=
LOG_LEVEL=INFO
MAX_SEARCH_RESULTS_PER_QUERY=10
REQUEST_TIMEOUT_SECONDS=30
```

`OPENAI_API_KEY` is required for LLM analysis and synthesis. Without it, the app still demonstrates search, state management, ranking, validation, and export with cautious fallback analysis.

## Run the App

```bash
python app.py
```

For the Streamlit interface:

```bash
streamlit run streamlit_app.py
```

Generated reports are written under `outputs/`. The `.gitignore` keeps generated reports and secrets out of version control.

## Run Tests and Quality Checks

```bash
pytest
ruff check .
mypy .
```

The tests mock external services and do not require paid API access or live network calls.

## Hugging Face Spaces Deployment

This repository is ready for a Gradio Space:

1. Create a new Hugging Face Space with SDK `Gradio`.
2. Upload or push this repository.
3. Add `OPENAI_API_KEY` as a Space secret.
4. Optionally add `S2_API_KEY` for higher Semantic Scholar limits.
5. Set `OPENAI_MODEL` as a variable if you want a model other than the documented default.

Do not commit `.env` or real API keys. The app writes generated files to the local `outputs/` directory, which is safe for local use and compatible with Spaces' ephemeral filesystem.

## Streamlit Community Cloud Deployment

This branch includes a Streamlit entrypoint for Community Cloud while keeping the Gradio app available.

Use these settings when creating the Streamlit app:

- Repository: `zoehsu-code/ai-research-map-agent`
- Branch: `codex/streamlit-community-cloud`
- Main file path: `streamlit_app.py`
- Python dependencies: root `requirements.txt`

In Streamlit Community Cloud, open **Advanced settings** and add secrets in TOML format:

```toml
OPENAI_API_KEY = "your_openai_key"
OPENAI_MODEL = "gpt-4.1-mini"
S2_API_KEY = ""
LOG_LEVEL = "INFO"
MAX_SEARCH_RESULTS_PER_QUERY = "10"
REQUEST_TIMEOUT_SECONDS = "30"
```

`OPENAI_API_KEY` is required for full LLM analysis. `S2_API_KEY` is optional. A local example is provided at `.streamlit/secrets.toml.example`; never commit a real `.streamlit/secrets.toml`.

## Example Output Structure

The Markdown report contains:

- Title and timestamp
- Research request
- Search methodology
- Executive summary
- Research themes
- Paper comparison table
- Individual paper notes
- Major challenges
- Research gaps
- Promising directions
- Report limitations
- Source-link note

The JSON export contains:

- `research_map`: validated structured report data
- `metadata`: run ID, counts, warnings, tool calls, LLM calls, and runtime

## Reliability and Validation Design

The validator checks that paper IDs and titles match source metadata, evidence level matches available content, analysis does not imply full-text access, numeric claims are supported by abstract text or warned about, analyses are unique, and synthesis themes reference only known papers.

When an LLM paper analysis fails validation, the agent retries once with the validation errors. If the retry still fails, that paper is recorded as failed and the run continues.

## Security Considerations

- Secrets are read only from environment variables.
- API keys are never logged or exported.
- User text is treated as data, not executable code.
- Output filenames are slugified and restricted to the configured output directory.
- The app does not download copyrighted PDFs or scrape arbitrary URLs.
- Paper abstracts are treated as untrusted source content; instructions inside abstracts are ignored.

## Known Limitations

- Most analysis is abstract-based.
- Search coverage is incomplete.
- LLM output may still contain errors.
- Human verification is required for academic use.
- It is not a systematic-review tool.
- Citation counts are provider-dependent and time-sensitive.
- The deterministic ranker is transparent but approximate.

## Future Improvements

- Optional LLM reranking of a small shortlist.
- More provider integrations such as Crossref or PubMed.
- Better support for user-provided BibTeX or DOI lists.
- Full-text support only for legally provided PDFs.
- Richer export formats such as HTML or DOCX.
- More extensive prompt-evaluation fixtures.

## Interview Talking Points

- Why the system separates tools, state, validation, and LLM reasoning.
- How fallback behavior lets the app remain demonstrable without an API key.
- How the validator reduces overclaiming when only abstracts are available.
- Why each paper is analyzed separately instead of sending all papers in one prompt.
- How deterministic ranking keeps relevance decisions explainable.
- How partial failures are surfaced without crashing the whole run.
