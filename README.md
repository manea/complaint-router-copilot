# Complaint Router & Agent Copilot

Configurable zero-shot customer complaint routing, similar resolved-case retrieval, grounded reply drafting, and independent verification checks (with human-in-the-loop send control).

*(Full setup, architecture, evaluation, and reproducibility guide will be finalized in WP7.)*

## Quick Start (Offline Stub Mode — `$0`, No API Key Required)

```bash
uv sync
uv run pytest
uv run ruff check .
uv run uvicorn complaint_router.api:app --reload
```
