# Complaint Router & Agent Copilot

**MAAI7102 — Software Engineering and Programming · Final Project (Fall 2026–2027)**  
**Team Member & Contributions:** **Manea Alblooshi** (Solo) — system architecture, client YAML taxonomy design, FastAPI backend, PostgreSQL + `pgvector` hybrid store, OpenRouter Jev & LLM provider clients, deterministic refund/deadline policy guard, PII-safe logging, React 3-panel Agent Workspace + Team-Lead Review Queue + blinded `/study` runner, offline unit/integration/Playwright E2E test suites, Docker Compose deployment, CI pipeline, equal-budget HPO & frozen evaluation harness, and final report.

---

## Quick Start ($0 Offline — No API Keys Required)

```bash
git clone https://github.com/manea/complaint-router-copilot.git && cd complaint-router-copilot
uv sync --frozen && PROVIDER_MODE=stub uv run pytest -v      # Verify 53 offline tests ($0)
docker compose up -d --build --wait                           # Full UI http://localhost:3000 + API :8000
```

> Or run without Docker using two local terminals (`PROVIDER_MODE=stub SEED_DEMO_TICKETS=true uv run uvicorn complaint_router.api:app --port 8000` and `cd frontend && npm ci && npm run dev`).

---

## 1. Overview

**Complaint Router & Agent Copilot** is a configurable, human-in-the-loop customer support workbench that turns client-specific queues and policies from training data into YAML configuration:

1. **Route (Decision Model):** Classifies each incoming complaint into a client-configured queue (`choice`), urgency priority (`score`), and escalation flag (`noul`). Low-confidence routings (`confidence < τ_route`) automatically divert to a **Team-Lead Review Queue**; an in-memory cache guarantees zero duplicate provider calls on repeated complaints.
2. **Recall (`PostgreSQL + pgvector`):** Indexes historical resolved tickets and retrieves the **top-3 most similar resolved cases** using tunable hybrid dense (`BAAI/bge-small-en-v1.5` HNSW cosine) + lexical BM25 retrieval (`score = α·dense + (1-α)·BM25`).
3. **Draft (Grounded LLM):** Generates a concise reply grounded strictly in the complaint, top-3 resolved cases, and the client's policy file. Also serves as an automatic structured JSON fallback router if Jev experiences `429`/5xx/timeout outages.
4. **Check & Send Gate (Independent Verifier + Deterministic Code Guard):** Evaluates every draft on 4 semantic checks (*addresses issue, policy compliant, asks missing info, appropriate tone*) plus a **deterministic Python guard (`policy_rules.py`)** validating numeric refund caps, return windows, processing timelines, and forbidden promises. Re-checks fire after a **1.5 s typing debounce**, and `POST /tickets/{id}/send` enforces an atomic **HTTP `409 Conflict` stale-hash guard** whenever edited text diverges from the last verified SHA-256 `draft_hash`. Replies are never emailed automatically.

---

## 2. Project Structure

```text
complaint-router-copilot/
├── configs/
│   ├── queue_mapping.yaml              # Deterministic Tobi-Bueck 10->8 queue map (pinned HF SHA)
│   └── clients/
│       ├── acme_support.yaml           # Primary 8-queue enterprise taxonomy, SLAs & policy bounds
│       ├── acme_policy.md              # Human-readable resolution policy grounded in drafting
│       └── telecom_demo.yaml           # Second distinct 5-queue taxonomy (zero-code onboarding)
├── data/
│   ├── draft_checks_120.jsonl          # 60 deliberately flawed + 60 good drafts benchmark
│   ├── twitter_50_labelled.jsonl       # 50 genuine real inbound tweets (pinned SunidhiSriram/twcs)
│   └── samples/                        # Small committed fixtures (24 cases, 20 val tickets, 5 telecom)
├── src/complaint_router/
│   ├── api.py                          # FastAPI app, CORS, custom 422 handler, all REST endpoints
│   ├── config.py                       # Pydantic BaseSettings (safe startup even without API key)
│   ├── schemas.py                      # Strict Pydantic v2 contracts (extra="forbid")
│   ├── taxonomy.py                     # YAML client loader + dynamic Jev question builder
│   ├── privacy.py                      # PIIRedactingFilter + whitelisted SAFE_LOG_FIELDS logger
│   ├── policy_rules.py                 # Deterministic refund/return/processing/promise code guard
│   ├── db/
│   │   ├── migrations/001_init.sql     # PostgreSQL + pgvector vector(384) HNSW + PII-free audit_logs
│   │   ├── migrate.py                  # Idempotent transactional SQL migration runner
│   │   └── store.py                    # PostgresHybridStore, SQLiteHybridStore, HybridCaseStore
│   ├── providers/
│   │   ├── base.py                     # Vendor-independent Protocols (DecisionModel, DraftLLM, ...)
│   │   ├── jev.py                      # OpenRouter Decisions API client (/api/alpha/decisions)
│   │   ├── openrouter_llm.py           # OpenRouter Chat grounded drafter + JSON fallback router
│   │   ├── embeddings.py               # Local CPU BAAI/bge-small-en-v1.5 (fastembed) + hash stub
│   │   └── stubs.py                    # $0 deterministic offline stubs + fault-injection hooks
│   └── services/
│       ├── router_service.py           # Cache, routing, fallback, confidence gate, review, audit
│       └── copilot_service.py          # Recall, draft, check, HTTP 409 send guard, /study runner
├── frontend/                           # Vite + React + TypeScript 3-panel UI + Review + /study
│   ├── Dockerfile & nginx.conf         # Multi-stage build -> nginx serving SPA + /api/ proxy
│   └── e2e/workspace.spec.ts           # 4-flow Playwright E2E test suite
├── scripts/
│   ├── data_prep.py                    # Pinned HF download, dedup, stratified zero-leakage splits
│   ├── build_draft_checks_benchmark.py # Deterministic 120-item draft check benchmark generator
│   └── prepare_twitter_50.py           # Pinned HTTP Range fetcher for 50 real TWCS complaints
├── eval/
│   ├── hpo_baselines.py                # Equal-budget 24-config val HPO + hybrid retrieval alpha HPO
│   ├── run_eval.py                     # Frozen test_eval_400 + twitter_50 + Recall + Draft Checks
│   ├── score_user_study.py             # Paired timing + Wilcoxon/bootstrap CI + 2-grader Cohen's κ
│   └── results/                        # Committed JSON, CSVs, and 300-DPI evaluation figures
├── report/
│   ├── build_report.py                 # Strict <=4-page A4 Times New Roman PDF + Appendices builder
│   └── assets/                         # Playwright GUI screenshots for Appendix D
├── tests/                              # Offline unit, adversarial 422, PII, DB/pgvector, eval tests
├── Dockerfile & docker-compose.yml     # 1-command 3-container stack (pgvector + API + React nginx)
├── .env.example                        # Placeholder configuration template (zero secrets committed)
└── .github/workflows/ci.yml            # Ruff, pytest + pgvector service, frontend build, secret scan
```

---

## 3. Tested Environment, Prerequisites & Hardware

| Component | Tested Version / Specification |
|---|---|
| Operating System | Ubuntu Linux (`x86_64`) |
| Python | `3.14.7` (requires `>=3.12`; Docker image runs `python:3.12-slim`) |
| Package Manager | `uv 0.12.10` (`uv.lock` committed) |
| Frontend Toolchain | `Node.js v22.23.5`, `npm 10.9.9` (`frontend/package-lock.json` committed) |
| Containers | `Docker 29.1.3`, `Docker Compose v2.40.3` |
| Hardware | Standard CPU-only laptop/desktop (`>=4 GB RAM`, `~2 GB` free disk); **no GPU required** |

---

## 4. External Services, Datasets, Models & Paid API Requirements

### Paid API Requirements (Optional — `$0` Offline Mode Included)
- **Live AI Mode (`PROVIDER_MODE=live`):** Requires a single **OpenRouter** API key (`OPENROUTER_API_KEY`) for:
  - **TypeSafe AI Jev (`typesafe/jev-1.14`)** via `POST https://openrouter.ai/api/alpha/decisions` (`~$0.04 / 1M input tokens`, `~$0.00002 / call`).
  - **Drafting & Fallback LLM (`openai/gpt-4o-mini`)** via `POST https://openrouter.ai/api/v1/chat/completions` (`~$0.15 / 1M input`, `$0.60 / 1M output`).
  - Total measured spend for full live HPO + evaluation (`val` calibration + `test_eval_400` + `twitter_50` + `draft_checks_120`): **`$0.0609`** estimated / **`$0.0562`** billed on OpenRouter (enforced by a hard `--max-budget-usd` cap in `eval/hpo_baselines.py` and `eval/run_eval.py`).
- **Offline / Local `$0` Mode (Default):** The full FastAPI + React + `pgvector` Docker stack, all automated pytest & Playwright E2E suites, and the local HPO + frozen evaluation harness (`BAAI/bge-small-en-v1.5` CPU via `fastembed` + `scikit-learn` baselines + deterministic `policy_rules.py`) run **completely offline at `$0.00` with no API key**.

### Pinned Datasets & Models
- **Primary Corpus:** Hugging Face `Tobi-Bueck/customer-support-tickets` (CC BY-NC 4.0), pinned commit `ddf1c81a5475992c4fa6752bf1e8b4e31f07bbeb`, file `aa_dataset-tickets-multi-lang-5-2-50-version.csv` (verified SHA-256 `f187c090e59581c2bbf3aa1377c8db4dd647464ecf2ae51bf8966e42e0ed6bc0`). Reproducibly downloaded and split by `scripts/data_prep.py` (seed `42`; exact-text deduplication before splitting: `case_store=9,608`, `val=2,059`, frozen `test=2,059`, balanced `test_eval_400=400`).
- **Real-World Corpus:** Hugging Face public mirror `SunidhiSriram/twcs` (*Customer Support on Twitter*), pinned commit `b03fa0a7d338f210f7bae9ff9fdbe0f36d62a8b4`. Reproducibly fetched via HTTP byte-range in `scripts/prepare_twitter_50.py` and committed as `data/twitter_50_labelled.jsonl` (50 genuine inbound customer tweets across all 8 queues).
- **Local Embedding Model:** `BAAI/bge-small-en-v1.5` (384-dim, ONNX CPU via `fastembed`, `$0`).

---

## 5. Installation & Configuration

```bash
# 1. Clone and install backend dependencies from frozen lockfile
git clone https://github.com/manea/complaint-router-copilot.git
cd complaint-router-copilot
uv sync --frozen

# Optional: install CPU embeddings (fastembed), matplotlib, and WeasyPrint for eval & PDF builds
uv sync --frozen --extra eval

# 2. Install frontend dependencies
cd frontend && npm ci && cd ..

# 3. Create local configuration template (NEVER commit .env)
cp .env.example .env
# Optional: leave PROVIDER_MODE=stub for $0 offline mode, or set PROVIDER_MODE=live and
# OPENROUTER_API_KEY=<your_openrouter_key> for live Jev + LLM calls.
# Production defaults follow val-calibrated HPO: HYBRID_ALPHA=1.0, tau_route=0.60, tau_check=0.40,
# and explicit CORS_ALLOW_ORIGINS (defaulting to localhost ports 3000/5173).
```

---

## 6. Running the Application

### Option A — Full 3-Container Stack (`PostgreSQL+pgvector` + FastAPI + React/Nginx)
```bash
docker compose up -d --build --wait
# Open Web UI: http://localhost:3000
# API Health:  http://localhost:3000/api/health  (or http://localhost:8000/health)
# OpenAPI Docs: http://localhost:8000/docs
# Tear down cleanly:
docker compose down -v
```

### Option B — Local Dev Servers (`$0` Offline Stub Mode)
```bash
# Terminal 1: FastAPI backend with seeded demo tickets
PROVIDER_MODE=stub SEED_DEMO_TICKETS=true \
  uv run uvicorn complaint_router.api:app --host 127.0.0.1 --port 8000

# Terminal 2: React Vite UI (proxies /api -> http://127.0.0.1:8000)
cd frontend && npm run dev
# Open http://localhost:5173
```

### Main API Workflow (CLI / `curl`)
```bash
# Route a complaint (returns queue, priority, escalate, top-3 similar cases)
curl -s -X POST http://127.0.0.1:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{"customer_id":"C-10482","subject":"Duplicate September bill","message":"I was charged $85 twice for my September invoice. Please refund one charge."}'

# Generate draft -> check edited draft -> send with fresh draft_hash (stale hash returns HTTP 409)
curl -s -X POST http://127.0.0.1:8000/tickets/<TICKET_ID>/draft
curl -s -X POST http://127.0.0.1:8000/tickets/<TICKET_ID>/check \
  -H "Content-Type: application/json" -d '{"draft_text":"..."}'
curl -s -X POST http://127.0.0.1:8000/tickets/<TICKET_ID>/send \
  -H "Content-Type: application/json" -d '{"draft_text":"...","draft_hash":"<64-char-sha256>"}'
```

---

## 7. Testing Instructions

```bash
# 1. Static lint check
uv run ruff check .

# 2. Full offline backend test suite ($0, no API keys required)
PROVIDER_MODE=stub uv run pytest -v -W default

# 3. Live PostgreSQL + pgvector migration & HNSW integration test
docker run -d --name cr-pg-test -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=complaint_router -p 15432:5432 pgvector/pgvector:pg16
TEST_POSTGRES_URL="postgresql://postgres:postgres@127.0.0.1:15432/complaint_router" \
  uv run pytest tests/test_db_and_hybrid_store.py -v -W default
docker rm -f cr-pg-test

# 4. Frontend TypeScript build + 4-flow Playwright E2E suite
cd frontend && npm run build && npx playwright test && cd ..

# 5. Secret-pattern audit (matches GitHub Actions CI gate)
git grep -n -I -E '(sk-or-v1-[A-Za-z0-9]{16,}|sk-proj-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})' -- ':!.github/workflows/ci.yml' || echo "SECRET SCAN CLEAN"
```

---

## 8. Reproducible Data Prep, HPO, Evaluation & Report Build

```bash
# 1. Reproducibly download & build frozen disjoint splits (seed=42)
uv run python scripts/data_prep.py
uv run python scripts/build_draft_checks_benchmark.py
uv run python scripts/prepare_twitter_50.py

# 2. Run fair equal-budget validation HPO (24 configs per model + hybrid recall alpha)
uv run --extra eval python -m eval.hpo_baselines

# 3. Run single frozen evaluation pass ($0 local models + deterministic policy guard)
uv run --extra eval python -m eval.run_eval

# 4. Optional: include live OpenRouter Jev + LLM calls once valid OPENROUTER_API_KEY is set
#    (hard cumulative spend cap enforced; actual measured total spend ~$0.06)
OPENROUTER_API_KEY="<your_valid_key>" \
  uv run --extra eval python -m eval.hpo_baselines --live --max-budget-usd 2.00
OPENROUTER_API_KEY="<your_valid_key>" \
  uv run --extra eval python -m eval.run_eval --live --max-budget-usd 10.00

# 5. Score real classmate pilot CSVs exported from /study (once collected)
uv run python -m eval.score_user_study \
  --timing-csv path/to/timing.csv \
  --grader1-csv path/to/grader1.csv \
  --grader2-csv path/to/grader2.csv \
  --key-csv path/to/unblinding_key.csv \
  --out-json eval/results/user_study_results.json

# 6. Rebuild strict <=4-page A4 Times New Roman PDF + Appendices locked to exact commit SHA
HEAD_SHA=$(git rev-parse HEAD)
uv run --extra eval python report/build_report.py \
  --commit "$HEAD_SHA" \
  --output /tmp/MAAI7102_Final_Report_Manea_Alblooshi.pdf
```
