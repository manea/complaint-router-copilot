"""Tests for pgvector SQL migration, hybrid dense+BM25 retrieval, SQLite & Postgres stores."""

from __future__ import annotations

import builtins
import logging
import math
import os
import re
from pathlib import Path

import pytest

from complaint_router.db.migrate import MIGRATIONS_DIR, apply_migrations, list_migration_files
from complaint_router.db.store import (
    HybridCaseStore,
    PostgresHybridStore,
    SQLiteHybridStore,
    format_pgvector_literal,
)
from complaint_router.providers.base import ResolvedCaseRecord
from complaint_router.providers.embeddings import HashEmbeddingModel, LocalBGEEmbeddingModel

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_migration_001_init_sql_defines_pgvector_hnsw_and_pii_free_audit() -> None:
    files = list_migration_files(MIGRATIONS_DIR)
    assert [f.name for f in files] == ["001_init.sql"]
    sql = files[0].read_text(encoding="utf-8")

    assert "CREATE EXTENSION IF NOT EXISTS vector;" in sql
    assert "vector(384)" in sql
    assert "USING hnsw (embedding vector_cosine_ops)" in sql
    for table in (
        "resolved_cases",
        "tickets",
        "draft_versions",
        "audit_logs",
        "user_study_events",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in sql

    # Extract audit_logs table definition and prove PII columns are structurally absent
    match = re.search(r"CREATE TABLE IF NOT EXISTS audit_logs\s*\((.*?)\);", sql, re.DOTALL)
    assert match is not None
    audit_ddl = match.group(1).lower()
    for forbidden_col in ("customer_id", "message", "subject", "draft_text", "body"):
        assert forbidden_col not in audit_ddl, (
            f"Forbidden PII column '{forbidden_col}' in audit_logs"
        )


def test_hash_and_bge_embedding_models_and_pgvector_literal() -> None:
    emb = HashEmbeddingModel(dimensions=384)
    vecs = emb.embed(["Duplicate billing invoice charge", "Duplicate billing invoice charge"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 384
    assert vecs[0] == vecs[1]
    norm = math.sqrt(sum(v * v for v in vecs[0]))
    assert norm == pytest.approx(1.0, abs=1e-4)

    lit = format_pgvector_literal([0.1, -0.25, 0.5])
    assert lit == "[0.100000,-0.250000,0.500000]"

    # LocalBGEEmbeddingModel logs warning cleanly when falling back to HashEmbeddingModel
    bge = LocalBGEEmbeddingModel(fallback_to_hash=True)
    bge_vecs = bge.embed(["VPN connectivity error on MacBook"])
    assert len(bge_vecs) == 1 and len(bge_vecs[0]) == 384


def test_bge_fallback_emits_warning_when_fastembed_missing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        if name == "fastembed":
            raise ImportError("simulated missing fastembed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    bge = LocalBGEEmbeddingModel(fallback_to_hash=True)
    with caplog.at_level(logging.WARNING, logger="complaint_router.embeddings"):
        vecs = bge.embed(["Duplicate invoice charge"])
    assert len(vecs) == 1 and len(vecs[0]) == 384
    assert any("HashEmbeddingModel" in rec.message for rec in caplog.records)


def test_hybrid_case_store_supports_tunable_alpha_and_client_isolation() -> None:
    store = HybridCaseStore.from_jsonl(
        REPO_ROOT / "data" / "samples" / "resolved_cases.jsonl",
        default_client_id="acme_support",
        hybrid_alpha=0.65,
    )
    assert store.count("acme_support") == 24
    assert store.count("telecom_demo") == 0

    # Add a clear canonical billing case so retrieval ranking is deterministic across all alphas
    store.add_cases(
        [
            ResolvedCaseRecord(
                case_id="CANON-BILL-1",
                client_id="acme_support",
                subject="Duplicate billing invoice payment charge",
                body="Charged twice on September billing invoice; issued $85 refund.",
                resolution="Verified duplicate settlement and refunded $85 within 5-10 days.",
                queue="billing_and_payments",
            )
        ]
    )

    for alpha in (0.0, 0.5, 1.0):
        hits = store.retrieve(
            "Duplicate billing invoice payment",
            "I was charged twice on my September billing invoice and need a refund.",
            client_id="acme_support",
            top_k=3,
            alpha=alpha,
        )
        assert len(hits) == 3
        assert all(0.0 <= h.similarity <= 1.0 for h in hits)
        assert hits[0].case_id == "CANON-BILL-1"
        assert hits[0].queue == "billing_and_payments"


def test_sqlite_hybrid_store_persists_cases_across_reopen(tmp_path: Path) -> None:
    db_file = tmp_path / "router.sqlite3"
    s1 = SQLiteHybridStore(db_file, hybrid_alpha=0.6)
    s1.add_cases(
        [
            ResolvedCaseRecord(
                case_id="SQ-1",
                client_id="acme_support",
                subject="Duplicate September billing invoice",
                body="Charged twice for monthly subscription billing invoice.",
                resolution="Issued $85 refund processed within 5-10 business days.",
                queue="billing_and_payments",
            ),
            ResolvedCaseRecord(
                case_id="SQ-2",
                client_id="acme_support",
                subject="Office VPN failure",
                body="MacBook VPN client fails after certificate rotation.",
                resolution="Re-imported updated VPN profile.",
                queue="it_support",
            ),
        ]
    )
    s1.close()

    # Reopen from disk and confirm durability + retrieval
    s2 = SQLiteHybridStore(db_file, hybrid_alpha=0.6)
    try:
        assert s2.count("acme_support") == 2
        hits = s2.retrieve(
            "Double charge invoice",
            "My monthly billing invoice was charged twice.",
            client_id="acme_support",
            top_k=2,
        )
        assert hits[0].case_id == "SQ-1"
    finally:
        s2.close()


def test_postgres_pgvector_migration_and_hybrid_retrieval_integration() -> None:
    db_url = os.environ.get("TEST_POSTGRES_URL", "").strip()
    if not db_url:
        pytest.skip("Set TEST_POSTGRES_URL to run live PostgreSQL + pgvector integration test")

    # Apply migration twice to prove idempotency
    apply_migrations(db_url)
    second_run = apply_migrations(db_url)
    assert second_run == []

    pg = PostgresHybridStore(db_url, hybrid_alpha=0.65)
    assert pg.ping() is True
    pg.add_cases(
        [
            ResolvedCaseRecord(
                case_id="PG-CASE-1",
                client_id="acme_support",
                subject="Duplicate billing payment on September invoice",
                body="Customer charged twice for monthly invoice; verified duplicate charge.",
                resolution="Issued $85 refund processed within 5-10 business days.",
                queue="billing_and_payments",
            ),
            ResolvedCaseRecord(
                case_id="PG-CASE-2",
                client_id="acme_support",
                subject="Corporate VPN authentication failing",
                body="MacBook users cannot authenticate to office VPN after cert update.",
                resolution="Pushed renewed VPN profile via MDM.",
                queue="it_support",
            ),
        ]
    )
    assert pg.count("acme_support") >= 2
    hits = pg.retrieve(
        "Duplicate invoice charge",
        "Charged twice on my September billing invoice.",
        client_id="acme_support",
        top_k=2,
    )
    assert len(hits) >= 1
    assert hits[0].case_id == "PG-CASE-1"
