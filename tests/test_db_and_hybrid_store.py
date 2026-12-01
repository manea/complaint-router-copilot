"""Tests for pgvector SQL migration, hybrid dense+BM25 retrieval, SQLite & Postgres stores."""

from __future__ import annotations

import builtins
import json
import logging
import math
import os
import re
from pathlib import Path

import pytest
from eval.export_and_score_human_data import (
    _fetch_sqlite_rows,
    score_and_export_human_data,
)

from complaint_router.config import Settings
from complaint_router.db.migrate import MIGRATIONS_DIR, apply_migrations, list_migration_files
from complaint_router.db.store import (
    HybridCaseStore,
    PostgresHybridStore,
    SQLiteHybridStore,
    _load_records_from_jsonl,
    format_pgvector_literal,
)
from complaint_router.providers.base import ResolvedCaseRecord
from complaint_router.providers.embeddings import HashEmbeddingModel, LocalBGEEmbeddingModel
from complaint_router.providers.stubs import StubDecisionModel, StubDraftLLM
from complaint_router.schemas import (
    BlindStudyGradeRequest,
    BlindTwitterAnnotateRequest,
    StudySessionCreate,
    StudySubmitRequest,
)
from complaint_router.service import RouterCopilotService
from complaint_router.taxonomy import TaxonomyRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_migration_001_init_sql_defines_pgvector_hnsw_and_pii_free_audit() -> None:
    files = list_migration_files(MIGRATIONS_DIR)
    assert [f.name for f in files] == ["001_init.sql", "002_grading_tables.sql"]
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


def test_sqlite_study_grading_and_exporter_roundtrip_across_restart(tmp_path: Path) -> None:
    """Synthetic study/grading DB round-trip: SQLite persistence across reload + exporter stats."""
    db_file = tmp_path / "study_roundtrip.sqlite3"
    cfg = Settings(
        provider_mode="stub",
        database_backend="sqlite",
        sqlite_path=db_file,
        configs_dir=REPO_ROOT / "configs" / "clients",
        samples_dir=REPO_ROOT / "data" / "samples",
    )
    registry = TaxonomyRegistry(cfg.configs_dir)
    cases = _load_records_from_jsonl(
        cfg.samples_dir / "resolved_cases.jsonl", default_client_id="acme_support"
    )

    store1 = SQLiteHybridStore(db_file, hybrid_alpha=1.0)
    store1.add_cases(cases)
    svc1 = RouterCopilotService(
        settings=cfg,
        registry=registry,
        decision_model=StubDecisionModel(),
        draft_llm=StubDraftLLM(),
        retriever=store1,
        persistence=store1,
    )
    blind_ids: list[str] = []
    for pid in ("SYNTH-P1", "SYNTH-P2"):
        st = svc1.start_study_session(
            StudySessionCreate(participant_id=pid, client_id="acme_support", num_tickets=2)
        )
        while True:
            item = svc1.get_next_study_item(st.session_id)
            if item is None:
                break
            ms = 22_000 if item.condition == "copilot" else 55_000
            svc1.submit_study_item(
                st.session_id,
                StudySubmitRequest(
                    item_index=item.item_index,
                    reply_text="Thank you for contacting support; we are reviewing your case now.",
                    handling_time_ms=ms,
                    draft_hash=item.draft_hash,
                ),
            )
        exported = svc1.export_blinded_study_rows(st.session_id)
        blind_ids.extend(row.blind_id for row in exported)

    for idx, bid in enumerate(blind_ids):
        svc1.save_blind_study_grade(
            BlindStudyGradeRequest(
                blind_id=bid,
                grader_id="G1",
                resolves_issue=4 if idx % 2 == 0 else 5,
                follows_policy=5,
                tone=4,
            )
        )
        svc1.save_blind_study_grade(
            BlindStudyGradeRequest(
                blind_id=bid,
                grader_id="G2",
                resolves_issue=4 if idx % 2 == 0 else 5,
                follows_policy=5,
                tone=5,
            )
        )

    twitter_rows = [
        json.loads(line)
        for line in (REPO_ROOT / "data" / "twitter_50_labelled.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ][:4]
    valid_queues = registry.get("acme_support").queue_ids
    for idx, trow in enumerate(twitter_rows):
        pred_q = str(trow["expected_queue"])
        if idx == 3:
            pred_q = next(q for q in valid_queues if q != pred_q)
        svc1.save_blind_twitter_annotation(
            BlindTwitterAnnotateRequest(
                tweet_id=str(trow["tweet_id"]),
                annotator_id="A2",
                assigned_queue=pred_q,
            )
        )
    store1.close()

    # Reopen from disk to prove restart durability and counterbalancing continuity
    store2 = SQLiteHybridStore(db_file, hybrid_alpha=1.0)
    try:
        svc2 = RouterCopilotService(
            settings=cfg,
            registry=registry,
            decision_model=StubDecisionModel(),
            draft_llm=StubDraftLLM(),
            retriever=store2,
            persistence=store2,
        )
        summary = svc2.get_study_admin_summary()
        assert summary.total_sessions == 2
        assert summary.completed_sessions == 2
        assert summary.completed_items == 4
        assert summary.total_items == 4
        assert summary.study_graders_count == 2
        assert summary.study_grades_submitted == 8
        assert summary.twitter_annotators_count == 1
        assert summary.twitter_annotations_submitted == 4

        st3 = svc2.start_study_session(
            StudySessionCreate(participant_id="SYNTH-P3", client_id="acme_support", num_tickets=2)
        )
        assert st3.order == "copilot_first"
    finally:
        store2.close()

    # Run exporter on the synthetic SQLite DB (excluding unsubmitted SYNTH-P3)
    events, grades, annotations = _fetch_sqlite_rows(db_file)
    out_dir = tmp_path / "human_out"
    result = score_and_export_human_data(
        events,
        grades,
        annotations,
        twitter_gold_path=REPO_ROOT / "data" / "twitter_50_labelled.jsonl",
        out_dir=out_dir,
        seed=42,
    )
    assert (out_dir / "timing.csv").exists()
    assert (out_dir / "unblinding_key.csv").exists()
    assert (out_dir / "blinded_replies.csv").exists()
    assert (out_dir / "grader_G1.csv").exists()
    assert (out_dir / "grader_G2.csv").exists()
    assert (out_dir / "twitter_annotations.csv").exists()
    assert (out_dir / "human_study_summary.json").exists()
    assert result["completed_study_rows"] == 4
    assert result["timing"]["n_participants"] == 2
    assert result["timing"]["mean_time_reduction_pct"] == 60.0
    assert result["quality"]["n_scored_replies"] == 4
    assert result["twitter_inter_annotator"]["annotators"]["A2"]["n_annotated"] == 4
    assert result["twitter_inter_annotator"]["annotators"]["A2"]["raw_agreement"] == 0.75
