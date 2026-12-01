"""Hybrid dense + lexical BM25 case retrieval and persistence stores.

Provides three interchangeable backends with identical hybrid scoring semantics:
  1. `PostgresHybridStore`: PostgreSQL + pgvector (`vector(384)` HNSW cosine
     distance `<=>`) blended with BM25/ts_rank via tunable `hybrid_alpha`.
  2. `SQLiteHybridStore`: File-backed SQLite fallback for single-node local runs
     and persistence tests without requiring a running Postgres server.
  3. `HybridCaseStore`: Fast in-memory hybrid store for $0 offline pytest & HPO.

Hybrid score for each candidate case:
    score = alpha * cosine_similarity(q_vec, d_vec) + (1 - alpha) * bm25_norm
where `alpha in [0.0, 1.0]` is tuned strictly on the validation split.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from pathlib import Path
from typing import Any

import psycopg
from rank_bm25 import BM25Okapi

from complaint_router.providers.base import EmbeddingModel, ResolvedCaseRecord
from complaint_router.providers.embeddings import HashEmbeddingModel, tokenize_for_retrieval
from complaint_router.schemas import AuditRecord, DraftCheckResponse, SimilarCase, TicketDetail


def format_pgvector_literal(vec: list[float]) -> str:
    """Serialize a float vector into pgvector text literal '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    # Clamp [-1, 1] -> [0, 1] similarity range
    return max(0.0, min(1.0, (dot / (na * nb) + 1.0) / 2.0))


def _load_records_from_jsonl(
    path: Path, default_client_id: str = "acme_support"
) -> list[ResolvedCaseRecord]:
    records: list[ResolvedCaseRecord] = []
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        records.append(
            ResolvedCaseRecord(
                case_id=str(row["case_id"]),
                client_id=str(row.get("client_id", default_client_id)),
                subject=str(row["subject"]),
                body=str(row["body"]),
                resolution=str(row["resolution"]),
                queue=str(row["queue"]),
                priority=str(row.get("priority", "medium")),
                tags=list(row.get("tags", [])),
            )
        )
    return records


def _to_similar_case(rec: ResolvedCaseRecord, score: float) -> SimilarCase:
    clamped = round(min(0.99, max(0.01, float(score))), 4)
    excerpt = rec.body[:220] + ("..." if len(rec.body) > 220 else "")
    return SimilarCase(
        case_id=rec.case_id,
        subject=rec.subject,
        body_excerpt=excerpt,
        resolution=rec.resolution,
        queue=rec.queue,
        priority=rec.priority,
        similarity=clamped,
    )


class HybridCaseStore:
    """In-memory hybrid dense + BM25 case store implementing CaseRetriever."""

    def __init__(
        self,
        embedder: EmbeddingModel | None = None,
        hybrid_alpha: float = 0.65,
        cases: list[ResolvedCaseRecord] | None = None,
    ) -> None:
        if not 0.0 <= hybrid_alpha <= 1.0:
            raise ValueError(f"hybrid_alpha must be in [0, 1], got {hybrid_alpha}")
        self.embedder: EmbeddingModel = embedder or HashEmbeddingModel()
        self.hybrid_alpha = hybrid_alpha
        self._cases: list[ResolvedCaseRecord] = []
        self._by_client: dict[str, list[ResolvedCaseRecord]] = {}
        self._vecs_by_client: dict[str, list[list[float]]] = {}
        self._bm25_by_client: dict[str, BM25Okapi] = {}
        if cases:
            self.add_cases(cases)

    @classmethod
    def from_jsonl(
        cls,
        path: Path,
        *,
        default_client_id: str = "acme_support",
        embedder: EmbeddingModel | None = None,
        hybrid_alpha: float = 0.65,
    ) -> HybridCaseStore:
        records = _load_records_from_jsonl(path, default_client_id=default_client_id)
        return cls(embedder=embedder, hybrid_alpha=hybrid_alpha, cases=records)

    def count(self, client_id: str | None = None) -> int:
        if client_id is None:
            return len(self._cases)
        return len(self._by_client.get(client_id, []))

    def add_cases(self, cases: list[ResolvedCaseRecord]) -> None:
        if not cases:
            return
        texts = [f"{c.subject}\n{c.body}" for c in cases]
        vectors = self.embedder.embed(texts)
        touched: set[str] = set()
        for case, vec in zip(cases, vectors, strict=True):
            self._cases.append(case)
            self._by_client.setdefault(case.client_id, []).append(case)
            self._vecs_by_client.setdefault(case.client_id, []).append(vec)
            touched.add(case.client_id)
        for cid in touched:
            corpus = [
                tokenize_for_retrieval(f"{c.subject} {c.body} {c.queue}")
                for c in self._by_client[cid]
            ]
            self._bm25_by_client[cid] = BM25Okapi(corpus)

    def retrieve(
        self,
        subject: str,
        message: str,
        client_id: str,
        top_k: int = 3,
        alpha: float | None = None,
    ) -> list[SimilarCase]:
        pool = self._by_client.get(client_id, [])
        if not pool:
            return []
        weight = self.hybrid_alpha if alpha is None else alpha
        q_vec = self.embedder.embed([f"{subject}\n{message}"])[0]
        q_tokens = tokenize_for_retrieval(f"{subject} {message}")

        bm25_scores = list(self._bm25_by_client[client_id].get_scores(q_tokens))
        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        vecs = self._vecs_by_client[client_id]

        scored: list[tuple[ResolvedCaseRecord, float]] = []
        for rec, d_vec, lex_raw in zip(pool, vecs, bm25_scores, strict=True):
            dense = _cosine_sim(q_vec, d_vec)
            lex = (lex_raw / max_bm25) if max_bm25 > 0 else 0.0
            blended = weight * dense + (1.0 - weight) * lex
            scored.append((rec, blended))

        scored.sort(key=lambda pair: (-pair[1], pair[0].case_id))
        return [_to_similar_case(rec, score) for rec, score in scored[:top_k]]


class SQLiteHybridStore:
    """SQLite-persisted hybrid case, ticket, and PII-free audit store for offline durability."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        embedder: EmbeddingModel | None = None,
        hybrid_alpha: float = 0.65,
    ) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.embedder: EmbeddingModel = embedder or HashEmbeddingModel()
        self.hybrid_alpha = hybrid_alpha
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS resolved_cases (
                    case_id TEXT PRIMARY KEY,
                    client_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    body TEXT NOT NULL,
                    resolution TEXT NOT NULL,
                    queue TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    client_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_logs (
                    event_id TEXT PRIMARY KEY,
                    ticket_id TEXT NOT NULL,
                    client_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS user_study_events (
                    session_id TEXT NOT NULL,
                    participant_id TEXT NOT NULL,
                    client_id TEXT NOT NULL,
                    session_order TEXT NOT NULL,
                    item_index INTEGER NOT NULL,
                    ticket_id TEXT NOT NULL,
                    condition TEXT NOT NULL,
                    blind_id TEXT PRIMARY KEY,
                    reply_text TEXT,
                    handling_time_ms INTEGER,
                    submitted_at TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS study_rubric_grades (
                    blind_id TEXT NOT NULL,
                    grader_id TEXT NOT NULL,
                    resolves_issue INTEGER NOT NULL,
                    follows_policy INTEGER NOT NULL,
                    tone INTEGER NOT NULL,
                    graded_at TEXT NOT NULL,
                    PRIMARY KEY (blind_id, grader_id)
                );
                CREATE TABLE IF NOT EXISTS twitter_annotations (
                    tweet_id TEXT NOT NULL,
                    annotator_id TEXT NOT NULL,
                    assigned_queue TEXT NOT NULL,
                    annotated_at TEXT NOT NULL,
                    PRIMARY KEY (tweet_id, annotator_id)
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def count(self, client_id: str | None = None) -> int:
        with self._lock:
            if client_id is None:
                row = self._conn.execute("SELECT COUNT(*) FROM resolved_cases").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM resolved_cases WHERE client_id = ?", (client_id,)
                ).fetchone()
        return int(row[0]) if row else 0

    def add_cases(self, cases: list[ResolvedCaseRecord]) -> None:
        if not cases:
            return
        vectors = self.embedder.embed([f"{c.subject}\n{c.body}" for c in cases])
        rows = [
            (
                c.case_id,
                c.client_id,
                c.subject,
                c.body,
                c.resolution,
                c.queue,
                c.priority,
                json.dumps(c.tags),
                json.dumps(vec),
            )
            for c, vec in zip(cases, vectors, strict=True)
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO resolved_cases
                (case_id, client_id, subject, body, resolution, queue, priority,
                 tags_json, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def retrieve(
        self,
        subject: str,
        message: str,
        client_id: str,
        top_k: int = 3,
        alpha: float | None = None,
    ) -> list[SimilarCase]:
        with self._lock:
            db_rows = self._conn.execute(
                "SELECT * FROM resolved_cases WHERE client_id = ?", (client_id,)
            ).fetchall()
        if not db_rows:
            return []

        records: list[ResolvedCaseRecord] = []
        vecs: list[list[float]] = []
        corpus: list[list[str]] = []
        for r in db_rows:
            rec = ResolvedCaseRecord(
                case_id=r["case_id"],
                client_id=r["client_id"],
                subject=r["subject"],
                body=r["body"],
                resolution=r["resolution"],
                queue=r["queue"],
                priority=r["priority"],
                tags=json.loads(r["tags_json"]),
            )
            records.append(rec)
            vecs.append(json.loads(r["embedding_json"]))
            corpus.append(tokenize_for_retrieval(f"{rec.subject} {rec.body} {rec.queue}"))

        weight = self.hybrid_alpha if alpha is None else alpha
        q_vec = self.embedder.embed([f"{subject}\n{message}"])[0]
        q_tokens = tokenize_for_retrieval(f"{subject} {message}")
        bm25_scores = list(BM25Okapi(corpus).get_scores(q_tokens))
        max_bm25 = max(bm25_scores) if bm25_scores else 0.0

        scored = []
        for rec, d_vec, lex_raw in zip(records, vecs, bm25_scores, strict=True):
            dense = _cosine_sim(q_vec, d_vec)
            lex = (lex_raw / max_bm25) if max_bm25 > 0 else 0.0
            scored.append((rec, weight * dense + (1.0 - weight) * lex))
        scored.sort(key=lambda pair: (-pair[1], pair[0].case_id))
        return [_to_similar_case(rec, score) for rec, score in scored[:top_k]]

    def save_ticket(self, ticket: TicketDetail) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO tickets (ticket_id, client_id, payload_json) "
                "VALUES (?, ?, ?)",
                (ticket.ticket_id, ticket.client_id, ticket.model_dump_json()),
            )
            self._conn.commit()

    def load_tickets(self) -> dict[str, TicketDetail]:
        with self._lock:
            rows = self._conn.execute("SELECT payload_json FROM tickets").fetchall()
        out: dict[str, TicketDetail] = {}
        for r in rows:
            t = TicketDetail.model_validate_json(r["payload_json"])
            out[t.ticket_id] = t
        return out

    def append_audit(self, record: AuditRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO audit_logs (event_id, ticket_id, client_id, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (record.event_id, record.ticket_id, record.client_id, record.model_dump_json()),
            )
            self._conn.commit()

    def load_audit_records(self) -> list[AuditRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT payload_json FROM audit_logs").fetchall()
        return [AuditRecord.model_validate_json(r["payload_json"]) for r in rows]

    def save_study_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO user_study_events (
                    session_id, participant_id, client_id, session_order, item_index,
                    ticket_id, condition, blind_id, reply_text, handling_time_ms,
                    submitted_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(blind_id) DO UPDATE SET
                    reply_text = excluded.reply_text,
                    handling_time_ms = excluded.handling_time_ms,
                    submitted_at = excluded.submitted_at
                """,
                (
                    event["session_id"],
                    event["participant_id"],
                    event["client_id"],
                    event["session_order"],
                    int(event["item_index"]),
                    event["ticket_id"],
                    event["condition"],
                    event["blind_id"],
                    event.get("reply_text"),
                    event.get("handling_time_ms"),
                    event.get("submitted_at"),
                    event["created_at"],
                ),
            )
            self._conn.commit()

    def load_study_events(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM user_study_events ORDER BY created_at ASC, item_index ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def save_study_grade(
        self,
        *,
        blind_id: str,
        grader_id: str,
        resolves_issue: int,
        follows_policy: int,
        tone: int,
        graded_at: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO study_rubric_grades (
                    blind_id, grader_id, resolves_issue, follows_policy, tone, graded_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(blind_id, grader_id) DO UPDATE SET
                    resolves_issue = excluded.resolves_issue,
                    follows_policy = excluded.follows_policy,
                    tone = excluded.tone,
                    graded_at = excluded.graded_at
                """,
                (blind_id, grader_id, resolves_issue, follows_policy, tone, graded_at),
            )
            self._conn.commit()

    def load_study_grades(self, grader_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if grader_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM study_rubric_grades ORDER BY blind_id, grader_id"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM study_rubric_grades WHERE grader_id = ? ORDER BY blind_id",
                    (grader_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    def save_twitter_annotation(
        self,
        *,
        tweet_id: str,
        annotator_id: str,
        assigned_queue: str,
        annotated_at: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO twitter_annotations (
                    tweet_id, annotator_id, assigned_queue, annotated_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(tweet_id, annotator_id) DO UPDATE SET
                    assigned_queue = excluded.assigned_queue,
                    annotated_at = excluded.annotated_at
                """,
                (tweet_id, annotator_id, assigned_queue, annotated_at),
            )
            self._conn.commit()

    def load_twitter_annotations(self, annotator_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if annotator_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM twitter_annotations ORDER BY tweet_id, annotator_id"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM twitter_annotations WHERE annotator_id = ? ORDER BY tweet_id",
                    (annotator_id,),
                ).fetchall()
        return [dict(r) for r in rows]


class PostgresHybridStore:
    """PostgreSQL + pgvector hybrid dense (HNSW cosine) + lexical retrieval & persistence store."""

    def __init__(
        self,
        database_url: str,
        *,
        embedder: EmbeddingModel | None = None,
        hybrid_alpha: float = 0.65,
    ) -> None:
        if not 0.0 <= hybrid_alpha <= 1.0:
            raise ValueError(f"hybrid_alpha must be in [0, 1], got {hybrid_alpha}")
        self.database_url = database_url
        self.embedder: EmbeddingModel = embedder or HashEmbeddingModel()
        self.hybrid_alpha = hybrid_alpha

    def _connect(self) -> psycopg.Connection[Any]:
        return psycopg.connect(self.database_url)

    def ping(self) -> bool:
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() is not None
        except Exception:
            return False

    def count(self, client_id: str | None = None) -> int:
        with self._connect() as conn, conn.cursor() as cur:
            if client_id is None:
                cur.execute("SELECT COUNT(*) FROM resolved_cases")
            else:
                cur.execute(
                    "SELECT COUNT(*) FROM resolved_cases WHERE client_id = %s",
                    (client_id,),
                )
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def add_cases(self, cases: list[ResolvedCaseRecord]) -> None:
        if not cases:
            return
        vectors = self.embedder.embed([f"{c.subject}\n{c.body}" for c in cases])
        sql = """
            INSERT INTO resolved_cases
                (case_id, client_id, subject, body, resolution, queue, priority, tags, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)
            ON CONFLICT (case_id) DO UPDATE SET
                subject = EXCLUDED.subject,
                body = EXCLUDED.body,
                resolution = EXCLUDED.resolution,
                queue = EXCLUDED.queue,
                priority = EXCLUDED.priority,
                tags = EXCLUDED.tags,
                embedding = EXCLUDED.embedding
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                for c, vec in zip(cases, vectors, strict=True):
                    cur.execute(
                        sql,
                        (
                            c.case_id,
                            c.client_id,
                            c.subject,
                            c.body,
                            c.resolution,
                            c.queue,
                            c.priority,
                            json.dumps(c.tags),
                            format_pgvector_literal(vec),
                        ),
                    )
            conn.commit()

    def retrieve(
        self,
        subject: str,
        message: str,
        client_id: str,
        top_k: int = 3,
        alpha: float | None = None,
    ) -> list[SimilarCase]:
        """Retrieve top-k cases via pgvector HNSW candidate fetch + BM25 hybrid reranking."""
        weight = self.hybrid_alpha if alpha is None else alpha
        q_vec = self.embedder.embed([f"{subject}\n{message}"])[0]
        q_lit = format_pgvector_literal(q_vec)
        candidate_limit = max(top_k * 10, 30)

        sql = """
            SELECT
                case_id, client_id, subject, body, resolution, queue, priority,
                GREATEST(0.0, LEAST(1.0, 1.0 - (embedding <=> %s::vector))) AS dense_sim
            FROM resolved_cases
            WHERE client_id = %s
            ORDER BY embedding <=> %s::vector ASC
            LIMIT %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (q_lit, client_id, q_lit, candidate_limit))
            rows = cur.fetchall()

        if not rows:
            return []

        records = [
            ResolvedCaseRecord(
                case_id=r[0],
                client_id=r[1],
                subject=r[2],
                body=r[3],
                resolution=r[4],
                queue=r[5],
                priority=r[6],
            )
            for r in rows
        ]
        dense_sims = [float(r[7]) for r in rows]
        corpus = [
            tokenize_for_retrieval(f"{rec.subject} {rec.body} {rec.queue}") for rec in records
        ]
        q_tokens = tokenize_for_retrieval(f"{subject} {message}")
        bm25_scores = list(BM25Okapi(corpus).get_scores(q_tokens))
        max_bm25 = max(bm25_scores) if bm25_scores else 0.0

        scored = []
        for rec, d_sim, lex_raw in zip(records, dense_sims, bm25_scores, strict=True):
            lex = (lex_raw / max_bm25) if max_bm25 > 0 else 0.0
            scored.append((rec, weight * d_sim + (1.0 - weight) * lex))
        scored.sort(key=lambda pair: (-pair[1], pair[0].case_id))
        return [_to_similar_case(rec, score) for rec, score in scored[:top_k]]

    def save_ticket(self, ticket: TicketDetail) -> None:
        r = ticket.routing
        sql = """
            INSERT INTO tickets (
                ticket_id, client_id, subject, message, status,
                queue, queue_confidence, queue_probabilities,
                priority, priority_score, priority_confidence,
                escalate, escalate_probability, needs_review, threshold_used,
                model_id, prompt_version, latency_ms, estimated_cost_usd,
                cache_hit, fallback_used, similar_cases,
                initial_draft_text, latest_draft_text, last_checked_hash,
                last_check_result, outcome, created_at, updated_at
            ) VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s::jsonb,
                %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s::jsonb,
                %s, %s, %s,
                %s::jsonb, %s, %s, %s
            )
            ON CONFLICT (ticket_id) DO UPDATE SET
                status = EXCLUDED.status,
                queue = EXCLUDED.queue,
                needs_review = EXCLUDED.needs_review,
                initial_draft_text = EXCLUDED.initial_draft_text,
                latest_draft_text = EXCLUDED.latest_draft_text,
                last_checked_hash = EXCLUDED.last_checked_hash,
                last_check_result = EXCLUDED.last_check_result,
                outcome = EXCLUDED.outcome,
                updated_at = EXCLUDED.updated_at
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        ticket.ticket_id,
                        ticket.client_id,
                        ticket.subject,
                        ticket.message,
                        ticket.status,
                        r.queue,
                        r.queue_confidence,
                        json.dumps(r.queue_probabilities),
                        r.priority,
                        r.priority_score,
                        r.priority_confidence,
                        r.escalate,
                        r.escalate_probability,
                        r.needs_review,
                        r.threshold_used,
                        r.model_id,
                        r.prompt_version,
                        r.latency_ms,
                        r.estimated_cost_usd,
                        r.cache_hit,
                        r.fallback_used,
                        json.dumps([c.model_dump() for c in ticket.similar_cases]),
                        ticket.initial_draft_text,
                        ticket.latest_draft_text,
                        ticket.last_checked_hash,
                        ticket.last_check_result.model_dump_json()
                        if ticket.last_check_result
                        else None,
                        ticket.outcome,
                        ticket.created_at,
                        ticket.updated_at,
                    ),
                )
            conn.commit()

    def record_draft_version(
        self, ticket_id: str, draft_text: str, check: DraftCheckResponse
    ) -> None:
        sql = """
            INSERT INTO draft_versions
                (ticket_id, draft_text, draft_hash, all_passed, can_send,
                 check_payload, model_id, prompt_version)
            VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s)
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        ticket_id,
                        draft_text,
                        check.draft_hash,
                        check.all_passed,
                        check.can_send,
                        check.model_dump_json(),
                        check.model_id,
                        check.prompt_version,
                    ),
                )
            conn.commit()

    def append_audit(self, record: AuditRecord) -> None:
        sql = """
            INSERT INTO audit_logs
                (event_id, ticket_id, client_id, event_type, queue, priority,
                 needs_review, outcome, draft_hash, model_id, prompt_version, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (event_id) DO NOTHING
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        record.event_id,
                        record.ticket_id,
                        record.client_id,
                        record.event_type,
                        record.queue,
                        record.priority,
                        record.needs_review,
                        record.outcome,
                        record.draft_hash,
                        record.model_id,
                        record.prompt_version,
                        record.timestamp,
                    ),
                )
            conn.commit()

    def save_study_event(self, event: dict[str, Any]) -> None:
        sql = """
            INSERT INTO user_study_events (
                session_id, participant_id, client_id, session_order, item_index,
                ticket_id, condition, blind_id, reply_text, handling_time_ms, submitted_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (blind_id) DO UPDATE SET
                reply_text = EXCLUDED.reply_text,
                handling_time_ms = EXCLUDED.handling_time_ms,
                submitted_at = EXCLUDED.submitted_at
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        event["session_id"],
                        event["participant_id"],
                        event["client_id"],
                        event["session_order"],
                        int(event["item_index"]),
                        event["ticket_id"],
                        event["condition"],
                        event["blind_id"],
                        event.get("reply_text"),
                        event.get("handling_time_ms"),
                        event.get("submitted_at"),
                    ),
                )
            conn.commit()

    def load_study_events(self) -> list[dict[str, Any]]:
        sql = """
            SELECT session_id, participant_id, client_id, session_order, item_index,
                   ticket_id, condition, blind_id, reply_text, handling_time_ms,
                   submitted_at, created_at
            FROM user_study_events
            ORDER BY created_at ASC, item_index ASC
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql)
            cols = [d.name for d in cur.description or ()]
            out: list[dict[str, Any]] = []
            for row in cur.fetchall():
                rec = dict(zip(cols, row, strict=True))
                for k in ("submitted_at", "created_at"):
                    if rec[k] is not None and hasattr(rec[k], "isoformat"):
                        rec[k] = rec[k].isoformat()
                out.append(rec)
            return out

    def save_study_grade(
        self,
        *,
        blind_id: str,
        grader_id: str,
        resolves_issue: int,
        follows_policy: int,
        tone: int,
        graded_at: str,
    ) -> None:
        sql = """
            INSERT INTO study_rubric_grades (
                blind_id, grader_id, resolves_issue, follows_policy, tone, graded_at
            ) VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (blind_id, grader_id) DO UPDATE SET
                resolves_issue = EXCLUDED.resolves_issue,
                follows_policy = EXCLUDED.follows_policy,
                tone = EXCLUDED.tone,
                graded_at = EXCLUDED.graded_at
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql, (blind_id, grader_id, resolves_issue, follows_policy, tone, graded_at)
                )
            conn.commit()

    def load_study_grades(self, grader_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn, conn.cursor() as cur:
            if grader_id is None:
                cur.execute(
                    "SELECT blind_id, grader_id, resolves_issue, follows_policy, tone, graded_at "
                    "FROM study_rubric_grades ORDER BY blind_id, grader_id"
                )
            else:
                cur.execute(
                    "SELECT blind_id, grader_id, resolves_issue, follows_policy, tone, graded_at "
                    "FROM study_rubric_grades WHERE grader_id = %s ORDER BY blind_id",
                    (grader_id,),
                )
            cols = [d.name for d in cur.description or ()]
            out: list[dict[str, Any]] = []
            for row in cur.fetchall():
                rec = dict(zip(cols, row, strict=True))
                if rec["graded_at"] is not None and hasattr(rec["graded_at"], "isoformat"):
                    rec["graded_at"] = rec["graded_at"].isoformat()
                out.append(rec)
            return out

    def save_twitter_annotation(
        self,
        *,
        tweet_id: str,
        annotator_id: str,
        assigned_queue: str,
        annotated_at: str,
    ) -> None:
        sql = """
            INSERT INTO twitter_annotations (
                tweet_id, annotator_id, assigned_queue, annotated_at
            ) VALUES (%s, %s, %s, %s)
            ON CONFLICT (tweet_id, annotator_id) DO UPDATE SET
                assigned_queue = EXCLUDED.assigned_queue,
                annotated_at = EXCLUDED.annotated_at
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (tweet_id, annotator_id, assigned_queue, annotated_at))
            conn.commit()

    def load_twitter_annotations(self, annotator_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn, conn.cursor() as cur:
            if annotator_id is None:
                cur.execute(
                    "SELECT tweet_id, annotator_id, assigned_queue, annotated_at "
                    "FROM twitter_annotations ORDER BY tweet_id, annotator_id"
                )
            else:
                cur.execute(
                    "SELECT tweet_id, annotator_id, assigned_queue, annotated_at "
                    "FROM twitter_annotations WHERE annotator_id = %s ORDER BY tweet_id",
                    (annotator_id,),
                )
            cols = [d.name for d in cur.description or ()]
            out: list[dict[str, Any]] = []
            for row in cur.fetchall():
                rec = dict(zip(cols, row, strict=True))
                if rec["annotated_at"] is not None and hasattr(rec["annotated_at"], "isoformat"):
                    rec["annotated_at"] = rec["annotated_at"].isoformat()
                out.append(rec)
            return out
