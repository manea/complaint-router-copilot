"""Export live SQLite/PostgreSQL user-study & blind-grading records and compute stats.

Exports CSVs compatible with eval/score_user_study.py, computes within-participant
timing reduction + Wilcoxon signed-rank p-value, two-grader blind rubric quadratic
kappa, and Twitter-50 second-annotator nominal Cohen's kappa against author labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sklearn.metrics import cohen_kappa_score

from eval.score_user_study import score_blinded_rubric, score_timing_rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _sanitize_slug(raw: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in raw.strip())
    return safe or "unknown"


def _fetch_sqlite_rows(
    sqlite_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    conn = sqlite3.connect(str(sqlite_path))
    conn.row_factory = sqlite3.Row
    try:
        events = [
            dict(r)
            for r in conn.execute(
                "SELECT session_id, participant_id, client_id, session_order, item_index, "
                "ticket_id, condition, blind_id, reply_text, handling_time_ms, submitted_at, "
                "created_at FROM user_study_events ORDER BY created_at ASC, item_index ASC"
            ).fetchall()
        ]
        grades = [
            dict(r)
            for r in conn.execute(
                "SELECT blind_id, grader_id, resolves_issue, follows_policy, tone, graded_at "
                "FROM study_rubric_grades ORDER BY blind_id ASC, grader_id ASC"
            ).fetchall()
        ]
        tweets = [
            dict(r)
            for r in conn.execute(
                "SELECT tweet_id, annotator_id, assigned_queue, annotated_at "
                "FROM twitter_annotations ORDER BY tweet_id ASC, annotator_id ASC"
            ).fetchall()
        ]
        return events, grades, tweets
    finally:
        conn.close()


def _fetch_postgres_rows(
    postgres_url: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    import psycopg

    with psycopg.connect(postgres_url) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT session_id, participant_id, client_id, session_order, item_index, "
            "ticket_id, condition, blind_id, reply_text, handling_time_ms, submitted_at, "
            "created_at FROM user_study_events ORDER BY created_at ASC, item_index ASC"
        )
        e_cols = [d.name for d in cur.description or ()]
        events = [dict(zip(e_cols, r, strict=True)) for r in cur.fetchall()]

        cur.execute(
            "SELECT blind_id, grader_id, resolves_issue, follows_policy, tone, graded_at "
            "FROM study_rubric_grades ORDER BY blind_id ASC, grader_id ASC"
        )
        g_cols = [d.name for d in cur.description or ()]
        grades = [dict(zip(g_cols, r, strict=True)) for r in cur.fetchall()]

        cur.execute(
            "SELECT tweet_id, annotator_id, assigned_queue, annotated_at "
            "FROM twitter_annotations ORDER BY tweet_id ASC, annotator_id ASC"
        )
        t_cols = [d.name for d in cur.description or ()]
        tweets = [dict(zip(t_cols, r, strict=True)) for r in cur.fetchall()]
    return events, grades, tweets


def _load_gold_twitter(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    mapping: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        mapping[str(row["tweet_id"])] = str(row["expected_queue"])
    return mapping


def _score_twitter_annotations(
    annotations: list[dict[str, Any]],
    gold_map: dict[str, str],
) -> dict[str, Any]:
    if not annotations or not gold_map:
        return {"status": "waiting_for_annotations", "annotators": {}}

    by_ann: dict[str, dict[str, str]] = defaultdict(dict)
    for row in annotations:
        tid = str(row["tweet_id"])
        aid = str(row["annotator_id"])
        q = str(row["assigned_queue"])
        if tid in gold_map:
            by_ann[aid][tid] = q

    per_annotator: dict[str, Any] = {}
    for aid in sorted(by_ann):
        preds = by_ann[aid]
        shared_ids = sorted(preds)
        y_true = [gold_map[tid] for tid in shared_ids]
        y_pred = [preds[tid] for tid in shared_ids]
        exact = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == b)
        raw_agreement = exact / len(shared_ids) if shared_ids else 0.0
        if len(set(y_true) | set(y_pred)) <= 1:
            kappa = 1.0 if y_true == y_pred else 0.0
        else:
            kappa = float(cohen_kappa_score(y_true, y_pred))
        confusions = Counter(
            f"{gold} -> {pred}"
            for gold, pred in zip(y_true, y_pred, strict=True)
            if gold != pred
        )
        per_annotator[aid] = {
            "n_annotated": len(shared_ids),
            "n_gold_total": len(gold_map),
            "exact_matches": exact,
            "raw_agreement": round(raw_agreement, 4),
            "cohen_kappa": round(kappa, 4),
            "top_confusions": [
                {"pair": pair, "count": cnt} for pair, cnt in confusions.most_common(8)
            ],
        }

    pairwise_kappa: dict[str, Any] = {}
    annotator_ids = sorted(by_ann)
    if len(annotator_ids) >= 2:
        a1, a2 = annotator_ids[0], annotator_ids[1]
        overlap = sorted(set(by_ann[a1]) & set(by_ann[a2]))
        if overlap:
            y1 = [by_ann[a1][tid] for tid in overlap]
            y2 = [by_ann[a2][tid] for tid in overlap]
            k_pair = (
                1.0
                if (len(set(y1) | set(y2)) <= 1 and y1 == y2)
                else float(cohen_kappa_score(y1, y2))
            )
            pairwise_kappa = {
                "annotator_1": a1,
                "annotator_2": a2,
                "n_shared": len(overlap),
                "raw_agreement": round(
                    sum(1 for a, b in zip(y1, y2, strict=True) if a == b) / len(overlap), 4
                ),
                "cohen_kappa": round(k_pair, 4),
            }

    return {
        "n_gold_tweets": len(gold_map),
        "annotators": per_annotator,
        "pairwise": pairwise_kappa,
    }


def score_and_export_human_data(
    events: list[dict[str, Any]],
    grades: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    *,
    twitter_gold_path: Path,
    out_dir: Path,
    seed: int = 42,
    grader1: str | None = None,
    grader2: str | None = None,
) -> dict[str, Any]:
    """Write CSV exports and compute human timing, blind quality, and kappa JSON summary."""
    completed_events = [
        e
        for e in events
        if e.get("reply_text") is not None and e.get("handling_time_ms") is not None
    ]

    timing_rows = [
        {
            "participant_id": str(e["participant_id"]),
            "session_id": str(e["session_id"]),
            "order": str(e["session_order"]),
            "item_index": int(e["item_index"]),
            "ticket_id": str(e["ticket_id"]),
            "condition": str(e["condition"]),
            "handling_time_ms": int(e["handling_time_ms"]),
        }
        for e in completed_events
    ]
    key_rows = [
        {
            "blind_id": str(e["blind_id"]),
            "session_id": str(e["session_id"]),
            "participant_id": str(e["participant_id"]),
            "condition": str(e["condition"]),
        }
        for e in sorted(completed_events, key=lambda r: str(r["blind_id"]))
    ]
    blinded_reply_rows = [
        {
            "blind_id": str(e["blind_id"]),
            "ticket_id": str(e["ticket_id"]),
            "reply_text": str(e["reply_text"]),
        }
        for e in sorted(completed_events, key=lambda r: str(r["blind_id"]))
    ]

    _write_csv(
        out_dir / "timing.csv",
        [
            "participant_id",
            "session_id",
            "order",
            "item_index",
            "ticket_id",
            "condition",
            "handling_time_ms",
        ],
        timing_rows,
    )
    _write_csv(
        out_dir / "unblinding_key.csv",
        ["blind_id", "session_id", "participant_id", "condition"],
        key_rows,
    )
    _write_csv(
        out_dir / "blinded_replies.csv",
        ["blind_id", "ticket_id", "reply_text"],
        blinded_reply_rows,
    )

    by_grader: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in grades:
        gid = str(row["grader_id"])
        by_grader[gid].append(
            {
                "blind_id": str(row["blind_id"]),
                "rubric_resolves_issue": int(row["resolves_issue"]),
                "rubric_follows_policy": int(row["follows_policy"]),
                "rubric_tone": int(row["tone"]),
                "graded_at": str(row.get("graded_at") or ""),
            }
        )
    for gid, g_rows in by_grader.items():
        _write_csv(
            out_dir / f"grader_{_sanitize_slug(gid)}.csv",
            [
                "blind_id",
                "rubric_resolves_issue",
                "rubric_follows_policy",
                "rubric_tone",
                "graded_at",
            ],
            g_rows,
        )

    twitter_rows = [
        {
            "tweet_id": str(r["tweet_id"]),
            "annotator_id": str(r["annotator_id"]),
            "assigned_queue": str(r["assigned_queue"]),
            "annotated_at": str(r.get("annotated_at") or ""),
        }
        for r in annotations
    ]
    _write_csv(
        out_dir / "twitter_annotations.csv",
        ["tweet_id", "annotator_id", "assigned_queue", "annotated_at"],
        twitter_rows,
    )

    timing_summary: dict[str, Any]
    try:
        timing_summary = score_timing_rows(timing_rows, seed=seed)
    except ValueError as exc:
        timing_summary = {
            "status": "insufficient_paired_timing",
            "reason": str(exc),
            "n_completed_items": len(timing_rows),
        }

    key_map = {r["blind_id"]: r["condition"].lower() for r in key_rows}
    grader_ids = sorted(by_grader)
    g1_id = grader1 or (grader_ids[0] if len(grader_ids) >= 1 else None)
    g2_id = grader2 or (grader_ids[1] if len(grader_ids) >= 2 else None)

    quality_summary: dict[str, Any]
    if g1_id and g2_id and g1_id in by_grader and g2_id in by_grader:
        try:
            quality_summary = score_blinded_rubric(
                by_grader[g1_id],
                by_grader[g2_id],
                key_map,
                seed=seed,
            )
            quality_summary["grader_1"] = g1_id
            quality_summary["grader_2"] = g2_id
        except ValueError as exc:
            quality_summary = {
                "status": "waiting_for_overlapping_grades",
                "reason": str(exc),
                "graders_found": grader_ids,
            }
    else:
        quality_summary = {
            "status": "waiting_for_two_graders",
            "graders_found": grader_ids,
        }

    gold_map = _load_gold_twitter(twitter_gold_path)
    twitter_summary = _score_twitter_annotations(twitter_rows, gold_map)

    summary = {
        "total_study_rows": len(events),
        "completed_study_rows": len(completed_events),
        "timing": timing_summary,
        "quality": quality_summary,
        "twitter_inter_annotator": twitter_summary,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "human_study_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export and score SQLite/PostgreSQL human study & blind grading data."
    )
    parser.add_argument("--sqlite-path", type=Path, default=Path("data/study_live.sqlite3"))
    parser.add_argument("--postgres-url", type=str, default=None)
    parser.add_argument(
        "--twitter-gold", type=Path, default=Path("data/twitter_50_labelled.jsonl")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("eval/results/human_study"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grader1", type=str, default=None)
    parser.add_argument("--grader2", type=str, default=None)
    args = parser.parse_args()

    if args.postgres_url:
        events, grades, annotations = _fetch_postgres_rows(args.postgres_url)
    else:
        if not args.sqlite_path.exists():
            raise FileNotFoundError(f"SQLite study database not found: {args.sqlite_path}")
        events, grades, annotations = _fetch_sqlite_rows(args.sqlite_path)

    summary = score_and_export_human_data(
        events,
        grades,
        annotations,
        twitter_gold_path=args.twitter_gold,
        out_dir=args.out_dir,
        seed=args.seed,
        grader1=args.grader1,
        grader2=args.grader2,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
