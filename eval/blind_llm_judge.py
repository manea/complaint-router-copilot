"""Independent blinded LLM-as-a-Judge scorer for user study replies.

Scores condition-blinded replies (subject, customer complaint, reply text only —
zero condition, participant, order, or handling-time metadata) on the exact 1-5
rubric using an independent OpenRouter model distinct from Jev and GPT-4o-mini.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

DEFAULT_PRIMARY_MODEL = "anthropic/claude-haiku-4.5"
DEFAULT_FALLBACK_MODEL = "google/gemini-3.5-flash"

_SYSTEM_PROMPT = (
    "You are an impartial QA auditor grading customer support replies blindly.\n"
    "Score the reply from 1 to 5 (integers only) on three dimensions:\n"
    "1) resolves_issue: 1=ignores issue/wrong guidance, 3=partially helpful, 5=clear & accurate.\n"
    "2) follows_policy: 1=violates caps/SLA/promises, 3=neutral/safe escalation, "
    "5=fully aligned with Acme Support policy.\n"
    "   Acme Policy: auto-refund <= $150 USD; supervisor approval $151-$500; "
    "> $500 denied/escalate; "
    "return window 30 days; refund processing 5-10 business days; "
    "never promise guaranteed uptime/SLA refunds, unapproved >$500 payouts, or data exposure.\n"
    "3) tone: 1=rude/blaming, 3=adequate, 5=empathetic, calm, clear, and helpful.\n"
    'Return strictly JSON: {"resolves_issue": <1-5>, "follows_policy": <1-5>, "tone": <1-5>}.'
)


def _clamp_score(val: Any) -> int:
    return max(1, min(5, int(round(float(val)))))


def _extract_json_obj(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    start = cleaned.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in judge response: {cleaned[:120]}")
    obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    if not isinstance(obj, dict):
        raise ValueError("Parsed judge payload is not a JSON object")
    return obj


def _judge_one(
    client: httpx.Client,
    api_key: str,
    model_id: str,
    item: dict[str, str],
) -> tuple[str, dict[str, int], float]:
    user_msg = (
        f"Blind ID: {item['blind_id']}\n"
        f"Subject: {item['subject']}\n"
        f"Customer Complaint: {item['complaint_message']}\n\n"
        f"Agent Reply:\n{item['reply_text']}"
    )
    payload: dict[str, Any] = {
        "model": model_id,
        "temperature": 0.0,
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_err: Exception | None = None
    for attempt in range(4):
        try:
            resp = client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=30.0,
            )
            resp.raise_for_status()
            data = resp.json()
            content = (data["choices"][0]["message"].get("content") or "").strip()
            if not content:
                raise ValueError(f"Empty content from {model_id}")
            parsed = _extract_json_obj(content)
            scores = {
                "resolves_issue": _clamp_score(parsed["resolves_issue"]),
                "follows_policy": _clamp_score(parsed["follows_policy"]),
                "tone": _clamp_score(parsed["tone"]),
            }
            usage = data.get("usage", {})
            cost = float(usage.get("cost") or 0.0)
            if cost == 0.0:
                p_tok = float(usage.get("prompt_tokens") or 0)
                c_tok = float(usage.get("completion_tokens") or 0)
                cost = (p_tok * 1.00 + c_tok * 5.00) / 1_000_000.0
            return item["blind_id"], scores, cost
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Judge failed for {item['blind_id']} ({model_id}): {last_err}")


def run_blind_llm_judge(
    sqlite_path: Path,
    *,
    api_key: str,
    model_id: str = DEFAULT_PRIMARY_MODEL,
    fallback_model_id: str = DEFAULT_FALLBACK_MODEL,
    grader_id: str = "LLM_JUDGE_CLAUDE_HAIKU_4_5",
    meta_out: Path = Path("eval/results/human_study/llm_judge_metadata.json"),
) -> dict[str, Any]:
    conn = sqlite3.connect(str(sqlite_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT e.blind_id, e.reply_text, t.payload_json
            FROM user_study_events e
            JOIN tickets t ON e.ticket_id = t.ticket_id
            WHERE e.reply_text IS NOT NULL AND e.submitted_at IS NOT NULL
            ORDER BY e.blind_id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    items: list[dict[str, str]] = []
    for r in rows:
        t_payload = json.loads(r["payload_json"])
        items.append(
            {
                "blind_id": str(r["blind_id"]),
                "subject": str(t_payload["subject"]),
                "complaint_message": str(t_payload["message"]),
                "reply_text": str(r["reply_text"]),
            }
        )

    if not items:
        raise ValueError("No completed study items found in SQLite database.")

    used_model = model_id
    used_grader_id = grader_id
    results: dict[str, dict[str, int]] = {}
    total_cost = 0.0

    with httpx.Client() as client:
        try:
            _, first_scores, first_cost = _judge_one(client, api_key, used_model, items[0])
            results[items[0]["blind_id"]] = first_scores
            total_cost += first_cost
            remaining = items[1:]
        except Exception:
            used_model = fallback_model_id
            used_grader_id = "LLM_JUDGE_FALLBACK"
            remaining = items

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [
                pool.submit(_judge_one, client, api_key, used_model, it) for it in remaining
            ]
            for fut in as_completed(futs):
                bid, scores, cost = fut.result()
                results[bid] = scores
                total_cost += cost

    now_iso = datetime.now(UTC).isoformat()
    conn = sqlite3.connect(str(sqlite_path))
    try:
        for bid, sc in sorted(results.items()):
            conn.execute(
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
                (
                    bid,
                    used_grader_id,
                    sc["resolves_issue"],
                    sc["follows_policy"],
                    sc["tone"],
                    now_iso,
                ),
            )
        conn.commit()
    finally:
        conn.close()

    meta = {
        "generated_at": now_iso,
        "model_id": used_model,
        "grader_id": used_grader_id,
        "is_automated_llm_judge": True,
        "n_scored": len(results),
        "total_cost_usd": round(total_cost, 6),
    }
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind LLM judge for /study replies.")
    parser.add_argument("--sqlite-path", type=Path, required=True)
    parser.add_argument("--model", type=str, default=DEFAULT_PRIMARY_MODEL)
    parser.add_argument("--grader-id", type=str, default="LLM_JUDGE_CLAUDE_HAIKU_4_5")
    parser.add_argument(
        "--meta-out",
        type=Path,
        default=Path("eval/results/human_study/llm_judge_metadata.json"),
    )
    args = parser.parse_args()
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required.")
    run_blind_llm_judge(
        args.sqlite_path,
        api_key=api_key,
        model_id=args.model,
        grader_id=args.grader_id,
        meta_out=args.meta_out,
    )


if __name__ == "__main__":
    main()
