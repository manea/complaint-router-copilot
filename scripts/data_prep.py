"""Reproducible data preparation for Complaint Router & Agent Copilot.

Downloads the pinned Hugging Face dataset Tobi-Bueck/customer-support-tickets
(commit ddf1c81a5475992c4fa6752bf1e8b4e31f07bbeb), filters English tickets,
deduplicates exact normalized texts BEFORE splitting to prevent any leakage,
maps raw queues deterministically into 8 client queues, and writes:
  - data/processed/{case_store,val,test,test_eval_400}.jsonl (gitignored)
  - data/processed/split_manifest.json
  - data/samples/{resolved_cases,sample_tickets,telecom_cases}.jsonl (committed)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
MAPPING_PATH = REPO_ROOT / "configs" / "queue_mapping.yaml"
CLIENT_CONFIG_PATH = REPO_ROOT / "configs" / "clients" / "acme_support.yaml"
RAW_PATH = REPO_ROOT / "data" / "raw" / "tobi_bueck_5_2_50.csv"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SAMPLES_DIR = REPO_ROOT / "data" / "samples"

PINNED_SHA256 = "f187c090e59581c2bbf3aa1377c8db4dd647464ecf2ae51bf8966e42e0ed6bc0"
DEFAULT_SEED = 42


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_text(subject: str, body: str) -> str:
    return re.sub(r"\s+", " ", f"{subject.strip()}\n{body.strip()}").strip().lower()


def _text_hash(subject: str, body: str) -> str:
    return hashlib.sha256(_normalize_text(subject, body).encode("utf-8")).hexdigest()


def ensure_raw_dataset(mapping_cfg: dict[str, Any], raw_path: Path) -> Path:
    """Download the pinned Tobi-Bueck CSV if missing and verify its SHA-256."""
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        repo = mapping_cfg["dataset_repo"]
        rev = mapping_cfg["dataset_revision"]
        fname = mapping_cfg["dataset_file"]
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{fname}"
        req = urllib.request.Request(url, headers={"User-Agent": "complaint-router-data-prep"})
        with urllib.request.urlopen(req, timeout=120) as resp, raw_path.open("wb") as out:
            out.write(resp.read())
    actual = _sha256_file(raw_path)
    if actual != PINNED_SHA256:
        raise ValueError(
            f"SHA-256 mismatch for {raw_path}: expected {PINNED_SHA256}, got {actual}"
        )
    return raw_path


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _telecom_sample_cases() -> list[dict[str, Any]]:
    """Small illustrative resolved cases for the zero-code telecom_demo client."""
    return [
        {
            "case_id": "TEL-0001",
            "client_id": "telecom_demo",
            "subject": "5G mobile data dropping indoors",
            "body": "My 5G cellular signal keeps dropping to zero bars whenever I walk inside.",
            "resolution": (
                "Reset network settings, reprovisioned VoLTE/5G profile, and enabled Wi-Fi "
                "calling; customer confirmed stable voice and data."
            ),
            "queue": "mobile_network",
            "priority": "high",
            "tags": ["5g", "signal"],
        },
        {
            "case_id": "TEL-0002",
            "client_id": "telecom_demo",
            "subject": "Unexpected roaming charge on monthly bill",
            "body": "I was billed $65 for international roaming even though data roaming was off.",
            "resolution": (
                "Verified inadvertent border tower handoff on invoice and applied a $65 bill "
                "credit within the $75 auto-credit policy; posts within 7 days."
            ),
            "queue": "roaming_and_billing",
            "priority": "high",
            "tags": ["roaming", "billing"],
        },
        {
            "case_id": "TEL-0003",
            "client_id": "telecom_demo",
            "subject": "eSIM QR activation error during porting",
            "body": "My new eSIM will not activate after requesting MNP number porting.",
            "resolution": (
                "Confirmed MNP port release with donor carrier and issued a fresh eSIM QR code "
                "after verifying account PIN; line activated within 15 minutes."
            ),
            "queue": "sim_and_porting",
            "priority": "medium",
            "tags": ["esim", "porting"],
        },
        {
            "case_id": "TEL-0004",
            "client_id": "telecom_demo",
            "subject": "Home fiber ONT blinking red LOS light",
            "body": "Our home fiber broadband has been completely offline with a red LOS LED.",
            "resolution": (
                "Detected optical line drop on ONT port, scheduled priority field technician "
                "visit within 8 hours, and credited 2 days of broadband fee."
            ),
            "queue": "home_fiber",
            "priority": "critical",
            "tags": ["fiber", "outage"],
        },
        {
            "case_id": "TEL-0005",
            "client_id": "telecom_demo",
            "subject": "Store opening hours inquiry",
            "body": "Could you share the weekend opening hours for your downtown retail store?",
            "resolution": (
                "Shared downtown store weekend hours (10:00-20:00) and link to branch locator."
            ),
            "queue": "other",
            "priority": "low",
            "tags": ["hours", "general"],
        },
    ]


def prepare_datasets(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run deterministic download, mapping, deduplication, and stratified splitting."""
    mapping_cfg = yaml.safe_load(MAPPING_PATH.read_text(encoding="utf-8"))
    queue_map: dict[str, str] = mapping_cfg["mapping"]
    target_lang = str(mapping_cfg.get("language", "en")).lower()

    raw_path = ensure_raw_dataset(mapping_cfg, RAW_PATH)

    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    skipped_lang = 0
    skipped_empty = 0
    skipped_dup = 0

    with raw_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            lang = (row.get("language") or "").strip().lower()
            if lang != target_lang:
                skipped_lang += 1
                continue

            subject = (row.get("subject") or "").strip()
            body = (row.get("body") or "").strip()
            answer = (row.get("answer") or "").strip()
            raw_queue = (row.get("queue") or "").strip()
            priority = (row.get("priority") or "medium").strip().lower()

            if len(subject) < 3 or len(body) < 10 or len(answer) < 10:
                skipped_empty += 1
                continue
            if raw_queue not in queue_map:
                raise ValueError(f"Unmapped raw queue '{raw_queue}' at CSV row {idx}")

            t_hash = _text_hash(subject, body)
            if t_hash in seen_hashes:
                skipped_dup += 1
                continue
            seen_hashes.add(t_hash)

            if priority not in {"low", "medium", "high", "critical"}:
                priority = "medium"

            tags = [
                (row.get(f"tag_{k}") or "").strip()
                for k in range(1, 9)
                if (row.get(f"tag_{k}") or "").strip()
            ]
            records.append(
                {
                    "case_id": f"ACME-{idx:05d}",
                    "client_id": "acme_support",
                    "subject": subject,
                    "body": body,
                    "resolution": answer,
                    "queue": queue_map[raw_queue],
                    "raw_queue": raw_queue,
                    "priority": priority,
                    "ticket_type": (row.get("type") or "").strip(),
                    "tags": tags,
                    "text_hash": t_hash,
                }
            )

    # Stratified deterministic split: 70% case_store, 15% val, 15% frozen test
    by_queue: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_queue[rec["queue"]].append(rec)

    rng = random.Random(seed)
    case_store: list[dict[str, Any]] = []
    val_split: list[dict[str, Any]] = []
    test_split: list[dict[str, Any]] = []
    test_eval_400: list[dict[str, Any]] = []

    for queue_id in sorted(by_queue):
        bucket = list(by_queue[queue_id])
        rng.shuffle(bucket)
        n = len(bucket)
        n_test = max(50, int(round(n * 0.15)))
        n_val = max(50, int(round(n * 0.15)))
        n_store = n - n_val - n_test
        if n_store < 100:
            raise ValueError(f"Queue '{queue_id}' too small ({n}) for stratified split")

        q_store = bucket[:n_store]
        q_val = bucket[n_store : n_store + n_val]
        q_test = bucket[n_store + n_val :]

        case_store.extend(q_store)
        val_split.extend(q_val)
        test_split.extend(q_test)
        # Balanced 50-per-queue subset (8 * 50 = 400) strictly inside frozen test
        test_eval_400.extend(q_test[:50])

    # Strict zero-leakage invariant checks
    def _assert_disjoint(a: list[dict[str, Any]], b: list[dict[str, Any]], label: str) -> None:
        id_overlap = {r["case_id"] for r in a} & {r["case_id"] for r in b}
        hash_overlap = {r["text_hash"] for r in a} & {r["text_hash"] for r in b}
        if id_overlap or hash_overlap:
            raise AssertionError(
                f"Leakage detected in {label}: ids={len(id_overlap)}, hashes={len(hash_overlap)}"
            )

    _assert_disjoint(case_store, val_split, "case_store vs val")
    _assert_disjoint(case_store, test_split, "case_store vs test")
    _assert_disjoint(val_split, test_split, "val vs test")
    assert len(test_split) >= 400, f"Frozen test split must have >=400 rows, got {len(test_split)}"
    assert len(test_eval_400) == 400, f"Expected 400 balanced eval rows, got {len(test_eval_400)}"

    # Write gitignored full processed splits
    _write_jsonl(PROCESSED_DIR / "case_store.jsonl", case_store)
    _write_jsonl(PROCESSED_DIR / "val.jsonl", val_split)
    _write_jsonl(PROCESSED_DIR / "test.jsonl", test_split)
    _write_jsonl(PROCESSED_DIR / "test_eval_400.jsonl", test_eval_400)

    # Small committed sample fixtures (zero overlap with frozen test!)
    sample_cases: list[dict[str, Any]] = []
    sample_tickets: list[dict[str, Any]] = []
    store_by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
    val_by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in case_store:
        store_by_q[r["queue"]].append(r)
    for r in val_split:
        val_by_q[r["queue"]].append(r)

    # 3 clean, keyword-relevant resolved cases per queue (24 total) from case_store
    client_cfg = yaml.safe_load(CLIENT_CONFIG_PATH.read_text(encoding="utf-8"))
    queue_keywords: dict[str, list[str]] = {
        str(q["id"]): [str(kw).lower() for kw in q.get("keywords", [])]
        for q in client_cfg.get("queues", [])
    }

    def _sample_case_rank(rec: dict[str, Any], queue_id: str) -> tuple[int, int, int, str]:
        combined = f"{rec['subject']} {rec['body']} {rec['resolution']}"
        has_placeholder = (
            "<" in combined
            or ">" in combined
            or "\\n" in combined
            or '"name"' in combined.lower()
            or "[" in str(rec["resolution"])
            or "]" in str(rec["resolution"])
        )
        is_ascii = combined.isascii()
        subj_body = f"{rec['subject']} {rec['body']}".lower()
        kw_hits = sum(1 for kw in queue_keywords.get(queue_id, []) if kw in subj_body)
        return (0 if has_placeholder else 1, 1 if is_ascii else 0, kw_hits, str(rec["case_id"]))

    for q in sorted(store_by_q):
        ranked = sorted(store_by_q[q], key=lambda r: _sample_case_rank(r, q), reverse=True)
        sample_cases.extend(ranked[:3])

    # 20 sample tickets from val (2-3 per queue, strictly never from frozen test)
    quotas = [3, 3, 3, 3, 2, 2, 2, 2]
    for q, take in zip(sorted(val_by_q), quotas, strict=True):
        for r in val_by_q[q][:take]:
            sample_tickets.append(
                {
                    "sample_id": r["case_id"],
                    "client_id": "acme_support",
                    "subject": r["subject"],
                    "message": r["body"],
                    "expected_queue": r["queue"],
                    "expected_priority": r["priority"],
                    "text_hash": r["text_hash"],
                }
            )

    # 8 clean, balanced study tickets from val (4 Block A + 4 Block B, 1 per queue)
    used_sample_hashes = {r["text_hash"] for r in sample_tickets}

    def _study_rank(rec: dict[str, Any], queue_id: str) -> tuple[int, int, int, int, str]:
        p = _sample_case_rank(rec, queue_id)
        body_len = len(str(rec["body"]))
        good_len = 1 if 120 <= body_len <= 600 else 0
        return (p[0], p[1], good_len, p[2], p[3])

    block_a: list[dict[str, Any]] = []
    block_b: list[dict[str, Any]] = []
    for idx, q in enumerate(sorted(val_by_q)):
        candidates = [r for r in val_by_q[q] if r["text_hash"] not in used_sample_hashes]
        ranked_study = sorted(
            candidates or val_by_q[q],
            key=lambda r, qid=q: _study_rank(r, qid),
            reverse=True,
        )
        chosen = ranked_study[0]
        target_block = block_a if idx % 2 == 0 else block_b
        block_label = "A" if idx % 2 == 0 else "B"
        slot_num = len(target_block) + 1
        target_block.append(
            {
                "study_slot": f"{block_label}{slot_num}",
                "block": block_label,
                "sample_id": chosen["case_id"],
                "client_id": "acme_support",
                "subject": chosen["subject"],
                "message": chosen["body"],
                "expected_queue": chosen["queue"],
                "expected_priority": chosen["priority"],
                "text_hash": chosen["text_hash"],
            }
        )
    study_tickets = block_a + block_b

    _assert_disjoint(sample_cases, test_split, "sample_cases vs test")
    _assert_disjoint(sample_cases, val_split, "sample_cases vs val")
    sample_ticket_hashes = {r["text_hash"] for r in sample_tickets}
    assert not (sample_ticket_hashes & {r["text_hash"] for r in test_split})
    study_hashes = {r["text_hash"] for r in study_tickets}
    assert not (study_hashes & {r["text_hash"] for r in test_split})
    assert not (study_hashes & {r["text_hash"] for r in sample_cases})
    assert not (study_hashes & sample_ticket_hashes)

    _write_jsonl(SAMPLES_DIR / "resolved_cases.jsonl", sample_cases)
    _write_jsonl(SAMPLES_DIR / "sample_tickets.jsonl", sample_tickets)
    _write_jsonl(SAMPLES_DIR / "study_tickets_8.jsonl", study_tickets)
    _write_jsonl(SAMPLES_DIR / "telecom_cases.jsonl", _telecom_sample_cases())

    manifest = {
        "dataset_repo": mapping_cfg["dataset_repo"],
        "dataset_revision": mapping_cfg["dataset_revision"],
        "dataset_file": mapping_cfg["dataset_file"],
        "raw_sha256": PINNED_SHA256,
        "seed": seed,
        "skipped_non_english": skipped_lang,
        "skipped_empty_or_short": skipped_empty,
        "skipped_exact_duplicates": skipped_dup,
        "total_clean_english": len(records),
        "splits": {
            "case_store": {
                "count": len(case_store),
                "queues": dict(sorted(Counter(r["queue"] for r in case_store).items())),
                "sha256": _sha256_file(PROCESSED_DIR / "case_store.jsonl"),
            },
            "val": {
                "count": len(val_split),
                "queues": dict(sorted(Counter(r["queue"] for r in val_split).items())),
                "sha256": _sha256_file(PROCESSED_DIR / "val.jsonl"),
            },
            "test": {
                "count": len(test_split),
                "queues": dict(sorted(Counter(r["queue"] for r in test_split).items())),
                "sha256": _sha256_file(PROCESSED_DIR / "test.jsonl"),
            },
            "test_eval_400": {
                "count": len(test_eval_400),
                "queues": dict(sorted(Counter(r["queue"] for r in test_eval_400).items())),
                "sha256": _sha256_file(PROCESSED_DIR / "test_eval_400.jsonl"),
            },
        },
        "committed_samples": {
            "resolved_cases": len(sample_cases),
            "sample_tickets": len(sample_tickets),
            "study_tickets": len(study_tickets),
            "telecom_cases": len(_telecom_sample_cases()),
        },
    }
    (PROCESSED_DIR / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare frozen stratified splits & samples.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    manifest = prepare_datasets(seed=args.seed)
    print(
        f"Prepared {manifest['total_clean_english']} clean EN tickets -> "
        f"case_store={manifest['splits']['case_store']['count']}, "
        f"val={manifest['splits']['val']['count']}, "
        f"test={manifest['splits']['test']['count']} "
        f"(balanced test_eval_400={manifest['splits']['test_eval_400']['count']}); "
        f"samples={manifest['committed_samples']}"
    )


if __name__ == "__main__":
    main()
