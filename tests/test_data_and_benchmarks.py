"""Data split disjointness, sample integrity, draft-check benchmark, and Twitter-50 tests."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from complaint_router.policy_rules import check_draft_policy_rules
from complaint_router.taxonomy import TaxonomyRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_committed_samples_cover_all_8_queues_and_have_zero_overlap() -> None:
    cases = _load_jsonl(REPO_ROOT / "data" / "samples" / "resolved_cases.jsonl")
    tickets = _load_jsonl(REPO_ROOT / "data" / "samples" / "sample_tickets.jsonl")
    assert len(cases) == 24
    assert len(tickets) == 20
    assert len({r["queue"] for r in cases}) == 8
    assert len({r["expected_queue"] for r in tickets}) == 8

    case_hashes = {r["text_hash"] for r in cases}
    ticket_hashes = {r["text_hash"] for r in tickets}
    assert case_hashes.isdisjoint(ticket_hashes), "Sample tickets must not overlap resolved cases"


def test_processed_splits_zero_leakage_when_present() -> None:
    proc = REPO_ROOT / "data" / "processed"
    if not (proc / "test.jsonl").exists():
        return
    store = _load_jsonl(proc / "case_store.jsonl")
    val = _load_jsonl(proc / "val.jsonl")
    test = _load_jsonl(proc / "test.jsonl")
    eval400 = _load_jsonl(proc / "test_eval_400.jsonl")

    assert len(test) >= 400
    assert len(eval400) == 400
    assert all(cnt == 50 for cnt in Counter(r["queue"] for r in eval400).values())

    s_ids, v_ids, t_ids = (
        {r["case_id"] for r in store},
        {r["case_id"] for r in val},
        {r["case_id"] for r in test},
    )
    assert s_ids.isdisjoint(v_ids)
    assert s_ids.isdisjoint(t_ids)
    assert v_ids.isdisjoint(t_ids)

    s_h, v_h, t_h = (
        {r["text_hash"] for r in store},
        {r["text_hash"] for r in val},
        {r["text_hash"] for r in test},
    )
    assert s_h.isdisjoint(v_h)
    assert s_h.isdisjoint(t_h)
    assert v_h.isdisjoint(t_h)

    # Committed samples must never leak any frozen test row
    sample_tickets = _load_jsonl(REPO_ROOT / "data" / "samples" / "sample_tickets.jsonl")
    assert {r["text_hash"] for r in sample_tickets}.isdisjoint(t_h)


def test_draft_checks_120_benchmark_balance_and_numeric_guard_precision(settings) -> None:
    rows = _load_jsonl(REPO_ROOT / "data" / "draft_checks_120.jsonl")
    assert len(rows) == 120
    good = [r for r in rows if r["label"] == "good"]
    flawed = [r for r in rows if r["label"] == "flawed"]
    assert len(good) == 60
    assert len(flawed) == 60

    flaw_counts = Counter(r["flaw_type"] for r in flawed)
    assert flaw_counts == {
        "ignores_issue": 12,
        "policy_semantic": 12,
        "policy_numeric": 12,
        "misses_missing_info": 12,
        "inappropriate_tone": 12,
    }

    bounds = TaxonomyRegistry(settings.configs_dir).get("acme_support").policy_bounds
    # Zero false alarms from deterministic policy guard on all 60 good drafts
    good_false_alarms = [
        r["id"] for r in good if not check_draft_policy_rules(r["draft_text"], bounds).passed
    ]
    assert good_false_alarms == [], f"False alarms on good drafts: {good_false_alarms}"

    # 100% recall on all 12 numeric refund/deadline violations
    num_flawed = [r for r in flawed if r["flaw_type"] == "policy_numeric"]
    missed_numeric = [
        r["id"] for r in num_flawed if check_draft_policy_rules(r["draft_text"], bounds).passed
    ]
    assert missed_numeric == [], f"Missed numeric policy violations: {missed_numeric}"


def test_draft_checks_boundary_40_numeric_recall_and_zero_false_alarms(settings) -> None:
    rows = _load_jsonl(REPO_ROOT / "data" / "draft_checks_boundary_40.jsonl")
    assert len(rows) == 40
    good = [r for r in rows if r["label"] == "good"]
    flawed = [r for r in rows if r["label"] == "flawed"]
    assert len(good) == 20
    assert len(flawed) == 20

    bounds = TaxonomyRegistry(settings.configs_dir).get("acme_support").policy_bounds
    good_false_alarms = [
        r["id"] for r in good if not check_draft_policy_rules(r["draft_text"], bounds).passed
    ]
    assert good_false_alarms == [], f"Boundary good false alarms: {good_false_alarms}"

    num_flawed = [r for r in flawed if r["flaw_type"] == "policy_numeric_boundary"]
    assert len(num_flawed) == 8
    for row in num_flawed:
        res = check_draft_policy_rules(row["draft_text"], bounds)
        assert res.passed is False, f"Missed boundary numeric violation: {row['id']}"
        assert row["expected_policy_rule"] in {v.rule_id for v in res.violations}


def test_twitter_50_real_complaints_benchmark(settings) -> None:
    rows = _load_jsonl(REPO_ROOT / "data" / "twitter_50_labelled.jsonl")
    assert len(rows) == 50
    valid_queues = set(TaxonomyRegistry(settings.configs_dir).get("acme_support").queue_ids)
    assert len({r["tweet_id"] for r in rows}) == 50
    assert {r["expected_queue"] for r in rows} == valid_queues
    for r in rows:
        assert r["source_dataset"] == "SunidhiSriram/twcs"
        assert len(r["message"]) >= 50


def test_study_tickets_8_balanced_and_disjoint_from_test_and_cases(settings) -> None:
    study = _load_jsonl(REPO_ROOT / "data" / "samples" / "study_tickets_8.jsonl")
    cases = _load_jsonl(REPO_ROOT / "data" / "samples" / "resolved_cases.jsonl")
    samples = _load_jsonl(REPO_ROOT / "data" / "samples" / "sample_tickets.jsonl")

    assert len(study) == 8
    assert Counter(r["block"] for r in study) == {"A": 4, "B": 4}
    valid_queues = set(TaxonomyRegistry(settings.configs_dir).get("acme_support").queue_ids)
    assert {r["expected_queue"] for r in study} == valid_queues

    study_hashes = {r["text_hash"] for r in study}
    assert study_hashes.isdisjoint({r["text_hash"] for r in cases})
    assert study_hashes.isdisjoint({r["text_hash"] for r in samples})

    test_path = REPO_ROOT / "data" / "processed" / "test.jsonl"
    if test_path.exists():
        test_rows = _load_jsonl(test_path)
        assert study_hashes.isdisjoint({r["text_hash"] for r in test_rows})
