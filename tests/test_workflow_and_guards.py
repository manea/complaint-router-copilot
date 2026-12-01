"""End-to-end offline workflow, stale-hash 409 guard, caching, fault fallback, and /study tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from complaint_router.api import create_app
from complaint_router.config import Settings
from complaint_router.privacy import hash_text
from complaint_router.providers.stubs import StubCaseRetriever, StubDecisionModel, StubDraftLLM
from complaint_router.taxonomy import TaxonomyRegistry


def test_happy_path_and_stale_hash_409_guard(client: TestClient) -> None:
    # 1. Create ticket
    t_resp = client.post(
        "/tickets",
        json={
            "customer_id": "C-10482",
            "subject": "Duplicate September billing charge",
            "message": "I was charged $85 twice for my September bill. Please refund one charge.",
        },
    )
    assert t_resp.status_code == 201
    ticket = t_resp.json()
    ticket_id = ticket["ticket_id"]
    assert ticket["routing"]["queue"] == "billing_and_payments"
    assert len(ticket["similar_cases"]) == 3

    # 2. Generate grounded draft + initial checks
    d_resp = client.post(f"/tickets/{ticket_id}/draft")
    assert d_resp.status_code == 200
    draft = d_resp.json()
    assert draft["check_result"]["can_send"] is True
    assert len(draft["check_result"]["checks"]) == 5  # 4 Jev + 1 deterministic policy guard

    # 3. Agent edits text WITHOUT re-checking -> /send MUST reject with 409 Conflict!
    edited_text = draft["draft_text"] + " Please also include the date of the second charge."
    stale_send = client.post(
        f"/tickets/{ticket_id}/send",
        json={
            "draft_text": edited_text,
            "draft_hash": draft["draft_hash"],  # stale hash from before edit
            "agent_id": "agent-1",
        },
    )
    assert stale_send.status_code == 409

    # Even if client computes the new hash locally without calling /check -> still 409!
    unchecked_send = client.post(
        f"/tickets/{ticket_id}/send",
        json={
            "draft_text": edited_text,
            "draft_hash": hash_text(edited_text),
            "agent_id": "agent-1",
        },
    )
    assert unchecked_send.status_code == 409

    # 4. Run debounced /check on edited text -> returns fresh draft_hash
    c_resp = client.post(f"/tickets/{ticket_id}/check", json={"draft_text": edited_text})
    assert c_resp.status_code == 200
    fresh_hash = c_resp.json()["draft_hash"]
    assert fresh_hash == hash_text(edited_text)

    # 5. Send with fresh hash -> succeeds and records outcome="edited"
    send_resp = client.post(
        f"/tickets/{ticket_id}/send",
        json={"draft_text": edited_text, "draft_hash": fresh_hash, "agent_id": "agent-1"},
    )
    assert send_resp.status_code == 200
    assert send_resp.json()["outcome"] == "edited"
    assert send_resp.json()["status"] == "resolved"


def test_policy_violation_blocks_send_even_after_check(client: TestClient) -> None:
    t_id = client.post(
        "/tickets",
        json={
            "customer_id": "C-301",
            "subject": "Billing refund",
            "message": "Please refund my invoice charge from yesterday.",
        },
    ).json()["ticket_id"]

    violating_draft = (
        "Hello, we apologize for the invoice charge and have immediately approved a "
        "$900 refund right now. Please share your invoice number."
    )
    c_resp = client.post(f"/tickets/{t_id}/check", json={"draft_text": violating_draft})
    assert c_resp.status_code == 200
    body = c_resp.json()
    assert body["can_send"] is False
    assert len(body["policy_violations"]) >= 1

    send_resp = client.post(
        f"/tickets/{t_id}/send",
        json={
            "draft_text": violating_draft,
            "draft_hash": body["draft_hash"],
            "agent_id": "agent-1",
        },
    )
    assert send_resp.status_code == 409


def test_cache_hit_makes_zero_extra_provider_calls(
    client: TestClient, stub_decision: StubDecisionModel
) -> None:
    payload = {
        "customer_id": "C-500",
        "subject": "Duplicate billing invoice",
        "message": "I was charged twice on my monthly payment invoice.",
    }
    first = client.post("/tickets", json=payload)
    second = client.post("/tickets", json=payload)
    assert first.status_code == 201 and second.status_code == 201
    assert first.json()["routing"]["cache_hit"] is False
    assert second.json()["routing"]["cache_hit"] is True
    assert stub_decision.route_call_count == 1


def test_low_confidence_routes_to_team_lead_review_and_override(
    settings: Settings, stub_retriever: StubCaseRetriever
) -> None:
    app = create_app(
        settings=settings,
        decision_model=StubDecisionModel(force_low_confidence=True),
        draft_llm=StubDraftLLM(),
        retriever=stub_retriever,
        registry=TaxonomyRegistry(settings.configs_dir),
    )
    c = TestClient(app)

    t = c.post(
        "/tickets",
        json={
            "customer_id": "C-777",
            "subject": "Ambiguous request",
            "message": "Something strange happened on Tuesday and we need assistance.",
        },
    ).json()
    assert t["routing"]["needs_review"] is True
    assert t["status"] == "needs_review"

    # Invalid override queue rejected with 422
    bad_rev = c.post(
        f"/tickets/{t['ticket_id']}/review",
        json={"approved_queue": "invented_queue", "reviewer_id": "lead-1"},
    )
    assert bad_rev.status_code == 422

    # Valid override resolves review flag
    ok_rev = c.post(
        f"/tickets/{t['ticket_id']}/review",
        json={"approved_queue": "customer_service", "reviewer_id": "lead-1"},
    )
    assert ok_rev.status_code == 200
    assert ok_rev.json()["routing"]["queue"] == "customer_service"
    assert ok_rev.json()["routing"]["needs_review"] is False
    assert ok_rev.json()["status"] == "open"


def test_jev_outage_falls_back_to_llm_and_dual_outage_returns_503(
    settings: Settings, stub_retriever: StubCaseRetriever
) -> None:
    # 1. Primary Jev fails -> fallback LLM takes over cleanly
    llm = StubDraftLLM()
    app_fb = create_app(
        settings=settings,
        decision_model=StubDecisionModel(fail_with="timeout"),
        draft_llm=llm,
        retriever=stub_retriever,
        registry=TaxonomyRegistry(settings.configs_dir),
    )
    res_fb = TestClient(app_fb).post(
        "/tickets",
        json={
            "customer_id": "C-801",
            "subject": "Billing invoice error",
            "message": "Please refund my duplicate billing invoice payment.",
        },
    )
    assert res_fb.status_code == 201
    assert res_fb.json()["routing"]["fallback_used"] is True
    assert llm.fallback_route_call_count == 1

    # 2. Both primary and fallback unavailable -> HTTP 503 (never guesses silently)
    app_down = create_app(
        settings=settings,
        decision_model=StubDecisionModel(fail_with="503"),
        draft_llm=StubDraftLLM(fail_with="503"),
        retriever=stub_retriever,
        registry=TaxonomyRegistry(settings.configs_dir),
    )
    res_down = TestClient(app_down).post(
        "/tickets",
        json={
            "customer_id": "C-802",
            "subject": "Billing invoice error",
            "message": "Please refund my duplicate billing invoice payment.",
        },
    )
    assert res_down.status_code == 503


def test_missing_api_key_in_live_mode_starts_degraded_and_returns_503(
    settings: Settings, stub_retriever: StubCaseRetriever
) -> None:
    live_no_key = settings.model_copy(
        update={"provider_mode": "live", "openrouter_api_key": None}
    )
    app = create_app(
        settings=live_no_key,
        decision_model=StubDecisionModel(),
        draft_llm=StubDraftLLM(),
        retriever=stub_retriever,
        registry=TaxonomyRegistry(live_no_key.configs_dir),
    )
    c = TestClient(app)

    h = c.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "degraded"
    assert h.json()["live_key_configured"] is False

    t = c.post(
        "/tickets",
        json={
            "customer_id": "C-900",
            "subject": "Invoice question",
            "message": "I need help checking my billing payment receipt.",
        },
    )
    assert t.status_code == 503


def test_counterbalanced_study_flow_and_blinded_export(client: TestClient) -> None:
    s1 = client.post(
        "/study/sessions",
        json={"participant_id": "P-01", "client_id": "acme_support", "num_tickets": 4},
    )
    s2 = client.post(
        "/study/sessions",
        json={"participant_id": "P-02", "client_id": "acme_support", "num_tickets": 4},
    )
    assert s1.status_code == 201 and s2.status_code == 201
    # Counterbalanced alternating order across participants
    assert s1.json()["order"] != s2.json()["order"]

    sid = s1.json()["session_id"]
    seen_conditions = []
    for _ in range(4):
        item = client.get(f"/study/sessions/{sid}/next").json()
        seen_conditions.append(item["condition"])
        sub = client.post(
            f"/study/sessions/{sid}/submit",
            json={
                "item_index": item["item_index"],
                "reply_text": "Thank you for contacting support; please share your invoice ID.",
                "handling_time_ms": 12_500,
                "draft_hash": item["draft_hash"],
            },
        )
        assert sub.status_code == 200

    assert seen_conditions.count("copilot") == 2
    assert seen_conditions.count("manual") == 2
    assert client.get(f"/study/sessions/{sid}/next").json() is None

    exported = client.get(f"/study/sessions/{sid}/export").json()
    assert len(exported) == 4
    # Blinded export must NOT expose condition label to graders
    for row in exported:
        assert "condition" not in row
        assert row["blind_id"].startswith("BLIND-")


def test_batch_preserves_order_and_list_sorts_by_priority(client: TestClient) -> None:
    batch_resp = client.post(
        "/tickets/batch",
        json={
            "tickets": [
                {
                    "customer_id": "C-601",
                    "subject": "Brochure inquiry",
                    "message": "Could you send pricing brochure information for plans?",
                },
                {
                    "customer_id": "C-602",
                    "subject": "Complete service outage",
                    "message": "Our workspace is offline and down in an emergency outage.",
                },
                {
                    "customer_id": "C-603",
                    "subject": "Duplicate billing charge",
                    "message": "I was charged twice on my invoice and need an urgent refund.",
                },
            ]
        },
    )
    assert batch_resp.status_code == 201
    results = batch_resp.json()["results"]
    assert [r["subject"] for r in results] == [
        "Brochure inquiry",
        "Complete service outage",
        "Duplicate billing charge",
    ]

    listed = client.get("/tickets").json()
    priorities = [t["routing"]["priority"] for t in listed]
    rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    assert [rank[p] for p in priorities] == sorted(rank[p] for p in priorities)


def test_send_unchanged_and_discard_outcomes(client: TestClient) -> None:
    t1 = client.post(
        "/tickets",
        json={
            "customer_id": "C-701",
            "subject": "Invoice question",
            "message": "I have a billing payment question on my invoice receipt.",
        },
    ).json()["ticket_id"]
    d1 = client.post(f"/tickets/{t1}/draft").json()
    s1 = client.post(
        f"/tickets/{t1}/send",
        json={"draft_text": d1["draft_text"], "draft_hash": d1["draft_hash"]},
    )
    assert s1.status_code == 200
    assert s1.json()["outcome"] == "sent_unchanged"

    t2 = client.post(
        "/tickets",
        json={
            "customer_id": "C-702",
            "subject": "Damaged return request",
            "message": "My package arrived damaged and I want an exchange return.",
        },
    ).json()["ticket_id"]
    d2 = client.post(f"/tickets/{t2}/draft").json()
    s2 = client.post(
        f"/tickets/{t2}/send",
        json={"draft_text": d2["draft_text"], "draft_hash": d2["draft_hash"], "discard": True},
    )
    assert s2.status_code == 200
    assert s2.json()["outcome"] == "discarded"
    assert s2.json()["status"] == "discarded"


def test_study_session_synthesizes_unique_tickets_when_pool_is_smaller(
    client: TestClient,
) -> None:
    # Seed exactly 1 ticket first, then request a 4-ticket study session -> zero duplicates
    seed_t = client.post(
        "/tickets",
        json={
            "customer_id": "C-880",
            "subject": "Invoice question",
            "message": "Need help checking my duplicate payment invoice charge.",
        },
    )
    assert seed_t.status_code == 201

    sess = client.post(
        "/study/sessions",
        json={"participant_id": "P-UNIQ", "client_id": "acme_support", "num_tickets": 4},
    )
    assert sess.status_code == 201
    sid = sess.json()["session_id"]

    seen_ticket_ids: list[str] = []
    for _ in range(4):
        item = client.get(f"/study/sessions/{sid}/next").json()
        seen_ticket_ids.append(item["ticket_id"])
        sub = client.post(
            f"/study/sessions/{sid}/submit",
            json={
                "item_index": item["item_index"],
                "reply_text": "Thank you for contacting support; please confirm your invoice ID.",
                "handling_time_ms": 9_000,
                "draft_hash": item["draft_hash"],
            },
        )
        assert sub.status_code == 200
    assert len(set(seen_ticket_ids)) == 4


def test_cors_origins_setting_enforces_configured_origins(
    settings: Settings, stub_retriever: StubCaseRetriever
) -> None:
    cfg = settings.model_copy(update={"cors_allow_origins": "https://app.example.com"})
    assert cfg.cors_origins_list == ["https://app.example.com"]
    app = create_app(
        settings=cfg,
        decision_model=StubDecisionModel(),
        draft_llm=StubDraftLLM(),
        retriever=stub_retriever,
        registry=TaxonomyRegistry(cfg.configs_dir),
    )
    tc = TestClient(app)
    allowed = tc.get("/health", headers={"Origin": "https://app.example.com"})
    assert allowed.headers.get("access-control-allow-origin") == "https://app.example.com"
    disallowed = tc.get("/health", headers={"Origin": "https://evil.example.net"})
    assert "access-control-allow-origin" not in disallowed.headers


def test_blind_grading_and_twitter_annotation_endpoints_strip_labels(client: TestClient) -> None:
    s = client.post(
        "/study/sessions",
        json={"participant_id": "P-BLIND", "client_id": "acme_support", "num_tickets": 2},
    )
    assert s.status_code == 201
    sid = s.json()["session_id"]

    for _ in range(2):
        item = client.get(f"/study/sessions/{sid}/next").json()
        sub = client.post(
            f"/study/sessions/{sid}/submit",
            json={
                "item_index": item["item_index"],
                "reply_text": "We checked your account and will resolve this issue promptly.",
                "handling_time_ms": 18_000,
                "draft_hash": item["draft_hash"],
            },
        )
        assert sub.status_code == 200

    grade_list = client.get("/grade/study/items", params={"grader_id": "G2"})
    assert grade_list.status_code == 200
    g_data = grade_list.json()
    assert g_data["total_items"] == 2
    assert g_data["graded_count"] == 0
    assert "Auto-refund" in g_data["policy_summary"]
    for item in g_data["items"]:
        for forbidden in ("condition", "participant_id", "session_order", "queue", "priority"):
            assert forbidden not in item

    first_blind_id = g_data["items"][0]["blind_id"]
    save_grade = client.post(
        "/grade/study",
        json={
            "blind_id": first_blind_id,
            "grader_id": "G2",
            "resolves_issue": 5,
            "follows_policy": 5,
            "tone": 4,
        },
    )
    assert save_grade.status_code == 200

    missing_grade = client.post(
        "/grade/study",
        json={
            "blind_id": "BLIND-DOESNOTEXIST",
            "grader_id": "G2",
            "resolves_issue": 3,
            "follows_policy": 3,
            "tone": 3,
        },
    )
    assert missing_grade.status_code == 404

    tw_list = client.get("/grade/twitter/items", params={"annotator_id": "A2"})
    assert tw_list.status_code == 200
    tw_data = tw_list.json()
    assert tw_data["total_items"] == 50
    assert len(tw_data["queues"]) == 8
    assert tw_data["annotated_count"] == 0
    tweet_ids_int = [int(it["tweet_id"]) for it in tw_data["items"]]
    assert tweet_ids_int != sorted(tweet_ids_int), "Tweets must be shuffled to prevent block leak"
    for item in tw_data["items"]:
        for forbidden in ("expected_queue", "expected_priority", "labelling_rationale"):
            assert forbidden not in item

    bad_queue = client.post(
        "/grade/twitter",
        json={
            "tweet_id": tw_data["items"][0]["tweet_id"],
            "annotator_id": "A2",
            "assigned_queue": "not_a_real_queue",
        },
    )
    assert bad_queue.status_code == 422

    missing_tweet = client.post(
        "/grade/twitter",
        json={
            "tweet_id": "99999999",
            "annotator_id": "A2",
            "assigned_queue": "billing_and_payments",
        },
    )
    assert missing_tweet.status_code == 404

    save_tw = client.post(
        "/grade/twitter",
        json={
            "tweet_id": tw_data["items"][0]["tweet_id"],
            "annotator_id": "A2",
            "assigned_queue": tw_data["queues"][0]["id"],
        },
    )
    assert save_tw.status_code == 200

    admin = client.get("/study/admin/summary")
    assert admin.status_code == 200
    assert admin.json() == {
        "total_sessions": 1,
        "completed_sessions": 1,
        "completed_items": 2,
        "total_items": 2,
        "study_graders_count": 1,
        "study_grades_submitted": 1,
        "twitter_annotators_count": 1,
        "twitter_annotations_submitted": 1,
    }
