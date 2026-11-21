"""12+ adversarial payload validation tests enforcing HTTP 422 naming offending fields."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

ADVERSARIAL_TICKET_CASES: list[tuple[str, dict[str, Any], str]] = [
    (
        "empty_message",
        {"customer_id": "C-1001", "subject": "Duplicate charge", "message": ""},
        "message",
    ),
    (
        "whitespace_only_message",
        {"customer_id": "C-1001", "subject": "Duplicate charge", "message": "     \n\t   "},
        "message",
    ),
    (
        "punctuation_only_subject",
        {
            "customer_id": "C-1001",
            "subject": "!!! ??? ---",
            "message": "I was charged twice for my September bill.",
        },
        "subject",
    ),
    (
        "missing_subject",
        {"customer_id": "C-1001", "message": "I was charged twice for my September bill."},
        "subject",
    ),
    (
        "missing_customer_id",
        {"subject": "Duplicate charge", "message": "I was charged twice for my September bill."},
        "customer_id",
    ),
    (
        "invalid_customer_id_with_spaces",
        {
            "customer_id": "bad customer id!",
            "subject": "Duplicate charge",
            "message": "I was charged twice for my September bill.",
        },
        "customer_id",
    ),
    (
        "oversized_message_over_10k",
        {
            "customer_id": "C-1001",
            "subject": "Too long message",
            "message": "a" * 10_001,
        },
        "message",
    ),
    (
        "non_string_message_integer",
        {
            "customer_id": "C-1001",
            "subject": "Duplicate charge",
            "message": 123456789,
        },
        "message",
    ),
    (
        "extra_unexpected_field",
        {
            "customer_id": "C-1001",
            "subject": "Duplicate charge",
            "message": "I was charged twice for my September bill.",
            "admin_override": True,
        },
        "admin_override",
    ),
    (
        "invalid_client_id_uppercase",
        {
            "customer_id": "C-1001",
            "subject": "Duplicate charge",
            "message": "I was charged twice for my September bill.",
            "client_id": "INVALID CLIENT",
        },
        "client_id",
    ),
    (
        "unknown_client_id",
        {
            "customer_id": "C-1001",
            "subject": "Duplicate charge",
            "message": "I was charged twice for my September bill.",
            "client_id": "nonexistent_corp",
        },
        "client_id",
    ),
    (
        "too_short_message",
        {"customer_id": "C-1001", "subject": "Help", "message": "Hi"},
        "message",
    ),
]


@pytest.mark.parametrize(
    ("case_name", "payload", "expected_field"),
    ADVERSARIAL_TICKET_CASES,
    ids=[c[0] for c in ADVERSARIAL_TICKET_CASES],
)
def test_adversarial_ticket_rejected_with_422_naming_field(
    client: TestClient,
    case_name: str,
    payload: dict[str, Any],
    expected_field: str,
) -> None:
    resp = client.post("/tickets", json=payload)
    assert resp.status_code == 422, f"{case_name} returned {resp.status_code}: {resp.text}"
    body = resp.json()
    # Both RequestValidationError and custom unknown_client 422 expose offending_fields
    offending = body.get("offending_fields") or body.get("detail", {}).get("offending_fields", [])
    assert expected_field in offending, f"{case_name}: expected {expected_field} in {body}"


def test_batch_empty_and_all_or_nothing_rejection(client: TestClient) -> None:
    # Empty batch rejected
    empty_resp = client.post("/tickets/batch", json={"tickets": []})
    assert empty_resp.status_code == 422
    assert "tickets" in empty_resp.json()["offending_fields"]

    # One invalid item rejects entire batch (zero tickets saved)
    mixed_resp = client.post(
        "/tickets/batch",
        json={
            "tickets": [
                {
                    "customer_id": "C-2001",
                    "subject": "Valid invoice issue",
                    "message": "Please check duplicate billing charge on invoice 44.",
                },
                {
                    "customer_id": "C-2002",
                    "subject": "Bad item",
                    "message": "   ",
                },
            ]
        },
    )
    assert mixed_resp.status_code == 422
    assert any("message" in f for f in mixed_resp.json()["offending_fields"])
    assert client.get("/tickets").json() == []
