"""PII zero-leakage tests across application logs and stored audit records."""

from __future__ import annotations

import logging

from fastapi.testclient import TestClient

from complaint_router.api import create_app
from complaint_router.config import Settings
from complaint_router.privacy import configure_safe_logger, redact_pii
from complaint_router.providers.stubs import StubCaseRetriever, StubDecisionModel, StubDraftLLM
from complaint_router.taxonomy import TaxonomyRegistry


class _MemoryHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


def test_pii_and_complaint_text_never_appear_in_logs_or_audit(
    settings: Settings,
    stub_retriever: StubCaseRetriever,
) -> None:
    logger = configure_safe_logger("complaint_router.test_pii", level="DEBUG")
    handler = _MemoryHandler()
    logger.addHandler(handler)

    app = create_app(
        settings=settings,
        decision_model=StubDecisionModel(),
        draft_llm=StubDraftLLM(),
        retriever=stub_retriever,
        registry=TaxonomyRegistry(settings.configs_dir),
        logger=logger,
    )
    client = TestClient(app)

    canary_customer = "CUST-SECRET-9981"
    canary_email = "private.canary.user99@example.org"
    canary_phone = "+971-50-555-0199"
    canary_phrase = "UNIQUE_COMPLAINT_CANARY_XYZ789"
    canary_subject = "CANARY_SUBJECT_TOKEN_441"

    create_resp = client.post(
        "/tickets",
        json={
            "customer_id": canary_customer,
            "subject": canary_subject,
            "message": (
                f"Hello, {canary_phrase}. Reach me at {canary_email} or {canary_phone} "
                f"about my duplicate billing invoice charge."
            ),
        },
    )
    assert create_resp.status_code == 201
    ticket_id = create_resp.json()["ticket_id"]

    draft_resp = client.post(f"/tickets/{ticket_id}/draft")
    assert draft_resp.status_code == 200
    draft_data = draft_resp.json()

    send_resp = client.post(
        f"/tickets/{ticket_id}/send",
        json={
            "draft_text": draft_data["draft_text"],
            "draft_hash": draft_data["draft_hash"],
            "agent_id": "agent-1",
        },
    )
    assert send_resp.status_code == 200

    all_logs = "\n".join(handler.lines)
    assert len(handler.lines) >= 3, "Expected operational log events to be emitted"

    audit_blob = client.get("/audit").text
    for canary in (canary_customer, canary_email, canary_phone, canary_phrase, canary_subject):
        assert canary not in all_logs, f"PII canary '{canary}' leaked into logs:\n{all_logs}"
        assert canary not in audit_blob, f"PII canary '{canary}' leaked into audit:\n{audit_blob}"


def test_pii_redaction_filter_scrubs_secrets_and_contact_info() -> None:
    fake_token = "sk-or-" + "v1-" + ("a" * 24)
    fake_msg = (
        "Failed call for CUST-12345 email alice@company.io phone +1-415-555-0132 "
        f"key {fake_token}"
    )
    scrubbed = redact_pii(fake_msg)
    assert "CUST-12345" not in scrubbed
    assert "alice@company.io" not in scrubbed
    assert "415-555-0132" not in scrubbed
    assert fake_token not in scrubbed
    assert "[REDACTED_API_KEY]" in scrubbed
