"""Offline MockTransport tests for live OpenRouter Jev and DraftLLM clients.

Tests exact request payloads, response parsing, retry/backoff on 429/5xx/timeout,
automatic Jev -> LLM fallback, cost/latency accounting, and PII-free logging
without touching the network or spending any API credits.
"""

from __future__ import annotations

import json
import logging
import os

import httpx
import pytest
from fastapi.testclient import TestClient

from complaint_router.api import create_app
from complaint_router.config import Settings
from complaint_router.privacy import configure_safe_logger
from complaint_router.providers.base import (
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from complaint_router.providers.jev import JevDecisionModel
from complaint_router.providers.openrouter_llm import OpenRouterDraftLLM
from complaint_router.providers.stubs import StubCaseRetriever
from complaint_router.taxonomy import TaxonomyRegistry


class _CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


def test_jev_route_and_draft_check_payloads_and_cost_parsing(settings: Settings) -> None:
    seen_requests: list[dict] = []
    client_cfg = TaxonomyRegistry(settings.configs_dir).get("acme_support")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/alpha/decisions"
        assert request.headers["authorization"] == "Bearer dummy-unit-test-token"
        payload = json.loads(request.content.decode("utf-8"))
        seen_requests.append(payload)
        if "queue" in payload["questions"]:
            return httpx.Response(
                200,
                json={
                    "model": "typesafe/jev-1.14-20261014",
                    "answers": {
                        "queue": {
                            "type": "choice",
                            "choice": "billing_and_payments",
                            "probabilities": {
                                "billing_and_payments": 0.94,
                                "customer_service": 0.06,
                            },
                            "confidence": 0.94,
                        },
                        "priority": {
                            "type": "score",
                            "score": 2.61,
                            "probabilities": {"2": 0.39, "3": 0.61},
                            "confidence": 0.61,
                        },
                        "escalate": {"type": "noul", "noul": 0.89},
                    },
                    "usage": {"input_tokens": 412, "output_tokens": 60, "cost": 0.0000165},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14-20261014",
                "answers": {
                    "addresses_issue": {"type": "noul", "noul": 0.95},
                    "policy_compliant": {"type": "noul", "noul": 0.91},
                    "asks_missing_info": {"type": "noul", "noul": 0.87},
                    "appropriate_tone": {"type": "noul", "noul": 0.96},
                },
                "usage": {"input_tokens": 520, "output_tokens": 40, "cost": 0.0000208},
            },
        )

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    logger = configure_safe_logger("complaint_router.test_jev_pii", level="DEBUG")
    cap = _CaptureHandler()
    logger.addHandler(cap)

    jev = JevDecisionModel(
        api_key="dummy-unit-test-token",
        http_client=mock_http,
        sleep_fn=lambda _: None,
        logger=logger,
    )

    canary_secret_text = "PRIVATE_CANARY_COMPLAINT_9921"
    route_res = jev.route("Double charge", f"Billing error: {canary_secret_text}", client_cfg)
    assert route_res.queue == "billing_and_payments"
    assert route_res.queue_confidence == 0.94
    assert route_res.priority == "critical"
    assert route_res.escalate is True
    assert route_res.escalate_probability == 0.89
    assert route_res.estimated_cost_usd == pytest.approx(0.0000165)

    chk_res = jev.check_draft(
        "Double charge",
        f"Billing error: {canary_secret_text}",
        "Hello, sorry for the double charge. Please share your invoice number.",
        client_cfg,
    )
    assert chk_res.probabilities["addresses_issue"] == 0.95
    assert chk_res.probabilities["policy_compliant"] == 0.91
    assert chk_res.estimated_cost_usd == pytest.approx(0.0000208)

    # Ensure batched state schema matches Decisions API contract and zero PII leaked to logs
    assert len(seen_requests) == 2
    assert set(seen_requests[0]["questions"]) == {"queue", "priority", "escalate"}
    assert set(seen_requests[1]["state"]) == {"complaint", "policy", "draft_reply"}
    assert canary_secret_text not in "\n".join(cap.lines)


def test_jev_retries_429_and_500_then_succeeds(settings: Settings) -> None:
    client_cfg = TaxonomyRegistry(settings.configs_dir).get("acme_support")
    attempts = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        if attempts["n"] == 2:
            return httpx.Response(503, json={"error": "upstream unavailable"})
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "answers": {
                    "queue": {
                        "type": "choice",
                        "choice": "technical_support",
                        "probabilities": {"technical_support": 0.9},
                        "confidence": 0.9,
                    },
                    "priority": {
                        "type": "score",
                        "score": 1.1,
                        "probabilities": {"1": 0.8},
                        "confidence": 0.8,
                    },
                    "escalate": {"type": "noul", "noul": 0.1},
                },
                "usage": {"input_tokens": 250},
            },
        )

    jev = JevDecisionModel(
        api_key="dummy-unit-test-token",
        max_retries=2,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=lambda _: None,
    )
    res = jev.route("App crash", "Desktop export crashes with error", client_cfg)
    assert attempts["n"] == 3
    assert res.queue == "technical_support"
    assert res.estimated_cost_usd == pytest.approx(0.00001)


@pytest.mark.parametrize(
    ("status_or_exc", "expected_err"),
    [
        (429, ProviderRateLimitError),
        (500, ProviderUnavailableError),
        ("timeout", ProviderTimeoutError),
    ],
)
def test_jev_fault_triggers_openrouter_llm_fallback_in_api(
    settings: Settings,
    stub_retriever: StubCaseRetriever,
    status_or_exc: int | str,
    expected_err: type[Exception],
) -> None:
    client_cfg = TaxonomyRegistry(settings.configs_dir).get("acme_support")

    def jev_fail(_request: httpx.Request) -> httpx.Response:
        if status_or_exc == "timeout":
            raise httpx.ReadTimeout("simulated read timeout")
        return httpx.Response(int(status_or_exc), json={"error": "injected fault"})

    jev = JevDecisionModel(
        api_key="dummy-unit-test-token",
        max_retries=1,
        http_client=httpx.Client(transport=httpx.MockTransport(jev_fail)),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(expected_err):
        jev.route("Invoice bug", "Charged twice on my invoice", client_cfg)

    def llm_ok(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/chat/completions"
        body = json.loads(request.content.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        if "Classify this customer complaint" in sys_msg:
            content = json.dumps(
                {
                    "queue": "billing_and_payments",
                    "confidence": 0.88,
                    "priority": "high",
                    "escalate": False,
                }
            )
        else:
            content = (
                "Hello, sorry for the duplicate charge. Under our policy, verified refunds "
                "under $150 process within 5-10 business days. Please share your invoice number."
            )
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-4o-mini",
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 80},
            },
        )

    llm = OpenRouterDraftLLM(
        api_key="dummy-unit-test-token",
        max_retries=1,
        http_client=httpx.Client(transport=httpx.MockTransport(llm_ok)),
        sleep_fn=lambda _: None,
    )

    # Wire live-mock Jev (failing) + live-mock OpenRouter LLM (succeeding) into FastAPI
    app = create_app(
        settings=settings,
        decision_model=jev,
        draft_llm=llm,
        retriever=stub_retriever,
        registry=TaxonomyRegistry(settings.configs_dir),
    )
    tc = TestClient(app)
    resp = tc.post(
        "/tickets",
        json={
            "customer_id": "C-FALLBACK-1",
            "subject": "Duplicate billing invoice",
            "message": "I was charged twice on my September invoice.",
        },
    )
    assert resp.status_code == 201
    routing = resp.json()["routing"]
    assert routing["fallback_used"] is True
    assert routing["queue"] == "billing_and_payments"
    assert routing["model_id"].endswith(":fallback")


@pytest.mark.live
def test_opt_in_live_jev_smoke(settings: Settings) -> None:
    if os.environ.get("RUN_LIVE_API_TESTS") != "1":
        pytest.skip("Opt-in live API test skipped (set RUN_LIVE_API_TESTS=1)")
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key or api_key == "your_key_here":
        pytest.skip("OPENROUTER_API_KEY not configured")
    client_cfg = TaxonomyRegistry(settings.configs_dir).get("acme_support")
    jev = JevDecisionModel(api_key=api_key, model_id=settings.jev_model)
    res = jev.route(
        "Duplicate charge",
        "I was charged twice for my September bill. Please refund the second payment.",
        client_cfg,
    )
    assert res.queue in client_cfg.queue_ids
