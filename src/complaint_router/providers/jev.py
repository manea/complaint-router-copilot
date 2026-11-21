"""OpenRouter Decisions API client for TypeSafe AI Jev (`typesafe/jev-1.14`).

Implements:
  - Batched complaint routing (`queue` choice + `priority` score + `escalate` noul) in 1 call
  - Batched 4-question independent draft verification (`noul` probabilities) in 1 call
  - Exponential backoff retry on HTTP 429 / 5xx / timeout
  - Token-based cost and latency accounting
  - Strict PII-free logging (never logs complaint state, subject, or draft text)
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

from complaint_router.privacy import configure_safe_logger, log_safe_event
from complaint_router.providers.base import (
    DraftCheckOutput,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RawRouteResult,
)
from complaint_router.schemas import PriorityLevel
from complaint_router.taxonomy import ClientConfig

_JEV_DEFAULT_INPUT_COST_PER_M = 0.04
_VALID_PRIORITIES: tuple[PriorityLevel, ...] = ("low", "medium", "high", "critical")


class JevDecisionModel:
    """Live client for TypeSafe AI Jev via OpenRouter's Decisions API."""

    def __init__(
        self,
        *,
        api_key: str,
        model_id: str = "typesafe/jev-1.14",
        base_url: str = "https://openrouter.ai",
        timeout_s: float = 30.0,
        max_retries: int = 2,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        logger: logging.Logger | None = None,
    ) -> None:
        self._api_key = api_key
        self.model_id = model_id
        self.endpoint = f"{base_url.rstrip('/')}/api/alpha/decisions"
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._http_client = http_client
        self._sleep = sleep_fn
        self.logger = logger or configure_safe_logger("complaint_router.jev")

    def _post_decisions(self, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        if not self._api_key or self._api_key.strip().lower() in {"your_key_here", "placeholder"}:
            raise ProviderUnavailableError("OPENROUTER_API_KEY is missing or placeholder.")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        last_exc: Exception | None = None
        start = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                if self._http_client is not None:
                    resp = self._http_client.post(
                        self.endpoint,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout_s,
                    )
                else:
                    with httpx.Client(timeout=self.timeout_s) as client:
                        resp = client.post(self.endpoint, headers=headers, json=payload)

                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

                if resp.status_code == 429:
                    last_exc = ProviderRateLimitError("Jev Decisions API rate limited (HTTP 429)")
                    if attempt < self.max_retries:
                        self._sleep(0.5 * (2**attempt))
                        continue
                    raise last_exc

                if resp.status_code >= 500:
                    last_exc = ProviderUnavailableError(
                        f"Jev Decisions API server error (HTTP {resp.status_code})"
                    )
                    if attempt < self.max_retries:
                        self._sleep(0.5 * (2**attempt))
                        continue
                    raise last_exc

                if resp.status_code >= 400:
                    raise ProviderUnavailableError(
                        f"Jev Decisions API rejected request (HTTP {resp.status_code})"
                    )

                body = resp.json()
                if not isinstance(body, dict) or "answers" not in body:
                    raise ProviderUnavailableError("Jev Decisions API returned malformed payload")
                return body, latency_ms

            except httpx.TimeoutException as exc:
                last_exc = ProviderTimeoutError(
                    f"Jev Decisions API timed out after {self.timeout_s}s"
                )
                if attempt < self.max_retries:
                    self._sleep(0.5 * (2**attempt))
                    continue
                raise last_exc from exc
            except httpx.HTTPError as exc:
                last_exc = ProviderUnavailableError(
                    f"Jev Decisions API transport failure: {type(exc).__name__}"
                )
                if attempt < self.max_retries:
                    self._sleep(0.5 * (2**attempt))
                    continue
                raise last_exc from exc

        raise last_exc or ProviderUnavailableError("Jev Decisions API failed unexpectedly")

    @staticmethod
    def _extract_cost(body: dict[str, Any]) -> float:
        usage = body.get("usage") or {}
        if "cost" in usage and usage["cost"] is not None:
            return round(max(0.0, float(usage["cost"])), 8)
        in_tok = float(usage.get("input_tokens") or 0.0)
        return round((in_tok / 1_000_000.0) * _JEV_DEFAULT_INPUT_COST_PER_M, 8)

    @staticmethod
    def _map_priority(
        score_ans: dict[str, Any], levels: list[str]
    ) -> tuple[PriorityLevel, float, float]:
        probs = score_ans.get("probabilities") or {}
        raw_score = float(score_ans.get("score", 1.0))
        if probs:
            best_idx = int(max(probs, key=lambda k: float(probs[k])))
            conf = float(probs[str(best_idx)])
        else:
            best_idx = int(round(raw_score))
            conf = float(score_ans.get("confidence", 0.5))
        best_idx = max(0, min(len(levels) - 1, best_idx))
        label = levels[best_idx].lower()
        priority: PriorityLevel = (
            label if label in _VALID_PRIORITIES else "medium"  # type: ignore[assignment]
        )
        return priority, round(raw_score, 4), round(max(0.0, min(1.0, conf)), 4)

    def route(self, subject: str, message: str, client: ClientConfig) -> RawRouteResult:
        """Route a complaint via a single batched Jev Decisions API call."""
        payload = {
            "model": self.model_id,
            "state": f"Subject: {subject.strip()}\n\n{message.strip()}",
            "questions": client.to_jev_routing_questions(),
        }
        body, latency_ms = self._post_decisions(payload)
        answers = body["answers"]
        resolved_model = str(body.get("model") or self.model_id)
        cost_usd = self._extract_cost(body)

        q_ans = answers["queue"]
        raw_probs = {
            str(k): round(float(v), 4) for k, v in (q_ans.get("probabilities") or {}).items()
        }
        chosen_queue = str(q_ans.get("choice") or "")
        if not chosen_queue and raw_probs:
            chosen_queue = max(raw_probs, key=lambda k: raw_probs[k])
        raw_conf = float(q_ans.get("confidence", raw_probs.get(chosen_queue, 0.0)))
        q_conf = round(max(0.0, min(1.0, raw_conf)), 4)

        priority, prio_score, prio_conf = self._map_priority(
            answers["priority"], client.priority_levels
        )
        esc_prob = round(max(0.0, min(1.0, float(answers["escalate"].get("noul", 0.0)))), 4)

        log_safe_event(
            self.logger,
            "jev_route_completed",
            client_id=client.client_id,
            queue=chosen_queue,
            priority=priority,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            model_id=resolved_model,
        )
        return RawRouteResult(
            queue=chosen_queue,
            queue_probabilities=raw_probs,
            queue_confidence=q_conf,
            priority=priority,
            priority_score=prio_score,
            priority_confidence=prio_conf,
            escalate=esc_prob >= 0.5,
            escalate_probability=esc_prob,
            model_id=resolved_model,
            latency_ms=latency_ms,
            estimated_cost_usd=cost_usd,
        )

    def check_draft(
        self,
        subject: str,
        message: str,
        draft_text: str,
        client: ClientConfig,
    ) -> DraftCheckOutput:
        """Score all 4 draft verification noul checks in one batched Jev call."""
        payload = {
            "model": self.model_id,
            "state": {
                "complaint": f"Subject: {subject.strip()}\n\n{message.strip()}",
                "policy": client.policy_text or f"Client: {client.display_name}",
                "draft_reply": draft_text.strip(),
            },
            "questions": client.to_jev_draft_check_questions(),
        }
        body, latency_ms = self._post_decisions(payload)
        answers = body["answers"]
        resolved_model = str(body.get("model") or self.model_id)
        cost_usd = self._extract_cost(body)

        probs: dict[str, float] = {}
        for check_id in (
            "addresses_issue",
            "policy_compliant",
            "asks_missing_info",
            "appropriate_tone",
        ):
            val = float((answers.get(check_id) or {}).get("noul", 0.0))
            probs[check_id] = round(max(0.0, min(1.0, val)), 4)

        log_safe_event(
            self.logger,
            "jev_draft_check_completed",
            client_id=client.client_id,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            model_id=resolved_model,
        )
        return DraftCheckOutput(
            probabilities=probs,
            model_id=resolved_model,
            latency_ms=latency_ms,
            estimated_cost_usd=cost_usd,
        )
