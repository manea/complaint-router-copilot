"""OpenRouter Chat Completions client for grounded drafting and Jev-outage fallback routing."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from typing import Any

import httpx

from complaint_router.privacy import configure_safe_logger, log_safe_event
from complaint_router.providers.base import (
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RawDraftResult,
    RawRouteResult,
)
from complaint_router.schemas import PriorityLevel, SimilarCase
from complaint_router.taxonomy import ClientConfig

_VALID_PRIORITIES: tuple[PriorityLevel, ...] = ("low", "medium", "high", "critical")
_PRIORITY_TO_SCORE: dict[PriorityLevel, float] = {
    "low": 0.25,
    "medium": 1.25,
    "high": 2.15,
    "critical": 2.9,
}
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


class OpenRouterDraftLLM:
    """Grounded reply generator and structured fallback router via OpenRouter Chat API."""

    def __init__(
        self,
        *,
        api_key: str,
        model_id: str = "openai/gpt-4o-mini",
        base_url: str = "https://openrouter.ai",
        timeout_s: float = 30.0,
        max_retries: int = 2,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        logger: logging.Logger | None = None,
    ) -> None:
        self._api_key = api_key
        self.model_id = model_id
        self.endpoint = f"{base_url.rstrip('/')}/api/v1/chat/completions"
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._http_client = http_client
        self._sleep = sleep_fn
        self.logger = logger or configure_safe_logger("complaint_router.llm")

    def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 450,
    ) -> tuple[str, str, float, float]:
        if not self._api_key or self._api_key.strip().lower() in {"your_key_here", "placeholder"}:
            raise ProviderUnavailableError("OPENROUTER_API_KEY is missing or placeholder.")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        last_exc: Exception | None = None
        start = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                if self._http_client is not None:
                    resp = self._http_client.post(
                        self.endpoint, headers=headers, json=payload, timeout=self.timeout_s
                    )
                else:
                    with httpx.Client(timeout=self.timeout_s) as client:
                        resp = client.post(self.endpoint, headers=headers, json=payload)

                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

                if resp.status_code == 429:
                    last_exc = ProviderRateLimitError("OpenRouter Chat API rate limited (HTTP 429)")
                    if attempt < self.max_retries:
                        self._sleep(0.5 * (2**attempt))
                        continue
                    raise last_exc
                if resp.status_code >= 500:
                    last_exc = ProviderUnavailableError(
                        f"OpenRouter Chat API server error (HTTP {resp.status_code})"
                    )
                    if attempt < self.max_retries:
                        self._sleep(0.5 * (2**attempt))
                        continue
                    raise last_exc
                if resp.status_code >= 400:
                    raise ProviderUnavailableError(
                        f"OpenRouter Chat API rejected request (HTTP {resp.status_code})"
                    )

                body = resp.json()
                choices = body.get("choices") or []
                if not choices:
                    raise ProviderUnavailableError("OpenRouter Chat API returned empty choices")
                content = str((choices[0].get("message") or {}).get("content") or "").strip()
                if not content:
                    raise ProviderUnavailableError("OpenRouter Chat API returned empty text")

                usage = body.get("usage") or {}
                cost = float(usage.get("cost") or 0.0)
                if cost <= 0.0:
                    pt = float(usage.get("prompt_tokens") or 0.0)
                    ct = float(usage.get("completion_tokens") or 0.0)
                    cost = (pt * 0.15 + ct * 0.60) / 1_000_000.0
                resolved_model = str(body.get("model") or self.model_id)
                return content, resolved_model, latency_ms, round(max(0.0, cost), 8)

            except httpx.TimeoutException as exc:
                last_exc = ProviderTimeoutError(
                    f"OpenRouter Chat API timed out after {self.timeout_s}s"
                )
                if attempt < self.max_retries:
                    self._sleep(0.5 * (2**attempt))
                    continue
                raise last_exc from exc
            except httpx.HTTPError as exc:
                last_exc = ProviderUnavailableError(
                    f"OpenRouter Chat API transport error: {type(exc).__name__}"
                )
                if attempt < self.max_retries:
                    self._sleep(0.5 * (2**attempt))
                    continue
                raise last_exc from exc

        raise last_exc or ProviderUnavailableError("OpenRouter Chat API failed unexpectedly")

    def generate_draft(
        self,
        subject: str,
        message: str,
        similar_cases: list[SimilarCase],
        client: ClientConfig,
    ) -> RawDraftResult:
        """Generate a concise reply grounded ONLY in the complaint, top-3 cases, and policy."""
        cases_block = "\n\n".join(
            f"- Case {c.case_id} (queue={c.queue}, sim={c.similarity:.2f}):\n"
            f"  Subject: {c.subject}\n  Resolution: {c.resolution}"
            for c in similar_cases
        ) or "No similar historical cases available."

        system_prompt = (
            f"You are an agent copilot drafting a customer reply for {client.display_name}. "
            "Use ONLY the customer's complaint, the retrieved resolved cases, and the client "
            "policy below. Never invent facts, refund exceptions, or timelines outside the "
            "policy. Be empathetic, concise (3-5 sentences), address the exact issue, and ask "
            "for any missing verification details (such as order/invoice ID or account email). "
            "Return only the reply body text."
        )
        user_prompt = (
            f"CLIENT POLICY:\n{client.policy_text}\n\n"
            f"SIMILAR RESOLVED CASES:\n{cases_block}\n\n"
            f"CUSTOMER COMPLAINT:\nSubject: {subject}\n{message}"
        )
        text, resolved_model, latency_ms, cost = self._chat(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        )
        log_safe_event(
            self.logger,
            "llm_draft_generated",
            client_id=client.client_id,
            latency_ms=latency_ms,
            cost_usd=cost,
            model_id=resolved_model,
        )
        return RawDraftResult(
            draft_text=text,
            model_id=resolved_model,
            latency_ms=latency_ms,
            estimated_cost_usd=cost,
        )

    def fallback_route(
        self,
        subject: str,
        message: str,
        client: ClientConfig,
    ) -> RawRouteResult:
        """Structured JSON fallback router when Jev is unavailable (Proposal Risk #4)."""
        queue_lines = "\n".join(f"- {q.id}: {q.description}" for q in client.queues)
        system_prompt = (
            f"Classify this customer complaint for {client.display_name}. "
            "Respond with ONLY a compact JSON object containing keys: "
            '"queue" (must be one of the listed IDs), "confidence" (float 0..1), '
            '"priority" (one of low, medium, high, critical), "escalate" (boolean).'
        )
        user_prompt = (
            f"QUEUES:\n{queue_lines}\n\n"
            f"COMPLAINT:\nSubject: {subject}\n{message}"
        )
        content, resolved_model, latency_ms, cost = self._chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=160,
        )
        match = _JSON_BLOCK_RE.search(content)
        if not match:
            raise ProviderUnavailableError("Fallback LLM returned non-JSON routing output")
        try:
            parsed: dict[str, Any] = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ProviderUnavailableError("Fallback LLM returned invalid JSON") from exc

        queue = str(parsed.get("queue") or "").strip()
        if queue not in client.queue_ids:
            raise ProviderUnavailableError(
                f"Fallback LLM returned queue '{queue}' outside {client.queue_ids}"
            )
        conf = round(max(0.0, min(1.0, float(parsed.get("confidence", 0.65)))), 4)
        raw_prio = str(parsed.get("priority", "medium")).strip().lower()
        priority: PriorityLevel = (
            raw_prio if raw_prio in _VALID_PRIORITIES else "medium"  # type: ignore[assignment]
        )
        escalate = bool(parsed.get("escalate", False))

        rem = round((1.0 - conf) / max(1, len(client.queue_ids) - 1), 4)
        probs = {qid: (conf if qid == queue else rem) for qid in client.queue_ids}
        log_safe_event(
            self.logger,
            "llm_fallback_route_completed",
            client_id=client.client_id,
            queue=queue,
            priority=priority,
            latency_ms=latency_ms,
            cost_usd=cost,
            model_id=f"{resolved_model}:fallback",
        )
        return RawRouteResult(
            queue=queue,
            queue_probabilities=probs,
            queue_confidence=conf,
            priority=priority,
            priority_score=_PRIORITY_TO_SCORE[priority],
            priority_confidence=conf,
            escalate=escalate,
            escalate_probability=0.85 if escalate else 0.15,
            model_id=f"{resolved_model}:fallback",
            latency_ms=latency_ms,
            estimated_cost_usd=cost,
        )
