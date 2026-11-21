"""Deterministic $0 offline stub providers for unit tests, CI, and local demos.

All stubs respect the exact client YAML taxonomy (no hardcoded queues), support
configurable fault injection for reliability testing, and make zero network calls.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from complaint_router.policy_rules import check_draft_policy_rules
from complaint_router.providers.base import (
    DraftCheckOutput,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RawDraftResult,
    RawRouteResult,
    ResolvedCaseRecord,
)
from complaint_router.schemas import PriorityLevel, SimilarCase
from complaint_router.taxonomy import ClientConfig

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_RUDE_RE = re.compile(
    r"\b(stupid|idiot|your\s+fault|stop\s+complaining|calm\s+down|ridiculous|shut\s+up|"
    r"not\s+our\s+problem|read\s+the\s+manual|wasting\s+our\s+time)\b",
    re.IGNORECASE,
)
_MISSING_INFO_ASK_RE = re.compile(
    r"(\?|invoice|order\s*(?:id|number|#)|account\s+email|ticket\s*(?:id|number)|"
    r"screenshot|error\s+(?:code|message)|details|confirm)",
    re.IGNORECASE,
)
_ESCALATE_RE = re.compile(
    r"\b(lawyer|legal|attorney|regulator|sue|lawsuit|cancel\s+my\s+account|"
    r"port\s+out|breach|fraud|unauthorized|third\s+time|unacceptable)\b",
    re.IGNORECASE,
)
_CRITICAL_RE = re.compile(
    r"\b(outage|offline|down|breach|security|hacked|emergency|fraud|no\s+service|cannot\s+call)\b",
    re.IGNORECASE,
)
_HIGH_RE = re.compile(
    r"\b(charged\s+twice|duplicate\s+charge|urgent|immediately|broken|crash|"
    r"refund|overcharge|failed|unable\s+to\s+access)\b",
    re.IGNORECASE,
)
_LOW_RE = re.compile(
    r"\b(brochure|pricing|hours|question|inquiry|curious|information|how\s+do\s+i)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "have",
        "your",
        "about",
        "please",
        "hello",
        "dear",
        "team",
        "support",
        "customer",
        "thank",
        "thanks",
        "regards",
        "message",
        "would",
        "could",
        "should",
        "there",
        "their",
        "been",
        "were",
        "will",
        "just",
    }
)


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


def _softmax(scores: dict[str, float], temperature: float = 0.6) -> dict[str, float]:
    max_s = max(scores.values()) if scores else 0.0
    exps = {k: math.exp((v - max_s) / max(temperature, 1e-6)) for k, v in scores.items()}
    total = sum(exps.values()) or 1.0
    return {k: round(v / total, 4) for k, v in exps.items()}


class StubDecisionModel:
    """Deterministic offline substitute for TypeSafe AI Jev (`typesafe/jev-1.14`)."""

    def __init__(
        self,
        model_id: str = "stub/jev-1.14-offline",
        fail_with: str | None = None,
        force_low_confidence: bool = False,
    ) -> None:
        self.model_id = model_id
        self.fail_with = fail_with
        self.force_low_confidence = force_low_confidence
        self.route_call_count = 0
        self.check_call_count = 0

    def _maybe_raise(self) -> None:
        if self.fail_with == "timeout":
            raise ProviderTimeoutError("Stub Jev simulated timeout")
        if self.fail_with == "rate_limit":
            raise ProviderRateLimitError("Stub Jev simulated HTTP 429 rate limit")
        if self.fail_with in ("503", "unavailable", "500"):
            raise ProviderUnavailableError(f"Stub Jev simulated outage ({self.fail_with})")

    def route(self, subject: str, message: str, client: ClientConfig) -> RawRouteResult:
        self.route_call_count += 1
        self._maybe_raise()

        full_text = f"{subject} {message}"
        tokens = set(_tokenize(full_text))
        lower_text = full_text.lower()

        raw_scores: dict[str, float] = {}
        for q in client.queues:
            kw_hits = sum(1.0 for kw in q.keywords if kw.lower() in lower_text)
            desc_tokens = set(_tokenize(f"{q.id.replace('_', ' ')} {q.label} {q.description}"))
            overlap = len(tokens & desc_tokens)
            raw_scores[q.id] = 2.0 * kw_hits + 0.5 * overlap

        max_raw = max(raw_scores.values()) if raw_scores else 0.0
        if self.force_low_confidence or max_raw == 0.0:
            # Uniform-ish low-confidence distribution so confidence gate triggers review
            n = len(client.queues)
            probs = {q.id: round(1.0 / n, 4) for q in client.queues}
            best_queue = client.queues[0].id
            confidence = round(min(0.45, 1.0 / n + 0.10), 4)
        else:
            probs = _softmax(raw_scores, temperature=0.75)
            best_queue = max(probs, key=lambda k: probs[k])
            confidence = float(probs[best_queue])

        # Priority scoring
        if _CRITICAL_RE.search(full_text):
            priority: PriorityLevel = "critical"
            priority_score = 2.8
            priority_conf = 0.88
        elif _HIGH_RE.search(full_text):
            priority = "high"
            priority_score = 2.1
            priority_conf = 0.84
        elif _LOW_RE.search(full_text):
            priority = "low"
            priority_score = 0.4
            priority_conf = 0.82
        else:
            priority = "medium"
            priority_score = 1.2
            priority_conf = 0.78

        escalate_prob = 0.91 if _ESCALATE_RE.search(full_text) else 0.12
        return RawRouteResult(
            queue=best_queue,
            queue_probabilities=probs,
            queue_confidence=confidence,
            priority=priority,
            priority_score=priority_score,
            priority_confidence=priority_conf,
            escalate=escalate_prob >= 0.5,
            escalate_probability=escalate_prob,
            model_id=self.model_id,
            latency_ms=1.5,
            estimated_cost_usd=0.0,
        )

    def check_draft(
        self,
        subject: str,
        message: str,
        draft_text: str,
        client: ClientConfig,
    ) -> DraftCheckOutput:
        self.check_call_count += 1
        self._maybe_raise()

        complaint_tokens = set(_tokenize(f"{subject} {message}"))
        draft_tokens = set(_tokenize(draft_text))
        overlap_ratio = len(complaint_tokens & draft_tokens) / max(1, min(len(complaint_tokens), 8))
        addresses_prob = round(min(0.97, max(0.18, 0.30 + 0.75 * overlap_ratio)), 4)

        policy_res = check_draft_policy_rules(draft_text, client.policy_bounds)
        policy_prob = 0.94 if policy_res.passed else 0.16

        asks_info_prob = 0.90 if _MISSING_INFO_ASK_RE.search(draft_text) else 0.35

        if _RUDE_RE.search(draft_text):
            tone_prob = 0.14
        elif len(draft_text.strip()) < 25:
            tone_prob = 0.45
        else:
            tone_prob = 0.95

        return DraftCheckOutput(
            probabilities={
                "addresses_issue": addresses_prob,
                "policy_compliant": policy_prob,
                "asks_missing_info": asks_info_prob,
                "appropriate_tone": tone_prob,
            },
            model_id=self.model_id,
            latency_ms=1.2,
            estimated_cost_usd=0.0,
        )


class StubDraftLLM:
    """Deterministic offline grounded reply generator and Jev fallback router."""

    def __init__(
        self,
        model_id: str = "stub/draft-llm-offline",
        fail_with: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.fail_with = fail_with
        self.draft_call_count = 0
        self.fallback_route_call_count = 0
        self._fallback_decider = StubDecisionModel(model_id=f"{model_id}:fallback-router")

    def _maybe_raise(self) -> None:
        if self.fail_with == "timeout":
            raise ProviderTimeoutError("Stub DraftLLM simulated timeout")
        if self.fail_with in ("503", "unavailable", "500"):
            raise ProviderUnavailableError(f"Stub DraftLLM simulated outage ({self.fail_with})")

    def generate_draft(
        self,
        subject: str,
        message: str,
        similar_cases: list[SimilarCase],
        client: ClientConfig,
    ) -> RawDraftResult:
        self.draft_call_count += 1
        self._maybe_raise()

        bounds = client.policy_bounds
        case_hint = ""
        if similar_cases:
            top = similar_cases[0]
            snippet = top.resolution.strip().split(".")[0]
            case_hint = f" Based on similar resolved cases ({top.case_id}), {snippet.lower()}."

        draft = (
            f"Hello, thank you for contacting {client.display_name} regarding "
            f'"{subject}". We are sorry for the trouble you experienced and want to resolve '
            f"this promptly.{case_hint} Under our policy, verified eligible refunds up to "
            f"{bounds.currency} {bounds.max_auto_refund_usd:.0f} are processed within "
            f"{bounds.refund_processing_max_days} business days (and eligible returns within "
            f"{bounds.return_window_days} days). Could you please confirm your order or invoice "
            f"number and account email so we can verify the details and assist right away?"
        )
        return RawDraftResult(
            draft_text=draft,
            model_id=self.model_id,
            latency_ms=2.0,
            estimated_cost_usd=0.0,
        )

    def fallback_route(
        self,
        subject: str,
        message: str,
        client: ClientConfig,
    ) -> RawRouteResult:
        self.fallback_route_call_count += 1
        self._maybe_raise()
        return self._fallback_decider.route(subject, message, client)


class StubEmbeddingModel:
    """Deterministic zero-download hash-projection embedding model for unit tests."""

    def __init__(self, dimensions: int = 384) -> None:
        self.model_id = "stub/hash-embed-384"
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dimensions
            for tok in _tokenize(text):
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "big") % self.dimensions
                sign = 1.0 if digest[2] % 2 == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class StubCaseRetriever:
    """Deterministic offline BM25 case retriever over in-memory/sample resolved cases."""

    def __init__(self, cases: list[ResolvedCaseRecord] | None = None) -> None:
        self._cases: list[ResolvedCaseRecord] = []
        self._by_client: dict[str, list[ResolvedCaseRecord]] = {}
        self._bm25_by_client: dict[str, BM25Okapi] = {}
        if cases:
            self.add_cases(cases)

    @classmethod
    def from_jsonl(cls, path: Path, default_client_id: str = "acme_support") -> StubCaseRetriever:
        import json

        records: list[ResolvedCaseRecord] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                records.append(
                    ResolvedCaseRecord(
                        case_id=str(row["case_id"]),
                        client_id=str(row.get("client_id", default_client_id)),
                        subject=str(row["subject"]),
                        body=str(row["body"]),
                        resolution=str(row["resolution"]),
                        queue=str(row["queue"]),
                        priority=str(row.get("priority", "medium")),
                        tags=list(row.get("tags", [])),
                    )
                )
        return cls(records)

    def count(self, client_id: str | None = None) -> int:
        if client_id is None:
            return len(self._cases)
        return len(self._by_client.get(client_id, []))

    def add_cases(self, cases: list[ResolvedCaseRecord]) -> None:
        touched_clients: set[str] = set()
        for case in cases:
            self._cases.append(case)
            self._by_client.setdefault(case.client_id, []).append(case)
            touched_clients.add(case.client_id)
        for cid in touched_clients:
            corpus = [_tokenize(f"{c.subject} {c.body} {c.queue}") for c in self._by_client[cid]]
            self._bm25_by_client[cid] = BM25Okapi(corpus)

    def retrieve(
        self,
        subject: str,
        message: str,
        client_id: str,
        top_k: int = 3,
    ) -> list[SimilarCase]:
        pool = self._by_client.get(client_id, [])
        if not pool:
            return []
        bm25 = self._bm25_by_client[client_id]
        query_tokens = _tokenize(f"{subject} {message}")
        scores = list(bm25.get_scores(query_tokens))
        max_score = max(scores) if scores else 0.0
        ranked = sorted(
            zip(pool, scores, strict=True),
            key=lambda pair: (-pair[1], pair[0].case_id),
        )[:top_k]

        results: list[SimilarCase] = []
        for rec, score in ranked:
            norm_sim = round(score / (max_score + 1.0), 4) if max_score > 0 else 0.1
            norm_sim = min(0.99, max(0.05, norm_sim))
            excerpt = rec.body[:220] + ("..." if len(rec.body) > 220 else "")
            results.append(
                SimilarCase(
                    case_id=rec.case_id,
                    subject=rec.subject,
                    body_excerpt=excerpt,
                    resolution=rec.resolution,
                    queue=rec.queue,
                    priority=rec.priority,
                    similarity=norm_sim,
                )
            )
        return results
