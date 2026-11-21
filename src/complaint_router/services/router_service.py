"""Routing service: caching, Jev primary routing, LLM fallback, confidence gate, and review."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from complaint_router.config import Settings
from complaint_router.privacy import (
    configure_safe_logger,
    hash_text,
    log_safe_event,
    normalize_cache_text,
)
from complaint_router.providers.base import (
    CaseRetriever,
    DecisionModel,
    DraftLLM,
    ProviderError,
    ProviderUnavailableError,
)
from complaint_router.schemas import (
    AuditRecord,
    DraftOutcome,
    PriorityLevel,
    ReviewDecisionRequest,
    RouteDecision,
    TicketCreate,
    TicketDetail,
    TicketStatus,
)
from complaint_router.taxonomy import ClientConfig, TaxonomyRegistry

PRIORITY_RANK: dict[PriorityLevel, int] = {
    "critical": 0,
    "high": 1,
    "medium": 2,
    "low": 3,
}


class UnknownClientError(KeyError):
    """Raised when a ticket references an unconfigured client_id."""


class TicketNotFoundError(KeyError):
    """Raised when a requested ticket_id does not exist."""


class InvalidQueueError(ValueError):
    """Raised when a review override specifies a queue outside the client's taxonomy."""


class RouterService:
    """Owns complaint routing, caching, confidence gating, review overrides, and audit logs."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: TaxonomyRegistry,
        decision_model: DecisionModel,
        draft_llm: DraftLLM,
        retriever: CaseRetriever,
        persistence: Any | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.decision_model = decision_model
        self.draft_llm = draft_llm
        self.retriever = retriever
        self.persistence = persistence
        self.logger = logger or configure_safe_logger(level=settings.log_level)

        self.tickets: dict[str, TicketDetail] = {}
        self.route_cache: dict[str, RouteDecision] = {}
        self.audit_log: list[AuditRecord] = []

        if self.persistence is not None and hasattr(self.persistence, "load_tickets"):
            self.tickets.update(self.persistence.load_tickets())
        if self.persistence is not None and hasattr(self.persistence, "load_audit_records"):
            self.audit_log.extend(self.persistence.load_audit_records())

    @staticmethod
    def now() -> datetime:
        return datetime.now(UTC)

    def get_client(self, client_id: str) -> ClientConfig:
        try:
            return self.registry.get(client_id)
        except KeyError as exc:
            raise UnknownClientError(str(exc)) from exc

    def ensure_live_ready(self) -> None:
        if self.settings.provider_mode == "live" and not self.settings.has_live_api_key:
            raise ProviderUnavailableError(
                "OPENROUTER_API_KEY is not configured while PROVIDER_MODE=live"
            )

    def save_ticket(self, ticket: TicketDetail) -> None:
        self.tickets[ticket.ticket_id] = ticket
        if self.persistence is not None and hasattr(self.persistence, "save_ticket"):
            self.persistence.save_ticket(ticket)

    def append_audit(
        self,
        *,
        ticket_id: str,
        client_id: str,
        event_type: Literal["routed", "reviewed", "drafted", "checked", "sent", "discarded"],
        queue: str,
        priority: PriorityLevel,
        needs_review: bool,
        model_id: str,
        outcome: DraftOutcome | None = None,
        draft_hash: str | None = None,
    ) -> AuditRecord:
        record = AuditRecord(
            event_id=f"aud-{uuid.uuid4().hex[:12]}",
            ticket_id=ticket_id,
            client_id=client_id,
            event_type=event_type,
            queue=queue,
            priority=priority,
            needs_review=needs_review,
            outcome=outcome,
            draft_hash=draft_hash,
            model_id=model_id,
            prompt_version=self.settings.prompt_version,
            timestamp=self.now(),
        )
        self.audit_log.append(record)
        if self.persistence is not None and hasattr(self.persistence, "append_audit"):
            self.persistence.append_audit(record)
        return record

    def create_ticket(self, payload: TicketCreate) -> TicketDetail:
        """Route a single complaint with caching, fallback, recall, and PII-free audit."""
        self.ensure_live_ready()
        client = self.get_client(payload.client_id)

        norm_key = hash_text(
            f"{client.client_id}:{client.taxonomy_version}:{self.settings.prompt_version}:"
            f"{normalize_cache_text(payload.subject, payload.message)}"
        )

        cached = self.route_cache.get(norm_key)
        if cached is not None:
            routing = cached.model_copy(
                update={"cache_hit": True, "latency_ms": 0.1, "estimated_cost_usd": 0.0}
            )
        else:
            fallback_used = False
            try:
                raw = self.decision_model.route(payload.subject, payload.message, client)
            except ProviderError as err:
                log_safe_event(
                    self.logger,
                    "primary_router_failed_attempting_fallback",
                    client_id=client.client_id,
                    error_type=type(err).__name__,
                )
                raw = self.draft_llm.fallback_route(payload.subject, payload.message, client)
                fallback_used = True

            if raw.queue not in client.queue_ids:
                raise ProviderUnavailableError(
                    f"Model returned queue '{raw.queue}' outside configured taxonomy "
                    f"{client.queue_ids}"
                )

            needs_review = raw.queue_confidence < client.confidence_threshold
            routing = RouteDecision(
                queue=raw.queue,
                queue_probabilities=raw.queue_probabilities,
                queue_confidence=raw.queue_confidence,
                priority=raw.priority,
                priority_score=raw.priority_score,
                priority_confidence=raw.priority_confidence,
                escalate=raw.escalate,
                escalate_probability=raw.escalate_probability,
                needs_review=needs_review,
                threshold_used=client.confidence_threshold,
                model_id=raw.model_id,
                prompt_version=self.settings.prompt_version,
                latency_ms=raw.latency_ms,
                estimated_cost_usd=raw.estimated_cost_usd,
                cache_hit=False,
                fallback_used=fallback_used,
            )
            self.route_cache[norm_key] = routing

        similar_cases = self.retriever.retrieve(
            payload.subject,
            payload.message,
            client_id=client.client_id,
            top_k=3,
        )

        now = self.now()
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        status: TicketStatus = "needs_review" if routing.needs_review else "open"
        detail = TicketDetail(
            ticket_id=ticket_id,
            client_id=client.client_id,
            subject=payload.subject,
            message=payload.message,
            status=status,
            routing=routing,
            similar_cases=similar_cases,
            created_at=now,
            updated_at=now,
        )
        self.save_ticket(detail)
        self.append_audit(
            ticket_id=ticket_id,
            client_id=client.client_id,
            event_type="routed",
            queue=routing.queue,
            priority=routing.priority,
            needs_review=routing.needs_review,
            model_id=routing.model_id,
        )
        log_safe_event(
            self.logger,
            "ticket_routed",
            ticket_id=ticket_id,
            client_id=client.client_id,
            queue=routing.queue,
            priority=routing.priority,
            needs_review=routing.needs_review,
            cache_hit=routing.cache_hit,
            latency_ms=routing.latency_ms,
            cost_usd=routing.estimated_cost_usd,
            cases_found=len(similar_cases),
            model_id=routing.model_id,
            prompt_version=self.settings.prompt_version,
        )
        return detail

    def create_tickets_batch(self, payloads: list[TicketCreate]) -> list[TicketDetail]:
        """Validate every item's client_id upfront (all-or-nothing) and route in order."""
        self.ensure_live_ready()
        for item in payloads:
            self.get_client(item.client_id)
        results = [self.create_ticket(item) for item in payloads]
        log_safe_event(self.logger, "tickets_batch_routed", batch_size=len(results))
        return results

    def list_tickets(
        self,
        *,
        client_id: str | None = None,
        queue: str | None = None,
        status: TicketStatus | None = None,
        needs_review: bool | None = None,
    ) -> list[TicketDetail]:
        items = list(self.tickets.values())
        if client_id is not None:
            items = [t for t in items if t.client_id == client_id]
        if queue is not None:
            items = [t for t in items if t.routing.queue == queue]
        if status is not None:
            items = [t for t in items if t.status == status]
        if needs_review is not None:
            items = [t for t in items if t.routing.needs_review == needs_review]
        items.sort(key=lambda t: (PRIORITY_RANK[t.routing.priority], t.created_at))
        return items

    def get_ticket(self, ticket_id: str) -> TicketDetail:
        if ticket_id not in self.tickets:
            raise TicketNotFoundError(f"Ticket '{ticket_id}' not found")
        return self.tickets[ticket_id]

    def review_ticket(self, ticket_id: str, payload: ReviewDecisionRequest) -> TicketDetail:
        """Team-lead review/override of a low-confidence routing."""
        ticket = self.get_ticket(ticket_id)
        client = self.get_client(ticket.client_id)
        if payload.approved_queue not in client.queue_ids:
            raise InvalidQueueError(
                f"approved_queue '{payload.approved_queue}' is not in client "
                f"'{client.client_id}' taxonomy: {client.queue_ids}"
            )
        now = self.now()
        new_routing = ticket.routing.model_copy(
            update={"queue": payload.approved_queue, "needs_review": False}
        )
        updated = ticket.model_copy(
            update={"routing": new_routing, "status": "open", "updated_at": now}
        )
        self.save_ticket(updated)
        self.append_audit(
            ticket_id=ticket_id,
            client_id=client.client_id,
            event_type="reviewed",
            queue=payload.approved_queue,
            priority=updated.routing.priority,
            needs_review=False,
            model_id=updated.routing.model_id,
        )
        log_safe_event(
            self.logger,
            "routing_reviewed",
            ticket_id=ticket_id,
            client_id=client.client_id,
            approved_queue=payload.approved_queue,
            reviewer_id=payload.reviewer_id,
        )
        return updated

    def list_audit_records(self) -> list[AuditRecord]:
        return list(self.audit_log)
