"""Core orchestration service for routing, recall, drafting, verification, and user study."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

from complaint_router.config import Settings
from complaint_router.policy_rules import check_draft_policy_rules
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
    DraftCheckItem,
    DraftCheckResponse,
    DraftOutcome,
    DraftResponse,
    PriorityLevel,
    ReviewDecisionRequest,
    RouteDecision,
    SendDraftRequest,
    SendDraftResponse,
    StudyBlindedExportRow,
    StudyItemOut,
    StudySessionCreate,
    StudySessionStatus,
    StudySubmitRequest,
    TicketCreate,
    TicketDetail,
    TicketStatus,
)
from complaint_router.taxonomy import ClientConfig, TaxonomyRegistry

_PRIORITY_RANK: dict[PriorityLevel, int] = {
    "critical": 0,
    "high": 1,
    "medium": 2,
    "low": 3,
}

_CHECK_LABELS: dict[str, str] = {
    "addresses_issue": "Addresses customer's actual issue",
    "policy_compliant": "Offers only actions the policy allows",
    "asks_missing_info": "Asks for missing information",
    "appropriate_tone": "Appropriate, empathetic tone",
}


class UnknownClientError(KeyError):
    """Raised when a ticket references an unconfigured client_id."""


class TicketNotFoundError(KeyError):
    """Raised when a requested ticket_id does not exist."""


class StaleDraftHashError(ValueError):
    """Raised when /send receives a draft whose hash does not match the latest check."""


class InvalidQueueError(ValueError):
    """Raised when a review override specifies a queue outside the client's taxonomy."""


class StudySessionNotFoundError(KeyError):
    """Raised when a requested study session does not exist."""


@dataclass
class _StudyRecord:
    item_index: int
    ticket_id: str
    condition: Literal["copilot", "manual"]
    blind_id: str
    reply_text: str | None = None
    handling_time_ms: int | None = None
    submitted_at: datetime | None = None


@dataclass
class _StudySession:
    session_id: str
    participant_id: str
    client_id: str
    order: Literal["copilot_first", "manual_first"]
    items: list[_StudyRecord] = field(default_factory=list)


class RouterCopilotService:
    """Orchestrates all 4 AI touchpoints plus human-in-the-loop controls."""

    def __init__(
        self,
        settings: Settings,
        registry: TaxonomyRegistry,
        decision_model: DecisionModel,
        draft_llm: DraftLLM,
        retriever: CaseRetriever,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.decision_model = decision_model
        self.draft_llm = draft_llm
        self.retriever = retriever
        self.logger = logger or configure_safe_logger(level=settings.log_level)

        self._tickets: dict[str, TicketDetail] = {}
        self._route_cache: dict[str, RouteDecision] = {}
        self._audit_log: list[AuditRecord] = []
        self._study_sessions: dict[str, _StudySession] = {}
        self._study_counter = 0

    def _now(self) -> datetime:
        return datetime.now(UTC)

    def _get_client(self, client_id: str) -> ClientConfig:
        try:
            return self.registry.get(client_id)
        except KeyError as exc:
            raise UnknownClientError(str(exc)) from exc

    def _ensure_live_ready(self) -> None:
        if self.settings.provider_mode == "live" and not self.settings.has_live_api_key:
            raise ProviderUnavailableError(
                "OPENROUTER_API_KEY is not configured while PROVIDER_MODE=live"
            )

    def _append_audit(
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
            timestamp=self._now(),
        )
        self._audit_log.append(record)
        return record

    def create_ticket(self, payload: TicketCreate) -> TicketDetail:
        """Route an inbound complaint, retrieve top-3 similar cases, and persist audit record."""
        self._ensure_live_ready()
        client = self._get_client(payload.client_id)

        norm_key = hash_text(
            f"{client.client_id}:{client.taxonomy_version}:{self.settings.prompt_version}:"
            f"{normalize_cache_text(payload.subject, payload.message)}"
        )

        cached = self._route_cache.get(norm_key)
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
            self._route_cache[norm_key] = routing

        similar_cases = self.retriever.retrieve(
            payload.subject,
            payload.message,
            client_id=client.client_id,
            top_k=3,
        )

        now = self._now()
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
        self._tickets[ticket_id] = detail
        self._append_audit(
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
        """Validate all client IDs upfront (all-or-nothing) and route tickets in order."""
        self._ensure_live_ready()
        for item in payloads:
            self._get_client(item.client_id)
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
        items = list(self._tickets.values())
        if client_id is not None:
            items = [t for t in items if t.client_id == client_id]
        if queue is not None:
            items = [t for t in items if t.routing.queue == queue]
        if status is not None:
            items = [t for t in items if t.status == status]
        if needs_review is not None:
            items = [t for t in items if t.routing.needs_review == needs_review]
        items.sort(key=lambda t: (_PRIORITY_RANK[t.routing.priority], t.created_at))
        return items

    def get_ticket(self, ticket_id: str) -> TicketDetail:
        if ticket_id not in self._tickets:
            raise TicketNotFoundError(f"Ticket '{ticket_id}' not found")
        return self._tickets[ticket_id]

    def generate_draft(self, ticket_id: str) -> DraftResponse:
        """Generate (or regenerate) a grounded draft and run initial verification checks."""
        self._ensure_live_ready()
        ticket = self.get_ticket(ticket_id)
        client = self._get_client(ticket.client_id)

        raw_draft = self.draft_llm.generate_draft(
            subject=ticket.subject,
            message=ticket.message,
            similar_cases=ticket.similar_cases,
            client=client,
        )
        check_result = self.check_draft(ticket_id, raw_draft.draft_text)

        now = self._now()
        updated = self.get_ticket(ticket_id).model_copy(
            update={
                "initial_draft_text": raw_draft.draft_text,
                "latest_draft_text": raw_draft.draft_text,
                "updated_at": now,
            }
        )
        self._tickets[ticket_id] = updated

        self._append_audit(
            ticket_id=ticket_id,
            client_id=client.client_id,
            event_type="drafted",
            queue=updated.routing.queue,
            priority=updated.routing.priority,
            needs_review=updated.routing.needs_review,
            draft_hash=check_result.draft_hash,
            model_id=raw_draft.model_id,
        )
        log_safe_event(
            self.logger,
            "draft_generated",
            ticket_id=ticket_id,
            client_id=client.client_id,
            draft_hash=check_result.draft_hash[:12],
            checks_passed=check_result.all_passed,
            model_id=raw_draft.model_id,
            prompt_version=self.settings.prompt_version,
        )
        return DraftResponse(
            ticket_id=ticket_id,
            draft_text=raw_draft.draft_text,
            draft_hash=check_result.draft_hash,
            similar_cases=updated.similar_cases,
            check_result=check_result,
            model_id=raw_draft.model_id,
            prompt_version=self.settings.prompt_version,
            generated_at=now,
        )

    def check_draft(self, ticket_id: str, draft_text: str) -> DraftCheckResponse:
        """Run independent Jev 4-check verification + deterministic Python policy guard."""
        self._ensure_live_ready()
        ticket = self.get_ticket(ticket_id)
        client = self._get_client(ticket.client_id)

        jev_out = self.decision_model.check_draft(
            subject=ticket.subject,
            message=ticket.message,
            draft_text=draft_text,
            client=client,
        )
        policy_res = check_draft_policy_rules(draft_text, client.policy_bounds)

        checks: list[DraftCheckItem] = []
        threshold = client.draft_check_threshold
        for check_id, label in _CHECK_LABELS.items():
            prob = float(jev_out.probabilities.get(check_id, 0.0))
            checks.append(
                DraftCheckItem(
                    check_id=check_id,
                    label=label,
                    passed=prob >= threshold,
                    probability=prob,
                    threshold=threshold,
                    source="jev",
                )
            )

        policy_detail = (
            "All numeric refund caps, deadlines, and promise rules satisfied."
            if policy_res.passed
            else "; ".join(v.message for v in policy_res.violations)
        )
        checks.append(
            DraftCheckItem(
                check_id="policy_numeric_guard",
                label="Refund amounts, deadlines & promises valid (code guard)",
                passed=policy_res.passed,
                probability=1.0 if policy_res.passed else 0.0,
                threshold=1.0,
                source="policy_code",
                detail=policy_detail,
            )
        )

        draft_hash = hash_text(draft_text)
        all_passed = all(c.passed for c in checks)
        # Send is enabled once checks match the current text and deterministic policy guard passes
        can_send = policy_res.passed
        now = self._now()
        response = DraftCheckResponse(
            ticket_id=ticket_id,
            draft_hash=draft_hash,
            all_passed=all_passed,
            can_send=can_send,
            checks=checks,
            policy_violations=policy_res.violations,
            checked_at=now,
            model_id=jev_out.model_id,
            prompt_version=self.settings.prompt_version,
            latency_ms=jev_out.latency_ms,
            estimated_cost_usd=jev_out.estimated_cost_usd,
        )

        self._tickets[ticket_id] = ticket.model_copy(
            update={
                "latest_draft_text": draft_text,
                "last_checked_hash": draft_hash,
                "last_check_result": response,
                "updated_at": now,
            }
        )
        self._append_audit(
            ticket_id=ticket_id,
            client_id=client.client_id,
            event_type="checked",
            queue=ticket.routing.queue,
            priority=ticket.routing.priority,
            needs_review=ticket.routing.needs_review,
            draft_hash=draft_hash,
            model_id=jev_out.model_id,
        )
        log_safe_event(
            self.logger,
            "draft_checked",
            ticket_id=ticket_id,
            client_id=client.client_id,
            draft_hash=draft_hash[:12],
            checks_passed=all_passed,
            latency_ms=jev_out.latency_ms,
            cost_usd=jev_out.estimated_cost_usd,
        )
        return response

    def send_draft(self, ticket_id: str, payload: SendDraftRequest) -> SendDraftResponse:
        """Record human-approved reply after strictly enforcing fresh draft_hash match."""
        ticket = self.get_ticket(ticket_id)
        now = self._now()

        if payload.discard:
            updated = ticket.model_copy(
                update={"status": "discarded", "outcome": "discarded", "updated_at": now}
            )
            self._tickets[ticket_id] = updated
            self._append_audit(
                ticket_id=ticket_id,
                client_id=ticket.client_id,
                event_type="discarded",
                queue=ticket.routing.queue,
                priority=ticket.routing.priority,
                needs_review=ticket.routing.needs_review,
                outcome="discarded",
                draft_hash=payload.draft_hash,
                model_id=ticket.routing.model_id,
            )
            log_safe_event(
                self.logger,
                "draft_discarded",
                ticket_id=ticket_id,
                client_id=ticket.client_id,
                outcome="discarded",
            )
            return SendDraftResponse(
                ticket_id=ticket_id,
                status="discarded",
                outcome="discarded",
                draft_hash=payload.draft_hash,
                sent_at=now,
            )

        actual_hash = hash_text(payload.draft_text)
        if actual_hash != payload.draft_hash:
            raise StaleDraftHashError(
                "Submitted draft_hash does not match draft_text; re-run /check before sending."
            )
        if ticket.last_checked_hash is None or ticket.last_checked_hash != actual_hash:
            raise StaleDraftHashError(
                "Draft text was modified since the last verification check; "
                "re-run /check so badges match the final reply."
            )
        if ticket.last_check_result and not ticket.last_check_result.can_send:
            raise StaleDraftHashError(
                "Deterministic policy guard flagged violations on this draft; "
                "fix policy violations and re-run /check before sending."
            )

        outcome: DraftOutcome = (
            "sent_unchanged"
            if ticket.initial_draft_text is not None
            and payload.draft_text == ticket.initial_draft_text
            else "edited"
        )
        updated = ticket.model_copy(
            update={
                "status": "resolved",
                "latest_draft_text": payload.draft_text,
                "outcome": outcome,
                "updated_at": now,
            }
        )
        self._tickets[ticket_id] = updated
        self._append_audit(
            ticket_id=ticket_id,
            client_id=ticket.client_id,
            event_type="sent",
            queue=ticket.routing.queue,
            priority=ticket.routing.priority,
            needs_review=ticket.routing.needs_review,
            outcome=outcome,
            draft_hash=actual_hash,
            model_id=ticket.routing.model_id,
        )
        log_safe_event(
            self.logger,
            "draft_sent",
            ticket_id=ticket_id,
            client_id=ticket.client_id,
            outcome=outcome,
            draft_hash=actual_hash[:12],
        )
        return SendDraftResponse(
            ticket_id=ticket_id,
            status="resolved",
            outcome=outcome,
            draft_hash=actual_hash,
            sent_at=now,
        )

    def review_ticket(self, ticket_id: str, payload: ReviewDecisionRequest) -> TicketDetail:
        """Team-lead review/override of a low-confidence routing."""
        ticket = self.get_ticket(ticket_id)
        client = self._get_client(ticket.client_id)
        if payload.approved_queue not in client.queue_ids:
            raise InvalidQueueError(
                f"approved_queue '{payload.approved_queue}' is not in client "
                f"'{client.client_id}' taxonomy: {client.queue_ids}"
            )
        now = self._now()
        new_routing = ticket.routing.model_copy(
            update={"queue": payload.approved_queue, "needs_review": False}
        )
        updated = ticket.model_copy(
            update={"routing": new_routing, "status": "open", "updated_at": now}
        )
        self._tickets[ticket_id] = updated
        self._append_audit(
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
        return list(self._audit_log)

    # ------------------------------------------------------------ User study (/study/*)

    def start_study_session(self, payload: StudySessionCreate) -> StudySessionStatus:
        """Create a counterbalanced A/B user study session (half copilot, half manual)."""
        client = self._get_client(payload.client_id)
        self._study_counter += 1
        order: Literal["copilot_first", "manual_first"] = (
            "copilot_first" if self._study_counter % 2 == 1 else "manual_first"
        )

        # Pick existing tickets for this client (or seed minimal study tickets if none exist yet)
        pool = [t for t in self._tickets.values() if t.client_id == client.client_id]
        if len(pool) < payload.num_tickets:
            # Reuse available tickets deterministically if pool is small (stub contract)
            if not pool:
                for i in range(payload.num_tickets):
                    pool.append(
                        self.create_ticket(
                            TicketCreate(
                                customer_id=f"STUDY-{i + 1:03d}",
                                subject=f"Sample support issue #{i + 1}",
                                message=(
                                    f"I need assistance with invoice and service issue #{i + 1} "
                                    f"from last week."
                                ),
                                client_id=client.client_id,
                            )
                        )
                    )
            else:
                base = list(pool)
                while len(pool) < payload.num_tickets:
                    pool.append(base[len(pool) % len(base)])

        selected = pool[: payload.num_tickets]
        half = payload.num_tickets // 2
        conditions: list[Literal["copilot", "manual"]] = (
            ["copilot"] * half + ["manual"] * half
            if order == "copilot_first"
            else ["manual"] * half + ["copilot"] * half
        )

        session_id = f"STD-{uuid.uuid4().hex[:8].upper()}"
        records = [
            _StudyRecord(
                item_index=idx,
                ticket_id=t.ticket_id,
                condition=cond,
                blind_id=f"BLIND-{uuid.uuid4().hex[:10].upper()}",
            )
            for idx, (t, cond) in enumerate(zip(selected, conditions, strict=True))
        ]
        session = _StudySession(
            session_id=session_id,
            participant_id=payload.participant_id,
            client_id=client.client_id,
            order=order,
            items=records,
        )
        self._study_sessions[session_id] = session
        log_safe_event(
            self.logger,
            "study_session_started",
            session_id=session_id,
            client_id=client.client_id,
        )
        return StudySessionStatus(
            session_id=session_id,
            participant_id=payload.participant_id,
            order=order,
            completed_items=0,
            total_items=len(records),
            done=False,
        )

    def get_next_study_item(self, session_id: str) -> StudyItemOut | None:
        session = self._study_sessions.get(session_id)
        if session is None:
            raise StudySessionNotFoundError(f"Study session '{session_id}' not found")
        for rec in session.items:
            if rec.submitted_at is not None:
                continue
            ticket = self.get_ticket(rec.ticket_id)
            if rec.condition == "copilot":
                draft_resp = self.generate_draft(ticket.ticket_id)
                return StudyItemOut(
                    session_id=session_id,
                    item_index=rec.item_index,
                    total_items=len(session.items),
                    ticket_id=ticket.ticket_id,
                    condition="copilot",
                    subject=ticket.subject,
                    message=ticket.message,
                    queue=ticket.routing.queue,
                    priority=ticket.routing.priority,
                    similar_cases=draft_resp.similar_cases,
                    draft_text=draft_resp.draft_text,
                    draft_hash=draft_resp.draft_hash,
                    check_result=draft_resp.check_result,
                )
            return StudyItemOut(
                session_id=session_id,
                item_index=rec.item_index,
                total_items=len(session.items),
                ticket_id=ticket.ticket_id,
                condition="manual",
                subject=ticket.subject,
                message=ticket.message,
            )
        return None

    def submit_study_item(
        self,
        session_id: str,
        payload: StudySubmitRequest,
    ) -> StudySessionStatus:
        session = self._study_sessions.get(session_id)
        if session is None:
            raise StudySessionNotFoundError(f"Study session '{session_id}' not found")
        if payload.item_index >= len(session.items):
            raise IndexError(f"item_index {payload.item_index} out of range")
        rec = session.items[payload.item_index]
        rec.reply_text = payload.reply_text
        rec.handling_time_ms = payload.handling_time_ms
        rec.submitted_at = self._now()
        completed = sum(1 for r in session.items if r.submitted_at is not None)
        return StudySessionStatus(
            session_id=session_id,
            participant_id=session.participant_id,
            order=session.order,
            completed_items=completed,
            total_items=len(session.items),
            done=completed == len(session.items),
        )

    def export_blinded_study_rows(self, session_id: str) -> list[StudyBlindedExportRow]:
        """Export completed replies WITHOUT condition labels for blind two-grader scoring."""
        session = self._study_sessions.get(session_id)
        if session is None:
            raise StudySessionNotFoundError(f"Study session '{session_id}' not found")
        rows: list[StudyBlindedExportRow] = []
        for rec in sorted(session.items, key=lambda r: r.blind_id):
            if rec.reply_text is None:
                continue
            ticket = self.get_ticket(rec.ticket_id)
            rows.append(
                StudyBlindedExportRow(
                    blind_id=rec.blind_id,
                    subject=ticket.subject,
                    complaint_message=ticket.message,
                    reply_text=rec.reply_text,
                )
            )
        return rows
