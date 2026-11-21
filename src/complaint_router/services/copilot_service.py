"""Copilot service: grounded drafting, independent Jev+code checks, send guard, and /study."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from complaint_router.policy_rules import check_draft_policy_rules
from complaint_router.privacy import hash_text, log_safe_event
from complaint_router.schemas import (
    DraftCheckItem,
    DraftCheckResponse,
    DraftOutcome,
    DraftResponse,
    SendDraftRequest,
    SendDraftResponse,
    StudyBlindedExportRow,
    StudyItemOut,
    StudySessionCreate,
    StudySessionStatus,
    StudySubmitRequest,
    TicketCreate,
)
from complaint_router.services.router_service import RouterService

_CHECK_LABELS: dict[str, str] = {
    "addresses_issue": "Addresses customer's actual issue",
    "policy_compliant": "Offers only actions the policy allows",
    "asks_missing_info": "Asks for missing information",
    "appropriate_tone": "Appropriate, empathetic tone",
}


class StaleDraftHashError(ValueError):
    """Raised when /send receives a draft whose hash does not match the latest check."""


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


class CopilotService:
    """Owns draft generation, independent verification checks, stale-hash send, and user study."""

    def __init__(self, router_service: RouterService) -> None:
        self.router = router_service
        self._study_sessions: dict[str, _StudySession] = {}
        self._study_counter = 0

    def generate_draft(self, ticket_id: str) -> DraftResponse:
        """Generate (or regenerate) a grounded draft and run initial verification checks."""
        self.router.ensure_live_ready()
        ticket = self.router.get_ticket(ticket_id)
        client = self.router.get_client(ticket.client_id)

        raw_draft = self.router.draft_llm.generate_draft(
            subject=ticket.subject,
            message=ticket.message,
            similar_cases=ticket.similar_cases,
            client=client,
        )
        check_result = self.check_draft(ticket_id, raw_draft.draft_text)

        now = self.router.now()
        updated = self.router.get_ticket(ticket_id).model_copy(
            update={
                "initial_draft_text": raw_draft.draft_text,
                "latest_draft_text": raw_draft.draft_text,
                "updated_at": now,
            }
        )
        self.router.save_ticket(updated)

        self.router.append_audit(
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
            self.router.logger,
            "draft_generated",
            ticket_id=ticket_id,
            client_id=client.client_id,
            draft_hash=check_result.draft_hash[:12],
            checks_passed=check_result.all_passed,
            model_id=raw_draft.model_id,
            prompt_version=self.router.settings.prompt_version,
        )
        return DraftResponse(
            ticket_id=ticket_id,
            draft_text=raw_draft.draft_text,
            draft_hash=check_result.draft_hash,
            similar_cases=updated.similar_cases,
            check_result=check_result,
            model_id=raw_draft.model_id,
            prompt_version=self.router.settings.prompt_version,
            generated_at=now,
        )

    def check_draft(self, ticket_id: str, draft_text: str) -> DraftCheckResponse:
        """Run independent Jev 4-check verification + deterministic Python policy guard."""
        self.router.ensure_live_ready()
        ticket = self.router.get_ticket(ticket_id)
        client = self.router.get_client(ticket.client_id)

        jev_out = self.router.decision_model.check_draft(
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
        can_send = policy_res.passed
        now = self.router.now()
        response = DraftCheckResponse(
            ticket_id=ticket_id,
            draft_hash=draft_hash,
            all_passed=all_passed,
            can_send=can_send,
            checks=checks,
            policy_violations=policy_res.violations,
            checked_at=now,
            model_id=jev_out.model_id,
            prompt_version=self.router.settings.prompt_version,
            latency_ms=jev_out.latency_ms,
            estimated_cost_usd=jev_out.estimated_cost_usd,
        )

        updated = ticket.model_copy(
            update={
                "latest_draft_text": draft_text,
                "last_checked_hash": draft_hash,
                "last_check_result": response,
                "updated_at": now,
            }
        )
        self.router.save_ticket(updated)
        if self.router.persistence is not None and hasattr(
            self.router.persistence, "record_draft_version"
        ):
            self.router.persistence.record_draft_version(ticket_id, draft_text, response)

        self.router.append_audit(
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
            self.router.logger,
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
        ticket = self.router.get_ticket(ticket_id)
        now = self.router.now()

        if payload.discard:
            updated = ticket.model_copy(
                update={"status": "discarded", "outcome": "discarded", "updated_at": now}
            )
            self.router.save_ticket(updated)
            self.router.append_audit(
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
                self.router.logger,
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
        self.router.save_ticket(updated)
        self.router.append_audit(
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
            self.router.logger,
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

    # ------------------------------------------------------------ User study (/study/*)

    def start_study_session(self, payload: StudySessionCreate) -> StudySessionStatus:
        """Create a counterbalanced A/B user study session (half copilot, half manual)."""
        client = self.router.get_client(payload.client_id)
        self._study_counter += 1
        order: Literal["copilot_first", "manual_first"] = (
            "copilot_first" if self._study_counter % 2 == 1 else "manual_first"
        )

        pool = [t for t in self.router.tickets.values() if t.client_id == client.client_id]
        if len(pool) < payload.num_tickets:
            if not pool:
                for i in range(payload.num_tickets):
                    pool.append(
                        self.router.create_ticket(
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
        self._study_sessions[session_id] = _StudySession(
            session_id=session_id,
            participant_id=payload.participant_id,
            client_id=client.client_id,
            order=order,
            items=records,
        )
        log_safe_event(
            self.router.logger,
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
            ticket = self.router.get_ticket(rec.ticket_id)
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
        rec.submitted_at = self.router.now()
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
            ticket = self.router.get_ticket(rec.ticket_id)
            rows.append(
                StudyBlindedExportRow(
                    blind_id=rec.blind_id,
                    subject=ticket.subject,
                    complaint_message=ticket.message,
                    reply_text=rec.reply_text,
                )
            )
        return rows
