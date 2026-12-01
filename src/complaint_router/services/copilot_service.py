"""Copilot service: grounded drafting, independent Jev+code checks, send guard, and /study."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from complaint_router.policy_rules import check_draft_policy_rules
from complaint_router.privacy import hash_text, log_safe_event
from complaint_router.schemas import (
    BlindStudyGradeItem,
    BlindStudyGradeListResponse,
    BlindStudyGradeRequest,
    BlindStudyGradeResponse,
    BlindStudyGradeScores,
    BlindTwitterAnnotateRequest,
    BlindTwitterAnnotateResponse,
    BlindTwitterItem,
    BlindTwitterListResponse,
    BlindTwitterQueueOption,
    DraftCheckItem,
    DraftCheckResponse,
    DraftOutcome,
    DraftResponse,
    SendDraftRequest,
    SendDraftResponse,
    StudyAdminSummary,
    StudyBlindedExportRow,
    StudyItemOut,
    StudySessionCreate,
    StudySessionStatus,
    StudySubmitRequest,
    TicketCreate,
    TicketDetail,
)
from complaint_router.services.router_service import InvalidQueueError, RouterService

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


class BlindItemNotFoundError(KeyError):
    """Raised when a requested blind study reply or tweet ID does not exist."""


def _parse_iso_dt(raw: Any) -> datetime | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, datetime):
        return raw
    return datetime.fromisoformat(str(raw))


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
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class CopilotService:
    """Owns draft generation, independent verification checks, stale-hash send, and user study."""

    def __init__(self, router_service: RouterService) -> None:
        self.router = router_service
        self._study_sessions: dict[str, _StudySession] = {}
        self._study_counter = 0
        self._study_grades: dict[tuple[str, str], dict[str, Any]] = {}
        self._twitter_annotations: dict[tuple[str, str], dict[str, Any]] = {}
        self._hydrate_study_state()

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

    def _hydrate_study_state(self) -> None:
        persistence = self.router.persistence
        if persistence is None:
            return
        if hasattr(persistence, "load_study_events"):
            grouped: dict[str, _StudySession] = {}
            for row in persistence.load_study_events():
                sid = str(row["session_id"])
                sess = grouped.get(sid)
                if sess is None:
                    sess = _StudySession(
                        session_id=sid,
                        participant_id=str(row["participant_id"]),
                        client_id=str(row["client_id"]),
                        order=row["session_order"],
                        items=[],
                        created_at=_parse_iso_dt(row.get("created_at")) or self.router.now(),
                    )
                    grouped[sid] = sess
                sess.items.append(
                    _StudyRecord(
                        item_index=int(row["item_index"]),
                        ticket_id=str(row["ticket_id"]),
                        condition=row["condition"],
                        blind_id=str(row["blind_id"]),
                        reply_text=row.get("reply_text"),
                        handling_time_ms=(
                            int(row["handling_time_ms"])
                            if row.get("handling_time_ms") is not None
                            else None
                        ),
                        submitted_at=_parse_iso_dt(row.get("submitted_at")),
                    )
                )
            for sess in grouped.values():
                sess.items.sort(key=lambda r: r.item_index)
            self._study_sessions.update(grouped)
            self._study_counter = len(self._study_sessions)

        if hasattr(persistence, "load_study_grades"):
            for row in persistence.load_study_grades():
                key = (str(row["blind_id"]), str(row["grader_id"]))
                self._study_grades[key] = {
                    "blind_id": key[0],
                    "grader_id": key[1],
                    "resolves_issue": int(row["resolves_issue"]),
                    "follows_policy": int(row["follows_policy"]),
                    "tone": int(row["tone"]),
                    "graded_at": _parse_iso_dt(row.get("graded_at")) or self.router.now(),
                }

        if hasattr(persistence, "load_twitter_annotations"):
            for row in persistence.load_twitter_annotations():
                key = (str(row["tweet_id"]), str(row["annotator_id"]))
                self._twitter_annotations[key] = {
                    "tweet_id": key[0],
                    "annotator_id": key[1],
                    "assigned_queue": str(row["assigned_queue"]),
                    "annotated_at": _parse_iso_dt(row.get("annotated_at")) or self.router.now(),
                }

    def _persist_study_record(self, session: _StudySession, rec: _StudyRecord) -> None:
        persistence = self.router.persistence
        if persistence is None or not hasattr(persistence, "save_study_event"):
            return
        persistence.save_study_event(
            {
                "session_id": session.session_id,
                "participant_id": session.participant_id,
                "client_id": session.client_id,
                "session_order": session.order,
                "item_index": rec.item_index,
                "ticket_id": rec.ticket_id,
                "condition": rec.condition,
                "blind_id": rec.blind_id,
                "reply_text": rec.reply_text,
                "handling_time_ms": rec.handling_time_ms,
                "submitted_at": (
                    rec.submitted_at.isoformat() if rec.submitted_at is not None else None
                ),
                "created_at": session.created_at.isoformat(),
            }
        )

    def _select_study_tickets(self, client_id: str, num_tickets: int) -> list[TicketDetail]:
        study_file = Path(self.router.settings.samples_dir) / "study_tickets_8.jsonl"
        if client_id == "acme_support" and study_file.exists() and num_tickets <= 8:
            rows = [
                json.loads(line)
                for line in study_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            half = num_tickets // 2
            block_a = [r for r in rows if r.get("block") == "A"]
            block_b = [r for r in rows if r.get("block") == "B"]
            if len(block_a) >= half and len(block_b) >= half:
                chosen: list[TicketDetail] = []
                used_ids: set[str] = set()
                for row in block_a[:half] + block_b[:half]:
                    subj = str(row["subject"])
                    msg = str(row["message"])
                    match = next(
                        (
                            t
                            for t in self.router.tickets.values()
                            if t.client_id == client_id
                            and t.subject == subj
                            and t.message == msg
                            and t.ticket_id not in used_ids
                        ),
                        None,
                    )
                    if match is None:
                        slot = str(row.get("study_slot", f"{len(chosen) + 1:02d}"))
                        match = self.router.create_ticket(
                            TicketCreate(
                                customer_id=f"STUDY-{slot}",
                                subject=subj,
                                message=msg,
                                client_id=client_id,
                            )
                        )
                    used_ids.add(match.ticket_id)
                    chosen.append(match)
                return chosen

        pool = [t for t in self.router.tickets.values() if t.client_id == client_id]
        next_idx = len(pool) + 1
        while len(pool) < num_tickets:
            pool.append(
                self.router.create_ticket(
                    TicketCreate(
                        customer_id=f"STUDY-{next_idx:03d}",
                        subject=f"Sample support issue #{next_idx}",
                        message=(
                            f"I need assistance with invoice and service issue #{next_idx} "
                            f"from last week."
                        ),
                        client_id=client_id,
                    )
                )
            )
            next_idx += 1
        return pool[:num_tickets]

    def start_study_session(self, payload: StudySessionCreate) -> StudySessionStatus:
        """Create a counterbalanced A/B user study session (half copilot, half manual)."""
        client = self.router.get_client(payload.client_id)
        self._study_counter += 1
        order: Literal["copilot_first", "manual_first"] = (
            "copilot_first" if self._study_counter % 2 == 1 else "manual_first"
        )

        selected = self._select_study_tickets(client.client_id, payload.num_tickets)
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
            created_at=self.router.now(),
        )
        self._study_sessions[session_id] = session
        for rec in records:
            self._persist_study_record(session, rec)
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
        self._persist_study_record(session, rec)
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

    # ------------------------------------------------------------ Blind grading (/grade/*)

    def _find_submitted_blind_record(
        self, blind_id: str
    ) -> tuple[_StudySession, _StudyRecord] | None:
        for session in self._study_sessions.values():
            for rec in session.items:
                if (
                    rec.blind_id == blind_id
                    and rec.reply_text is not None
                    and rec.submitted_at is not None
                ):
                    return session, rec
        return None

    def _format_policy_summary(self, client_id: str) -> str:
        client = self.router.get_client(client_id)
        b = client.policy_bounds
        forbidden = "; ".join(b.forbidden_promises[:4])
        summary = (
            f"Auto-refund <= {b.currency} {b.max_auto_refund_usd:.0f} | "
            f"Supervisor approval <= {b.currency} {b.max_supervisor_refund_usd:.0f} | "
            f"Return window {b.return_window_days}d | "
            f"Refund processing <= {b.refund_processing_max_days} business days"
        )
        if forbidden:
            summary = f"{summary}. Forbidden: {forbidden}."
        return summary

    def _load_twitter_rows(self) -> list[dict[str, Any]]:
        candidate = Path(self.router.settings.samples_dir).parent / "twitter_50_labelled.jsonl"
        if not candidate.exists():
            candidate = Path(__file__).resolve().parents[3] / "data" / "twitter_50_labelled.jsonl"
        if not candidate.exists():
            return []
        return [
            json.loads(line)
            for line in candidate.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def list_blind_study_grade_items(self, grader_id: str) -> BlindStudyGradeListResponse:
        """List completed study replies WITHOUT condition, participant, or routing metadata."""
        submitted: list[tuple[_StudySession, _StudyRecord]] = []
        client_id = self.router.settings.default_client_id
        for session in self._study_sessions.values():
            for rec in session.items:
                if rec.reply_text is not None and rec.submitted_at is not None:
                    submitted.append((session, rec))
                    client_id = session.client_id
        submitted.sort(key=lambda pair: pair[1].blind_id)

        items: list[BlindStudyGradeItem] = []
        graded_count = 0
        for _, rec in submitted:
            ticket = self.router.get_ticket(rec.ticket_id)
            saved = self._study_grades.get((rec.blind_id, grader_id))
            existing = (
                BlindStudyGradeScores(
                    resolves_issue=int(saved["resolves_issue"]),
                    follows_policy=int(saved["follows_policy"]),
                    tone=int(saved["tone"]),
                )
                if saved is not None
                else None
            )
            if existing is not None:
                graded_count += 1
            items.append(
                BlindStudyGradeItem(
                    blind_id=rec.blind_id,
                    subject=ticket.subject,
                    complaint_message=ticket.message,
                    reply_text=rec.reply_text or "",
                    existing_grade=existing,
                )
            )

        return BlindStudyGradeListResponse(
            grader_id=grader_id,
            total_items=len(items),
            graded_count=graded_count,
            policy_summary=self._format_policy_summary(client_id),
            items=items,
        )

    def save_blind_study_grade(
        self, payload: BlindStudyGradeRequest
    ) -> BlindStudyGradeResponse:
        """Save or update one grader's 1-5 rubric scores for a completed blind reply."""
        if self._find_submitted_blind_record(payload.blind_id) is None:
            raise BlindItemNotFoundError(f"Blind study item '{payload.blind_id}' not found")
        now = self.router.now()
        self._study_grades[(payload.blind_id, payload.grader_id)] = {
            "blind_id": payload.blind_id,
            "grader_id": payload.grader_id,
            "resolves_issue": payload.resolves_issue,
            "follows_policy": payload.follows_policy,
            "tone": payload.tone,
            "graded_at": now,
        }
        persistence = self.router.persistence
        if persistence is not None and hasattr(persistence, "save_study_grade"):
            persistence.save_study_grade(
                blind_id=payload.blind_id,
                grader_id=payload.grader_id,
                resolves_issue=payload.resolves_issue,
                follows_policy=payload.follows_policy,
                tone=payload.tone,
                graded_at=now.isoformat(),
            )
        return BlindStudyGradeResponse(
            blind_id=payload.blind_id,
            grader_id=payload.grader_id,
            resolves_issue=payload.resolves_issue,
            follows_policy=payload.follows_policy,
            tone=payload.tone,
            graded_at=now,
        )

    def list_blind_twitter_items(self, annotator_id: str) -> BlindTwitterListResponse:
        """List Twitter-50 complaints in deterministic shuffled order without labels."""
        client = self.router.get_client("acme_support")
        rows = self._load_twitter_rows()
        # Hash-sort deterministically breaks the file's queue-grouped ordering cleanly.
        shuffled = sorted(rows, key=lambda r: hash_text(str(r["tweet_id"])))

        items: list[BlindTwitterItem] = []
        annotated_count = 0
        for row in shuffled:
            tid = str(row["tweet_id"])
            saved = self._twitter_annotations.get((tid, annotator_id))
            existing_q = str(saved["assigned_queue"]) if saved is not None else None
            if existing_q is not None:
                annotated_count += 1
            handle = str(row.get("author_handle") or f"customer-{tid}")
            items.append(
                BlindTwitterItem(
                    tweet_id=tid,
                    author_handle=handle,
                    message=str(row["message"]),
                    existing_queue=existing_q,
                )
            )

        queues = [
            BlindTwitterQueueOption(id=q.id, label=q.label, description=q.description)
            for q in client.queues
        ]
        return BlindTwitterListResponse(
            annotator_id=annotator_id,
            total_items=len(items),
            annotated_count=annotated_count,
            queues=queues,
            items=items,
        )

    def save_blind_twitter_annotation(
        self, payload: BlindTwitterAnnotateRequest
    ) -> BlindTwitterAnnotateResponse:
        """Save or update one second annotator's blind queue label for a Twitter-50 tweet."""
        known_ids = {str(r["tweet_id"]) for r in self._load_twitter_rows()}
        if payload.tweet_id not in known_ids:
            raise BlindItemNotFoundError(f"Tweet '{payload.tweet_id}' not found")
        client = self.router.get_client("acme_support")
        if payload.assigned_queue not in client.queue_ids:
            raise InvalidQueueError(
                f"Queue '{payload.assigned_queue}' is not in taxonomy '{client.client_id}': "
                f"{client.queue_ids}"
            )
        now = self.router.now()
        self._twitter_annotations[(payload.tweet_id, payload.annotator_id)] = {
            "tweet_id": payload.tweet_id,
            "annotator_id": payload.annotator_id,
            "assigned_queue": payload.assigned_queue,
            "annotated_at": now,
        }
        persistence = self.router.persistence
        if persistence is not None and hasattr(persistence, "save_twitter_annotation"):
            persistence.save_twitter_annotation(
                tweet_id=payload.tweet_id,
                annotator_id=payload.annotator_id,
                assigned_queue=payload.assigned_queue,
                annotated_at=now.isoformat(),
            )
        return BlindTwitterAnnotateResponse(
            tweet_id=payload.tweet_id,
            annotator_id=payload.annotator_id,
            assigned_queue=payload.assigned_queue,
            annotated_at=now,
        )

    def get_study_admin_summary(self) -> StudyAdminSummary:
        """Return non-PII collection progress for live study and blind grading tracking."""
        sessions = list(self._study_sessions.values())
        completed_sessions = sum(
            1 for s in sessions if s.items and all(r.submitted_at is not None for r in s.items)
        )
        total_items = sum(len(s.items) for s in sessions)
        completed_items = sum(
            1 for s in sessions for r in s.items if r.submitted_at is not None
        )
        return StudyAdminSummary(
            total_sessions=len(sessions),
            completed_sessions=completed_sessions,
            completed_items=completed_items,
            total_items=total_items,
            study_graders_count=len({gid for (_, gid) in self._study_grades}),
            study_grades_submitted=len(self._study_grades),
            twitter_annotators_count=len({aid for (_, aid) in self._twitter_annotations}),
            twitter_annotations_submitted=len(self._twitter_annotations),
        )
