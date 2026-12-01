"""Backwards-compatible service facade composing RouterService and CopilotService."""

from __future__ import annotations

import logging
from typing import Any

from complaint_router.config import Settings
from complaint_router.providers.base import CaseRetriever, DecisionModel, DraftLLM
from complaint_router.schemas import (
    AuditRecord,
    BlindStudyGradeListResponse,
    BlindStudyGradeRequest,
    BlindStudyGradeResponse,
    BlindTwitterAnnotateRequest,
    BlindTwitterAnnotateResponse,
    BlindTwitterListResponse,
    DraftCheckResponse,
    DraftResponse,
    ReviewDecisionRequest,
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
    TicketStatus,
)
from complaint_router.services.copilot_service import (
    BlindItemNotFoundError,
    CopilotService,
    StaleDraftHashError,
    StudySessionNotFoundError,
)
from complaint_router.services.router_service import (
    InvalidQueueError,
    RouterService,
    TicketNotFoundError,
    UnknownClientError,
)
from complaint_router.taxonomy import TaxonomyRegistry

__all__ = [
    "BlindItemNotFoundError",
    "InvalidQueueError",
    "RouterCopilotService",
    "StaleDraftHashError",
    "StudySessionNotFoundError",
    "TicketNotFoundError",
    "UnknownClientError",
]


class RouterCopilotService:
    """Facade combining RouterService and CopilotService for HTTP & test consumers."""

    def __init__(
        self,
        settings: Settings,
        registry: TaxonomyRegistry,
        decision_model: DecisionModel,
        draft_llm: DraftLLM,
        retriever: CaseRetriever,
        persistence: Any | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.router_service = RouterService(
            settings=settings,
            registry=registry,
            decision_model=decision_model,
            draft_llm=draft_llm,
            retriever=retriever,
            persistence=persistence,
            logger=logger,
        )
        self.copilot_service = CopilotService(self.router_service)

    def create_ticket(self, payload: TicketCreate) -> TicketDetail:
        return self.router_service.create_ticket(payload)

    def create_tickets_batch(self, payloads: list[TicketCreate]) -> list[TicketDetail]:
        return self.router_service.create_tickets_batch(payloads)

    def list_tickets(
        self,
        *,
        client_id: str | None = None,
        queue: str | None = None,
        status: TicketStatus | None = None,
        needs_review: bool | None = None,
    ) -> list[TicketDetail]:
        return self.router_service.list_tickets(
            client_id=client_id, queue=queue, status=status, needs_review=needs_review
        )

    def get_ticket(self, ticket_id: str) -> TicketDetail:
        return self.router_service.get_ticket(ticket_id)

    def review_ticket(self, ticket_id: str, payload: ReviewDecisionRequest) -> TicketDetail:
        return self.router_service.review_ticket(ticket_id, payload)

    def list_audit_records(self) -> list[AuditRecord]:
        return self.router_service.list_audit_records()

    def generate_draft(self, ticket_id: str) -> DraftResponse:
        return self.copilot_service.generate_draft(ticket_id)

    def check_draft(self, ticket_id: str, draft_text: str) -> DraftCheckResponse:
        return self.copilot_service.check_draft(ticket_id, draft_text)

    def send_draft(self, ticket_id: str, payload: SendDraftRequest) -> SendDraftResponse:
        return self.copilot_service.send_draft(ticket_id, payload)

    def start_study_session(self, payload: StudySessionCreate) -> StudySessionStatus:
        return self.copilot_service.start_study_session(payload)

    def get_next_study_item(self, session_id: str) -> StudyItemOut | None:
        return self.copilot_service.get_next_study_item(session_id)

    def submit_study_item(
        self, session_id: str, payload: StudySubmitRequest
    ) -> StudySessionStatus:
        return self.copilot_service.submit_study_item(session_id, payload)

    def export_blinded_study_rows(self, session_id: str) -> list[StudyBlindedExportRow]:
        return self.copilot_service.export_blinded_study_rows(session_id)

    def list_blind_study_grade_items(self, grader_id: str) -> BlindStudyGradeListResponse:
        return self.copilot_service.list_blind_study_grade_items(grader_id)

    def save_blind_study_grade(
        self, payload: BlindStudyGradeRequest
    ) -> BlindStudyGradeResponse:
        return self.copilot_service.save_blind_study_grade(payload)

    def list_blind_twitter_items(self, annotator_id: str) -> BlindTwitterListResponse:
        return self.copilot_service.list_blind_twitter_items(annotator_id)

    def save_blind_twitter_annotation(
        self, payload: BlindTwitterAnnotateRequest
    ) -> BlindTwitterAnnotateResponse:
        return self.copilot_service.save_blind_twitter_annotation(payload)

    def get_study_admin_summary(self) -> StudyAdminSummary:
        return self.copilot_service.get_study_admin_summary()
