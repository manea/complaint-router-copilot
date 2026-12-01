"""FastAPI HTTP interface for Complaint Router & Agent Copilot."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from complaint_router.config import Settings
from complaint_router.db.migrate import apply_migrations
from complaint_router.db.store import (
    HybridCaseStore,
    PostgresHybridStore,
    SQLiteHybridStore,
    _load_records_from_jsonl,
)
from complaint_router.privacy import configure_safe_logger
from complaint_router.providers.base import (
    CaseRetriever,
    DecisionModel,
    DraftLLM,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from complaint_router.providers.embeddings import build_embedding_model
from complaint_router.providers.jev import JevDecisionModel
from complaint_router.providers.openrouter_llm import OpenRouterDraftLLM
from complaint_router.providers.stubs import StubDecisionModel, StubDraftLLM
from complaint_router.schemas import (
    AuditRecord,
    BlindStudyGradeListResponse,
    BlindStudyGradeRequest,
    BlindStudyGradeResponse,
    BlindTwitterAnnotateRequest,
    BlindTwitterAnnotateResponse,
    BlindTwitterListResponse,
    ClientSummary,
    DraftCheckRequest,
    DraftCheckResponse,
    DraftResponse,
    HealthResponse,
    ReviewDecisionRequest,
    SendDraftRequest,
    SendDraftResponse,
    StudyAdminSummary,
    StudyBlindedExportRow,
    StudyItemOut,
    StudySessionCreate,
    StudySessionStatus,
    StudySubmitRequest,
    TicketBatchCreate,
    TicketBatchResponse,
    TicketCreate,
    TicketDetail,
    TicketStatus,
)
from complaint_router.service import (
    BlindItemNotFoundError,
    InvalidQueueError,
    RouterCopilotService,
    StaleDraftHashError,
    StudySessionNotFoundError,
    TicketNotFoundError,
    UnknownClientError,
)
from complaint_router.taxonomy import TaxonomyRegistry


def _extract_offending_fields(errors: list[dict[str, Any]]) -> list[str]:
    fields: list[str] = []
    for err in errors:
        loc = [str(part) for part in err.get("loc", ()) if part != "body"]
        name = ".".join(loc) if loc else "body"
        if name not in fields:
            fields.append(name)
    return fields


def _seed_sample_cases(store: Any, settings: Settings) -> None:
    if store.count() > 0:
        return
    acme_cases = _load_records_from_jsonl(
        settings.samples_dir / "resolved_cases.jsonl", default_client_id="acme_support"
    )
    telecom_cases = _load_records_from_jsonl(
        settings.samples_dir / "telecom_cases.jsonl", default_client_id="telecom_demo"
    )
    all_cases = acme_cases + telecom_cases
    if all_cases:
        store.add_cases(all_cases)


def _build_default_store(settings: Settings, logger: logging.Logger) -> tuple[CaseRetriever, Any]:
    embedder = build_embedding_model(settings)
    if settings.database_backend == "postgres":
        try:
            apply_migrations(settings.database_url)
            pg = PostgresHybridStore(
                settings.database_url,
                embedder=embedder,
                hybrid_alpha=settings.hybrid_alpha,
            )
            _seed_sample_cases(pg, settings)
            return pg, pg
        except Exception as exc:
            logger.warning(
                "Postgres unavailable on startup (%s); falling back to memory store",
                type(exc).__name__,
            )

    if settings.database_backend == "sqlite":
        sq = SQLiteHybridStore(
            settings.sqlite_path,
            embedder=embedder,
            hybrid_alpha=settings.hybrid_alpha,
        )
        _seed_sample_cases(sq, settings)
        return sq, sq

    mem = HybridCaseStore(embedder=embedder, hybrid_alpha=settings.hybrid_alpha)
    _seed_sample_cases(mem, settings)
    return mem, None


def _seed_demo_tickets(service: RouterCopilotService) -> None:
    if service.list_tickets():
        return
    demos = [
        TicketCreate(
            customer_id="DEMO-101",
            subject="Duplicate charge on September invoice",
            message=(
                "I was charged $85 twice for my September subscription bill and nobody "
                "replied to my earlier email. Please refund the duplicate charge."
            ),
            client_id="acme_support",
        ),
        TicketCreate(
            customer_id="DEMO-102",
            subject="EU dashboard completely offline (503 outage)",
            message=(
                "Our entire EU workspace has been down with 503 outage errors since 08:00 UTC. "
                "If this is not resolved today we will escalate and cancel our contract."
            ),
            client_id="acme_support",
        ),
        TicketCreate(
            customer_id="DEMO-103",
            subject="Damaged docking station received",
            message=(
                "The docking station arrived damaged with a cracked HDMI port. "
                "I want to arrange a return exchange for a replacement."
            ),
            client_id="acme_support",
        ),
        TicketCreate(
            customer_id="DEMO-104",
            subject="Question regarding Tuesday",
            message="Checking in regarding Tuesday's brief conversation; please advise next steps.",
            client_id="acme_support",
        ),
    ]
    for item in demos:
        service.create_ticket(item)


def create_app(
    settings: Settings | None = None,
    *,
    decision_model: DecisionModel | None = None,
    draft_llm: DraftLLM | None = None,
    retriever: CaseRetriever | None = None,
    persistence: Any | None = None,
    registry: TaxonomyRegistry | None = None,
    logger: logging.Logger | None = None,
) -> FastAPI:
    """Create a configured FastAPI application with injectable providers."""
    cfg = settings or Settings()
    safe_logger = logger or configure_safe_logger(level=cfg.log_level)
    tax_registry = registry or TaxonomyRegistry(cfg.configs_dir)

    if retriever is None:
        retriever, default_persistence = _build_default_store(cfg, safe_logger)
        if persistence is None:
            persistence = default_persistence

    if decision_model is None:
        if cfg.provider_mode == "live" and cfg.has_live_api_key and cfg.openrouter_api_key:
            decision_model = JevDecisionModel(
                api_key=cfg.openrouter_api_key.get_secret_value(),
                model_id=cfg.jev_model,
                base_url=cfg.openrouter_base_url,
                timeout_s=cfg.provider_timeout_s,
                max_retries=cfg.provider_max_retries,
                logger=safe_logger,
            )
        else:
            decision_model = StubDecisionModel()

    if draft_llm is None:
        if cfg.provider_mode == "live" and cfg.has_live_api_key and cfg.openrouter_api_key:
            draft_llm = OpenRouterDraftLLM(
                api_key=cfg.openrouter_api_key.get_secret_value(),
                model_id=cfg.draft_model,
                base_url=cfg.openrouter_base_url,
                timeout_s=cfg.provider_timeout_s,
                max_retries=cfg.provider_max_retries,
                logger=safe_logger,
            )
        else:
            draft_llm = StubDraftLLM()

    service = RouterCopilotService(
        settings=cfg,
        registry=tax_registry,
        decision_model=decision_model,
        draft_llm=draft_llm,
        retriever=retriever,
        persistence=persistence,
        logger=safe_logger,
    )
    if cfg.seed_demo_tickets and cfg.provider_mode == "stub":
        _seed_demo_tickets(service)

    fastapi_app = FastAPI(
        title="Complaint Router & Agent Copilot",
        version="0.1.0",
        description=(
            "Configurable zero-shot complaint routing, resolved-case retrieval, "
            "grounded reply drafting, and independent verification checks."
        ),
    )
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    fastapi_app.state.service = service
    fastapi_app.state.settings = cfg

    _register_exception_handlers(fastapi_app)

    @fastapi_app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        degraded = cfg.provider_mode == "live" and not cfg.has_live_api_key
        detail = (
            "Live provider mode requested but OPENROUTER_API_KEY is missing or placeholder."
            if degraded
            else None
        )
        return HealthResponse(
            status="degraded" if degraded else "ok",
            provider_mode=cfg.provider_mode,
            live_key_configured=cfg.has_live_api_key,
            clients_loaded=tax_registry.list_ids(),
            cases_indexed=retriever.count(),
            detail=detail,
        )

    @fastapi_app.get("/clients", response_model=list[ClientSummary], tags=["clients"])
    def list_clients() -> list[ClientSummary]:
        return [
            ClientSummary(
                client_id=c.client_id,
                display_name=c.display_name,
                queues=c.queue_ids,
                confidence_threshold=c.confidence_threshold,
                draft_check_threshold=c.draft_check_threshold,
                max_auto_refund_usd=c.policy_bounds.max_auto_refund_usd,
                max_supervisor_refund_usd=c.policy_bounds.max_supervisor_refund_usd,
                return_window_days=c.policy_bounds.return_window_days,
                refund_processing_max_days=c.policy_bounds.refund_processing_max_days,
            )
            for c in tax_registry.all()
        ]

    @fastapi_app.post(
        "/tickets",
        response_model=TicketDetail,
        status_code=status.HTTP_201_CREATED,
        tags=["tickets"],
    )
    def create_ticket(payload: TicketCreate) -> TicketDetail:
        return service.create_ticket(payload)

    @fastapi_app.post(
        "/tickets/batch",
        response_model=TicketBatchResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["tickets"],
    )
    def create_tickets_batch(payload: TicketBatchCreate) -> TicketBatchResponse:
        return TicketBatchResponse(results=service.create_tickets_batch(payload.tickets))

    @fastapi_app.get("/tickets", response_model=list[TicketDetail], tags=["tickets"])
    def list_tickets(
        client_id: str | None = Query(default=None),
        queue: str | None = Query(default=None),
        ticket_status: TicketStatus | None = Query(default=None, alias="status"),
        needs_review: bool | None = Query(default=None),
    ) -> list[TicketDetail]:
        return service.list_tickets(
            client_id=client_id,
            queue=queue,
            status=ticket_status,
            needs_review=needs_review,
        )

    @fastapi_app.get("/tickets/{ticket_id}", response_model=TicketDetail, tags=["tickets"])
    def get_ticket(ticket_id: str) -> TicketDetail:
        return service.get_ticket(ticket_id)

    @fastapi_app.post(
        "/tickets/{ticket_id}/draft",
        response_model=DraftResponse,
        tags=["copilot"],
    )
    def generate_draft(ticket_id: str) -> DraftResponse:
        return service.generate_draft(ticket_id)

    @fastapi_app.post(
        "/tickets/{ticket_id}/check",
        response_model=DraftCheckResponse,
        tags=["copilot"],
    )
    def check_draft(ticket_id: str, payload: DraftCheckRequest) -> DraftCheckResponse:
        return service.check_draft(ticket_id, payload.draft_text)

    @fastapi_app.post(
        "/tickets/{ticket_id}/send",
        response_model=SendDraftResponse,
        tags=["copilot"],
    )
    def send_draft(ticket_id: str, payload: SendDraftRequest) -> SendDraftResponse:
        return service.send_draft(ticket_id, payload)

    @fastapi_app.post(
        "/tickets/{ticket_id}/review",
        response_model=TicketDetail,
        tags=["review"],
    )
    def review_ticket(ticket_id: str, payload: ReviewDecisionRequest) -> TicketDetail:
        return service.review_ticket(ticket_id, payload)

    @fastapi_app.get("/audit", response_model=list[AuditRecord], tags=["audit"])
    def list_audit() -> list[AuditRecord]:
        return service.list_audit_records()

    @fastapi_app.post(
        "/study/sessions",
        response_model=StudySessionStatus,
        status_code=status.HTTP_201_CREATED,
        tags=["study"],
    )
    def start_study_session(payload: StudySessionCreate) -> StudySessionStatus:
        return service.start_study_session(payload)

    @fastapi_app.get(
        "/study/sessions/{session_id}/next",
        response_model=StudyItemOut | None,
        tags=["study"],
    )
    def get_next_study_item(session_id: str) -> StudyItemOut | None:
        return service.get_next_study_item(session_id)

    @fastapi_app.post(
        "/study/sessions/{session_id}/submit",
        response_model=StudySessionStatus,
        tags=["study"],
    )
    def submit_study_item(
        session_id: str, payload: StudySubmitRequest
    ) -> StudySessionStatus:
        return service.submit_study_item(session_id, payload)

    @fastapi_app.get(
        "/study/sessions/{session_id}/export",
        response_model=list[StudyBlindedExportRow],
        tags=["study"],
    )
    def export_blinded_study(session_id: str) -> list[StudyBlindedExportRow]:
        return service.export_blinded_study_rows(session_id)

    @fastapi_app.get(
        "/grade/study/items",
        response_model=BlindStudyGradeListResponse,
        tags=["grade"],
    )
    def list_blind_study_grade_items(
        grader_id: str = Query(..., min_length=2, max_length=64),
    ) -> BlindStudyGradeListResponse:
        return service.list_blind_study_grade_items(grader_id)

    @fastapi_app.post(
        "/grade/study",
        response_model=BlindStudyGradeResponse,
        tags=["grade"],
    )
    def save_blind_study_grade(
        payload: BlindStudyGradeRequest,
    ) -> BlindStudyGradeResponse:
        return service.save_blind_study_grade(payload)

    @fastapi_app.get(
        "/grade/twitter/items",
        response_model=BlindTwitterListResponse,
        tags=["grade"],
    )
    def list_blind_twitter_items(
        annotator_id: str = Query(..., min_length=2, max_length=64),
    ) -> BlindTwitterListResponse:
        return service.list_blind_twitter_items(annotator_id)

    @fastapi_app.post(
        "/grade/twitter",
        response_model=BlindTwitterAnnotateResponse,
        tags=["grade"],
    )
    def save_blind_twitter_annotation(
        payload: BlindTwitterAnnotateRequest,
    ) -> BlindTwitterAnnotateResponse:
        return service.save_blind_twitter_annotation(payload)

    @fastapi_app.get(
        "/study/admin/summary",
        response_model=StudyAdminSummary,
        tags=["study"],
    )
    def get_study_admin_summary() -> StudyAdminSummary:
        return service.get_study_admin_summary()

    return fastapi_app


def _register_exception_handlers(fastapi_app: FastAPI) -> None:
    """Register centralized FastAPI exception handlers preserving API contracts."""

    @fastapi_app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        raw_errors = [dict(e) for e in exc.errors()]
        offending = _extract_offending_fields(raw_errors)
        sanitized_errors = [
            {
                "loc": list(e.get("loc", ())),
                "msg": str(e.get("msg", "Invalid value")),
                "type": str(e.get("type", "value_error")),
            }
            for e in raw_errors
        ]
        field_list = ", ".join(offending)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "error": "validation_error",
                "message": f"Invalid request payload; offending field(s): {field_list}",
                "offending_fields": offending,
                "detail": sanitized_errors,
            },
        )

    @fastapi_app.exception_handler(UnknownClientError)
    async def unknown_client_handler(
        _request: Request, exc: UnknownClientError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "detail": {
                    "error": "unknown_client",
                    "message": str(exc),
                    "offending_fields": ["client_id"],
                }
            },
        )

    @fastapi_app.exception_handler(InvalidQueueError)
    async def invalid_queue_handler(
        _request: Request, exc: InvalidQueueError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "detail": {
                    "error": "invalid_queue",
                    "message": str(exc),
                    "offending_fields": ["approved_queue"],
                }
            },
        )

    @fastapi_app.exception_handler(TicketNotFoundError)
    @fastapi_app.exception_handler(StudySessionNotFoundError)
    @fastapi_app.exception_handler(BlindItemNotFoundError)
    async def not_found_handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": str(exc)})

    @fastapi_app.exception_handler(StaleDraftHashError)
    async def stale_hash_handler(_request: Request, exc: StaleDraftHashError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_409_CONFLICT, content={"detail": str(exc)})

    @fastapi_app.exception_handler(ProviderRateLimitError)
    async def rate_limit_handler(
        _request: Request, exc: ProviderRateLimitError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS, content={"detail": str(exc)}
        )

    @fastapi_app.exception_handler(ProviderTimeoutError)
    async def timeout_handler(_request: Request, exc: ProviderTimeoutError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT, content={"detail": str(exc)}
        )

    @fastapi_app.exception_handler(ProviderUnavailableError)
    @fastapi_app.exception_handler(ProviderError)
    async def provider_unavailable_handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc)}
        )


app = create_app()
