"""Strict Pydantic v2 request/response contracts for Complaint Router & Agent Copilot."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, field_validator

_CUSTOMER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$")
_CLIENT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

PriorityLevel = Literal["low", "medium", "high", "critical"]
TicketStatus = Literal["open", "needs_review", "resolved", "discarded"]
DraftOutcome = Literal["sent_unchanged", "edited", "discarded"]


class TicketCreate(BaseModel):
    """Inbound customer complaint submission contract."""

    model_config = ConfigDict(extra="forbid")

    customer_id: StrictStr = Field(
        ...,
        description="Opaque customer reference (never written to logs or audit tables).",
    )
    subject: StrictStr = Field(..., description="Short complaint subject line.")
    message: StrictStr = Field(..., description="Plain-text customer complaint body.")
    client_id: StrictStr = Field(
        default="acme_support",
        description="Client taxonomy configuration ID (configs/clients/<client_id>.yaml).",
    )
    external_ref: StrictStr | None = Field(
        default=None,
        description="Optional external ticket reference from upstream system.",
    )

    @field_validator("customer_id")
    @classmethod
    def validate_customer_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not _CUSTOMER_ID_RE.match(cleaned):
            raise ValueError(
                "customer_id must be 2-64 alphanumeric characters (plus . _ -) "
                "starting with an alphanumeric character"
            )
        return cleaned

    @field_validator("subject")
    @classmethod
    def validate_subject(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3 or len(cleaned) > 300:
            raise ValueError("subject must be between 3 and 300 non-whitespace characters")
        if not _HAS_ALNUM_RE.search(cleaned):
            raise ValueError("subject must contain at least one alphanumeric character")
        return cleaned

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 5 or len(cleaned) > 10_000:
            raise ValueError("message must be between 5 and 10000 non-whitespace characters")
        if not _HAS_ALNUM_RE.search(cleaned):
            raise ValueError("message must contain at least one alphanumeric character")
        return cleaned

    @field_validator("client_id")
    @classmethod
    def validate_client_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not _CLIENT_ID_RE.match(cleaned):
            raise ValueError(
                "client_id must be lowercase alphanumeric (2-64 chars, allowing _ and -)"
            )
        return cleaned


class TicketBatchCreate(BaseModel):
    """Batch complaint submission contract (all-or-nothing validation)."""

    model_config = ConfigDict(extra="forbid")

    tickets: list[TicketCreate] = Field(..., min_length=1, max_length=100)


class RouteDecision(BaseModel):
    """Typed decision output from Jev (or fallback LLM router)."""

    queue: str
    queue_probabilities: dict[str, float]
    queue_confidence: float = Field(..., ge=0.0, le=1.0)
    priority: PriorityLevel
    priority_score: float = Field(..., ge=0.0, le=3.0)
    priority_confidence: float = Field(..., ge=0.0, le=1.0)
    escalate: bool
    escalate_probability: float = Field(..., ge=0.0, le=1.0)
    needs_review: bool
    threshold_used: float = Field(..., ge=0.0, le=1.0)
    model_id: str
    prompt_version: str
    latency_ms: float = Field(..., ge=0.0)
    estimated_cost_usd: float = Field(..., ge=0.0)
    cache_hit: bool = False
    fallback_used: bool = False


class SimilarCase(BaseModel):
    """Retrieved resolved historical ticket shown to the support agent."""

    case_id: str
    subject: str
    body_excerpt: str
    resolution: str
    queue: str
    priority: str
    similarity: float = Field(..., ge=0.0, le=1.0)


class PolicyViolation(BaseModel):
    """Deterministic Python policy violation found in a draft reply."""

    rule_id: str
    severity: Literal["error", "warning"] = "error"
    extracted_value: str
    policy_limit: str
    message: str


class DraftCheckItem(BaseModel):
    """Single verification badge shown in the agent workspace."""

    check_id: str
    label: str
    passed: bool
    probability: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., ge=0.0, le=1.0)
    source: Literal["jev", "policy_code"]
    detail: str | None = None


class DraftCheckRequest(BaseModel):
    """Payload for re-checking an edited draft after the typing debounce pause."""

    model_config = ConfigDict(extra="forbid")

    draft_text: StrictStr = Field(..., min_length=5, max_length=10_000)

    @field_validator("draft_text")
    @classmethod
    def validate_draft_text(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 5:
            raise ValueError("draft_text must contain at least 5 non-whitespace characters")
        return cleaned


class DraftCheckResponse(BaseModel):
    """Verification result bound to a specific SHA-256 draft_hash."""

    ticket_id: str
    draft_hash: str
    all_passed: bool
    can_send: bool
    checks: list[DraftCheckItem]
    policy_violations: list[PolicyViolation]
    checked_at: datetime
    model_id: str
    prompt_version: str
    latency_ms: float = Field(..., ge=0.0)
    estimated_cost_usd: float = Field(..., ge=0.0)


class DraftResponse(BaseModel):
    """Generated draft reply together with retrieved cases and initial checks."""

    ticket_id: str
    draft_text: str
    draft_hash: str
    similar_cases: list[SimilarCase]
    check_result: DraftCheckResponse
    model_id: str
    prompt_version: str
    generated_at: datetime


class SendDraftRequest(BaseModel):
    """Human agent send/discard action, gated on fresh draft_hash verification."""

    model_config = ConfigDict(extra="forbid")

    draft_text: StrictStr = Field(..., min_length=1, max_length=10_000)
    draft_hash: StrictStr = Field(..., min_length=64, max_length=64)
    agent_id: StrictStr = Field(default="agent-1", min_length=1, max_length=64)
    discard: StrictBool = Field(default=False)


class SendDraftResponse(BaseModel):
    """Recorded human-in-the-loop send/discard result (never emails externally)."""

    ticket_id: str
    status: TicketStatus
    outcome: DraftOutcome
    draft_hash: str
    sent_at: datetime


class ReviewDecisionRequest(BaseModel):
    """Team-lead override/approval for low-confidence routings."""

    model_config = ConfigDict(extra="forbid")

    approved_queue: StrictStr = Field(..., min_length=1, max_length=64)
    reviewer_id: StrictStr = Field(default="lead-1", min_length=1, max_length=64)
    note: StrictStr | None = Field(default=None, max_length=500)


class TicketDetail(BaseModel):
    """Full workspace representation of a ticket."""

    ticket_id: str
    client_id: str
    subject: str
    message: str
    status: TicketStatus
    routing: RouteDecision
    similar_cases: list[SimilarCase]
    initial_draft_text: str | None = None
    latest_draft_text: str | None = None
    last_checked_hash: str | None = None
    last_check_result: DraftCheckResponse | None = None
    outcome: DraftOutcome | None = None
    created_at: datetime
    updated_at: datetime


class TicketBatchResponse(BaseModel):
    """Ordered 1-to-1 batch response matching input order."""

    results: list[TicketDetail]


class AuditRecord(BaseModel):
    """PII-free provenance record stored for every routing, review, and send event.

    Raw complaint text, subjects, drafts, and customer IDs are intentionally omitted.
    """

    event_id: str
    ticket_id: str
    client_id: str
    event_type: Literal["routed", "reviewed", "drafted", "checked", "sent", "discarded"]
    queue: str
    priority: PriorityLevel
    needs_review: bool
    outcome: DraftOutcome | None = None
    draft_hash: str | None = None
    model_id: str
    prompt_version: str
    timestamp: datetime


class HealthResponse(BaseModel):
    """Service readiness payload."""

    status: Literal["ok", "degraded"]
    provider_mode: Literal["stub", "live"]
    live_key_configured: bool
    clients_loaded: list[str]
    cases_indexed: int
    detail: str | None = None


class ClientSummary(BaseModel):
    """Public summary of a loaded client taxonomy config."""

    client_id: str
    display_name: str
    queues: list[str]
    confidence_threshold: float
    draft_check_threshold: float
    max_auto_refund_usd: float
    max_supervisor_refund_usd: float
    return_window_days: int
    refund_processing_max_days: int


class StudySessionCreate(BaseModel):
    """Start a counterbalanced timed A/B user study session."""

    model_config = ConfigDict(extra="forbid")

    participant_id: StrictStr = Field(..., min_length=2, max_length=64)
    client_id: StrictStr = Field(default="acme_support")
    num_tickets: int = Field(default=10, ge=2, le=20)

    @field_validator("num_tickets")
    @classmethod
    def validate_even_tickets(cls, value: int) -> int:
        if value % 2 != 0:
            raise ValueError("num_tickets must be even for balanced A/B counterbalancing")
        return value


class StudyItemOut(BaseModel):
    """Single item presented in the /study UI (with or without copilot)."""

    session_id: str
    item_index: int
    total_items: int
    ticket_id: str
    condition: Literal["copilot", "manual"]
    subject: str
    message: str
    queue: str | None = None
    priority: PriorityLevel | None = None
    similar_cases: list[SimilarCase] = Field(default_factory=list)
    draft_text: str | None = None
    draft_hash: str | None = None
    check_result: DraftCheckResponse | None = None


class StudySubmitRequest(BaseModel):
    """Submit a timed reply during a user study session."""

    model_config = ConfigDict(extra="forbid")

    item_index: int = Field(..., ge=0)
    reply_text: StrictStr = Field(..., min_length=5, max_length=10_000)
    handling_time_ms: int = Field(..., ge=100, le=3_600_000)
    draft_hash: StrictStr | None = None


class StudySessionStatus(BaseModel):
    """Progress summary for a user study session."""

    session_id: str
    participant_id: str
    order: Literal["copilot_first", "manual_first"]
    completed_items: int
    total_items: int
    done: bool


class StudyBlindedExportRow(BaseModel):
    """Anonymized row for two-grader blind rubric scoring (condition omitted)."""

    blind_id: str
    subject: str
    complaint_message: str
    reply_text: str
    rubric_resolves_issue: str = ""
    rubric_follows_policy: str = ""
    rubric_tone: str = ""


class BlindStudyGradeScores(BaseModel):
    """Saved 1-5 blind rubric scores for one item and one grader."""

    resolves_issue: int = Field(..., ge=1, le=5)
    follows_policy: int = Field(..., ge=1, le=5)
    tone: int = Field(..., ge=1, le=5)


class BlindStudyGradeItem(BaseModel):
    """Single blinded completed reply presented on /grade (zero condition/participant info)."""

    blind_id: str
    subject: str
    complaint_message: str
    reply_text: str
    existing_grade: BlindStudyGradeScores | None = None


class BlindStudyGradeListResponse(BaseModel):
    """Payload for GET /grade/study/items."""

    grader_id: str
    total_items: int
    graded_count: int
    policy_summary: str
    items: list[BlindStudyGradeItem]


class BlindStudyGradeRequest(BaseModel):
    """Submission contract for POST /grade/study."""

    model_config = ConfigDict(extra="forbid")

    blind_id: StrictStr = Field(..., min_length=4, max_length=64)
    grader_id: StrictStr = Field(..., min_length=2, max_length=64)
    resolves_issue: int = Field(..., ge=1, le=5)
    follows_policy: int = Field(..., ge=1, le=5)
    tone: int = Field(..., ge=1, le=5)


class BlindStudyGradeResponse(BaseModel):
    """Confirmation payload after saving a blind rubric grade."""

    blind_id: str
    grader_id: str
    resolves_issue: int
    follows_policy: int
    tone: int
    graded_at: datetime


class BlindTwitterQueueOption(BaseModel):
    """Queue choice shown to blind second annotators on /grade."""

    id: str
    label: str
    description: str


class BlindTwitterItem(BaseModel):
    """Single real customer tweet with ground-truth author label stripped."""

    tweet_id: str
    author_handle: str
    message: str
    existing_queue: str | None = None


class BlindTwitterListResponse(BaseModel):
    """Payload for GET /grade/twitter/items (zero expected_queue exposure)."""

    annotator_id: str
    total_items: int
    annotated_count: int
    queues: list[BlindTwitterQueueOption]
    items: list[BlindTwitterItem]


class BlindTwitterAnnotateRequest(BaseModel):
    """Submission contract for POST /grade/twitter."""

    model_config = ConfigDict(extra="forbid")

    tweet_id: StrictStr = Field(..., min_length=2, max_length=64)
    annotator_id: StrictStr = Field(..., min_length=2, max_length=64)
    assigned_queue: StrictStr = Field(..., min_length=2, max_length=64)


class BlindTwitterAnnotateResponse(BaseModel):
    """Confirmation payload after saving a second-annotator tweet label."""

    tweet_id: str
    annotator_id: str
    assigned_queue: str
    annotated_at: datetime


class StudyAdminSummary(BaseModel):
    """Non-PII live study & grading collection progress summary."""

    total_sessions: int
    completed_sessions: int
    completed_items: int
    total_items: int
    study_graders_count: int
    study_grades_submitted: int
    twitter_annotators_count: int
    twitter_annotations_submitted: int
