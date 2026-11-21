"""Abstract provider interfaces (Protocols) for vendor-independent AI integration.

Every external model (Jev, Drafting LLM, Embeddings) and retrieval store sits
behind one of these Protocols so offline tests run at $0 cost and swapping
vendors touches a single provider module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from complaint_router.schemas import PriorityLevel, SimilarCase
from complaint_router.taxonomy import ClientConfig


class ProviderError(RuntimeError):
    """Base error raised when an AI provider call fails."""


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request times out."""


class ProviderRateLimitError(ProviderError):
    """Raised when a provider responds with HTTP 429."""


class ProviderUnavailableError(ProviderError):
    """Raised when a provider is unreachable, misconfigured, or returns 5xx."""


@dataclass(frozen=True)
class RawRouteResult:
    """Raw routing result returned by a DecisionModel (or LLM fallback)."""

    queue: str
    queue_probabilities: dict[str, float]
    queue_confidence: float
    priority: PriorityLevel
    priority_score: float
    priority_confidence: float
    escalate: bool
    escalate_probability: float
    model_id: str
    latency_ms: float
    estimated_cost_usd: float


@dataclass(frozen=True)
class DraftCheckOutput:
    """Raw 4-check verification probabilities returned by a DecisionModel."""

    probabilities: dict[str, float]
    model_id: str
    latency_ms: float
    estimated_cost_usd: float


@dataclass(frozen=True)
class RawDraftResult:
    """Raw grounded draft reply returned by a DraftLLM."""

    draft_text: str
    model_id: str
    latency_ms: float
    estimated_cost_usd: float


@dataclass(frozen=True)
class ResolvedCaseRecord:
    """Resolved historical ticket stored in the case store for retrieval."""

    case_id: str
    client_id: str
    subject: str
    body: str
    resolution: str
    queue: str
    priority: str = "medium"
    tags: list[str] = field(default_factory=list)


@runtime_checkable
class DecisionModel(Protocol):
    """Interface for decision/classification models (live Jev or offline stub)."""

    model_id: str

    def route(self, subject: str, message: str, client: ClientConfig) -> RawRouteResult:
        """Return queue, priority, and escalation probabilities for a complaint."""
        ...

    def check_draft(
        self,
        subject: str,
        message: str,
        draft_text: str,
        client: ClientConfig,
    ) -> DraftCheckOutput:
        """Score the 4 independent yes/no quality checks for a draft reply."""
        ...


@runtime_checkable
class DraftLLM(Protocol):
    """Interface for grounded reply generation and Jev-outage routing fallback."""

    model_id: str

    def generate_draft(
        self,
        subject: str,
        message: str,
        similar_cases: list[SimilarCase],
        client: ClientConfig,
    ) -> RawDraftResult:
        """Draft a reply grounded strictly in the complaint, top cases, and policy."""
        ...

    def fallback_route(
        self,
        subject: str,
        message: str,
        client: ClientConfig,
    ) -> RawRouteResult:
        """Fallback routing used only when the primary DecisionModel is unavailable."""
        ...


@runtime_checkable
class EmbeddingModel(Protocol):
    """Interface for dense text embeddings (local CPU bge-small or offline stub)."""

    model_id: str
    dimensions: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of strings into L2-normalized dense vectors."""
        ...


@runtime_checkable
class CaseRetriever(Protocol):
    """Interface for retrieving top-k similar resolved cases."""

    def count(self, client_id: str | None = None) -> int:
        """Return number of indexed resolved cases."""
        ...

    def add_cases(self, cases: list[ResolvedCaseRecord]) -> None:
        """Index additional resolved cases."""
        ...

    def retrieve(
        self,
        subject: str,
        message: str,
        client_id: str,
        top_k: int = 3,
    ) -> list[SimilarCase]:
        """Return top-k similar resolved cases for the given complaint."""
        ...
