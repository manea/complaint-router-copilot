"""Provider interfaces, live OpenRouter clients, embedding backends, and offline stubs."""

from complaint_router.providers.base import (
    CaseRetriever,
    DecisionModel,
    DraftCheckOutput,
    DraftLLM,
    EmbeddingModel,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RawDraftResult,
    RawRouteResult,
    ResolvedCaseRecord,
)
from complaint_router.providers.embeddings import (
    HashEmbeddingModel,
    LocalBGEEmbeddingModel,
    build_embedding_model,
)
from complaint_router.providers.jev import JevDecisionModel
from complaint_router.providers.openrouter_llm import OpenRouterDraftLLM
from complaint_router.providers.stubs import (
    StubCaseRetriever,
    StubDecisionModel,
    StubDraftLLM,
    StubEmbeddingModel,
)

__all__ = [
    "CaseRetriever",
    "DecisionModel",
    "DraftCheckOutput",
    "DraftLLM",
    "EmbeddingModel",
    "HashEmbeddingModel",
    "JevDecisionModel",
    "LocalBGEEmbeddingModel",
    "OpenRouterDraftLLM",
    "ProviderError",
    "ProviderRateLimitError",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "RawDraftResult",
    "RawRouteResult",
    "ResolvedCaseRecord",
    "StubCaseRetriever",
    "StubDecisionModel",
    "StubDraftLLM",
    "StubEmbeddingModel",
    "build_embedding_model",
]
