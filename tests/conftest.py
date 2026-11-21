"""Shared pytest fixtures for offline $0 testing."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from complaint_router.api import create_app
from complaint_router.config import Settings
from complaint_router.providers.stubs import (
    StubCaseRetriever,
    StubDecisionModel,
    StubDraftLLM,
)
from complaint_router.taxonomy import TaxonomyRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def settings() -> Settings:
    return Settings(
        provider_mode="stub",
        openrouter_api_key=None,
        configs_dir=REPO_ROOT / "configs" / "clients",
        samples_dir=REPO_ROOT / "data" / "samples",
    )


@pytest.fixture()
def stub_decision() -> StubDecisionModel:
    return StubDecisionModel()


@pytest.fixture()
def stub_llm() -> StubDraftLLM:
    return StubDraftLLM()


@pytest.fixture()
def stub_retriever(settings: Settings) -> StubCaseRetriever:
    retriever = StubCaseRetriever.from_jsonl(
        settings.samples_dir / "resolved_cases.jsonl",
        default_client_id="acme_support",
    )
    telecom_path = settings.samples_dir / "telecom_cases.jsonl"
    if telecom_path.exists():
        telecom = StubCaseRetriever.from_jsonl(telecom_path, default_client_id="telecom_demo")
        retriever.add_cases(telecom._cases)
    return retriever


@pytest.fixture()
def client(
    settings: Settings,
    stub_decision: StubDecisionModel,
    stub_llm: StubDraftLLM,
    stub_retriever: StubCaseRetriever,
) -> TestClient:
    app = create_app(
        settings=settings,
        decision_model=stub_decision,
        draft_llm=stub_llm,
        retriever=stub_retriever,
        registry=TaxonomyRegistry(settings.configs_dir),
    )
    return TestClient(app)
