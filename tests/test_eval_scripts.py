"""Unit tests for user-study scoring harness and live-eval budget guard / MockTransport path."""

from __future__ import annotations

import httpx
import pytest
from eval import hpo_baselines
from eval.hpo_baselines import calibrate_llm_fallback_live_on_val, ensure_processed_splits
from eval.retrieval_benchmark import reciprocal_rank_fusion, summarize_miss_confusions
from eval.run_eval import (
    BudgetExceededError,
    bootstrap_metric_ci,
    evaluate_live_providers,
)
from eval.score_user_study import score_blinded_rubric, score_timing_rows

from complaint_router.config import Settings
from complaint_router.providers.jev import JevDecisionModel
from complaint_router.providers.openrouter_llm import OpenRouterDraftLLM
from complaint_router.taxonomy import TaxonomyRegistry


def _rubric_row(bid: str, res: int, pol: int, tone: int) -> dict[str, object]:
    return {
        "blind_id": bid,
        "rubric_resolves_issue": res,
        "rubric_follows_policy": pol,
        "rubric_tone": tone,
    }


def test_score_timing_rows_on_synthetic_paired_fixture() -> None:
    # Strictly synthetic unit-test fixture (never reported as real classmate data)
    synthetic_rows = [
        {"participant_id": "SYN-1", "condition": "manual", "handling_time_ms": 100_000},
        {"participant_id": "SYN-1", "condition": "manual", "handling_time_ms": 120_000},
        {"participant_id": "SYN-1", "condition": "copilot", "handling_time_ms": 50_000},
        {"participant_id": "SYN-1", "condition": "copilot", "handling_time_ms": 60_000},
        {"participant_id": "SYN-2", "condition": "manual", "handling_time_ms": 90_000},
        {"participant_id": "SYN-2", "condition": "manual", "handling_time_ms": 110_000},
        {"participant_id": "SYN-2", "condition": "copilot", "handling_time_ms": 40_000},
        {"participant_id": "SYN-2", "condition": "copilot", "handling_time_ms": 50_000},
    ]
    res = score_timing_rows(synthetic_rows, seed=42)
    assert res["n_participants"] == 2
    assert res["mean_time_reduction_pct"] == pytest.approx(52.5, abs=0.5)
    assert res["meets_40pct_target"] is True
    assert res["time_reduction_ci95_pct"][0] <= res["mean_time_reduction_pct"]


def test_score_blinded_rubric_two_graders_and_kappa() -> None:
    g1 = [
        _rubric_row("B-1", 4, 5, 4),
        _rubric_row("B-2", 3, 3, 4),
        _rubric_row("B-3", 5, 5, 5),
        _rubric_row("B-4", 3, 4, 3),
    ]
    g2 = [
        _rubric_row("B-1", 4, 5, 5),
        _rubric_row("B-2", 3, 3, 4),
        _rubric_row("B-3", 5, 5, 5),
        _rubric_row("B-4", 3, 4, 3),
    ]
    key = {"B-1": "copilot", "B-2": "manual", "B-3": "copilot", "B-4": "manual"}
    res = score_blinded_rubric(g1, g2, key, seed=42)
    assert res["n_scored_replies"] == 4
    assert res["copilot_composite_mean"] > res["manual_composite_mean"]
    assert res["quality_non_inferior"] is True
    assert res["by_dimension"]["resolves_issue"]["quadratic_kappa"] == 1.0


def test_live_eval_harness_with_mock_transport_and_budget_guard(settings: Settings) -> None:
    client = TaxonomyRegistry(settings.configs_dir).get("acme_support")
    sample_rows = [
        {
            "subject": "Duplicate billing invoice",
            "body": "Charged twice on invoice.",
            "queue": "billing_and_payments",
        },
        {
            "subject": "VPN error",
            "body": "Office VPN won't connect.",
            "queue": "it_support",
        },
    ]

    def jev_ok(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "answers": {
                    "queue": {
                        "type": "choice",
                        "choice": "billing_and_payments",
                        "probabilities": {"billing_and_payments": 0.92, "it_support": 0.08},
                        "confidence": 0.92,
                    },
                    "priority": {
                        "type": "score",
                        "score": 2.0,
                        "probabilities": {"2": 0.8},
                        "confidence": 0.8,
                    },
                    "escalate": {"type": "noul", "noul": 0.1},
                },
                "usage": {"input_tokens": 300, "cost": 0.0005},
            },
        )

    def llm_ok(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-4o-mini",
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"queue":"billing_and_payments","confidence":0.85,'
                                '"priority":"high","escalate":false}'
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 30, "cost": 0.0006},
            },
        )

    jev = JevDecisionModel(
        api_key="dummy-unit-test-token",
        http_client=httpx.Client(transport=httpx.MockTransport(jev_ok)),
        sleep_fn=lambda _: None,
    )
    llm = OpenRouterDraftLLM(
        api_key="dummy-unit-test-token",
        http_client=httpx.Client(transport=httpx.MockTransport(llm_ok)),
        sleep_fn=lambda _: None,
    )

    out = evaluate_live_providers(
        sample_rows,
        client,
        jev,
        llm,
        tau_route=0.70,
        llm_tau_route=0.90,
        max_budget_usd=2.00,
        seed=42,
    )
    assert out["jev_live"]["n"] == 2
    assert out["openrouter_llm_fallback_live"]["n"] == 2
    assert out["openrouter_llm_fallback_live"]["tau_route"] == 0.90
    assert out["openrouter_llm_fallback_live"]["coverage"] == 0.0
    assert out["total_live_spend_usd"] == pytest.approx(0.0022, abs=1e-6)

    # Hard budget guard triggers immediately when cap is exceeded
    with pytest.raises(BudgetExceededError):
        evaluate_live_providers(
            sample_rows, client, jev, llm, tau_route=0.70, max_budget_usd=0.0008, seed=42
        )


def test_calibrate_llm_fallback_live_on_val_with_mock_transport(settings: Settings) -> None:
    client = TaxonomyRegistry(settings.configs_dir).get("acme_support")
    val_rows = [
        {"subject": f"Billing #{i}", "body": "Charged twice on invoice.", "queue": q}
        for q in client.queue_ids
        for i in range(3)
    ]

    def llm_ok(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-4o-mini",
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"queue":"billing_and_payments","confidence":0.88,'
                                '"priority":"high","escalate":false}'
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 180, "completion_tokens": 25, "cost": 0.0002},
            },
        )

    llm = OpenRouterDraftLLM(
        api_key="dummy-unit-test-token",
        http_client=httpx.Client(transport=httpx.MockTransport(llm_ok)),
        sleep_fn=lambda _: None,
    )
    cal = calibrate_llm_fallback_live_on_val(
        val_rows, client, "dummy-unit-test-token", per_queue=2, seed=42, llm_client=llm
    )
    assert cal["model_family"] == "openrouter_llm_fallback_live"
    assert cal["n_val_route_rows"] == len(client.queue_ids) * 2
    assert cal["n_configs"] == 7
    assert cal["best_config"]["tau_route"] in {0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95}


def test_ensure_processed_splits_triggers_prepare_when_missing(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import data_prep

    called = {"seed": None}

    def fake_prepare(*, seed: int = 42) -> dict[str, object]:
        called["seed"] = seed
        return {}

    monkeypatch.setattr(hpo_baselines, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(data_prep, "prepare_datasets", fake_prepare)
    ensure_processed_splits(seed=42)
    assert called["seed"] == 42


def test_bootstrap_metric_ci_bounds() -> None:
    lo, hi = bootstrap_metric_ci(
        ["a", "b", "a", "b"], ["a", "b", "a", "a"], metric="accuracy", n_resamples=200, seed=42
    )
    assert 0.0 <= lo <= 0.75 <= hi <= 1.0


def test_reciprocal_rank_fusion_and_miss_confusion_summary() -> None:
    # Doc 10 appears rank-2 in list A and rank-1 in list B -> beats rank-1 only doc 5
    fused = reciprocal_rank_fusion([[5, 10, 20], [10, 99, 5]], k=60, top_n=3)
    assert fused[0] == 10
    assert set(fused[:2]) == {5, 10}

    confs = summarize_miss_confusions(
        ["technical_support", "technical_support", "billing_and_payments"],
        ["it_support", "it_support", "billing_and_payments"],
        [0, 0, 1],
    )
    assert confs == [
        {
            "true_queue": "technical_support",
            "retrieved_top1_queue": "it_support",
            "miss_count": 2,
            "share_of_misses": 1.0,
        }
    ]
