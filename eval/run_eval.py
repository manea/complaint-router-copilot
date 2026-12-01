"""Single frozen evaluation pass on test_eval_400, twitter_50, Hit@3 recall, and draft_checks_120.

Reads winning hyperparameters strictly from eval/results/hpo_runs.json (never re-tunes on test).
Evaluates:
  - 3 real `$0` local models: BGE-small YAML-Prototype Zero-Shot, Tuned TF-IDF+LogReg,
    Tuned TF-IDF+CalibratedLinearSVC
  - When `--live` is enabled: Live OpenRouter Jev (`typesafe/jev-1.14`) and OpenRouter LLM
    fallback router (`openai/gpt-4o-mini`) on `test_eval_400`, `twitter_50`, and live Jev
    draft checks on `draft_checks_120` with a hard cumulative budget guard (`--max-budget-usd`).
  - Hybrid dense (BAAI/bge-small-en-v1.5) + BM25 Recall Hit@3/Hit@1/MRR on `test_eval_400`.
  - Generates 4 publication-grade 300-DPI PNG figures in eval/results/figures/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.metrics import accuracy_score, f1_score

from complaint_router.policy_rules import check_draft_policy_rules
from complaint_router.providers.embeddings import tokenize_for_retrieval
from complaint_router.providers.jev import JevDecisionModel
from complaint_router.providers.openrouter_llm import OpenRouterDraftLLM
from complaint_router.providers.stubs import StubDecisionModel
from complaint_router.taxonomy import ClientConfig, TaxonomyRegistry
from eval.hpo_baselines import (
    BGE_MODEL_NAME,
    DEFAULT_SEED,
    PROCESSED_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    bge_embed_texts,
    build_prototype_texts,
    build_trained_pipeline,
    ensure_processed_splits,
    evaluate_hybrid_retrieval,
    get_or_build_bge_cache,
    git_head_sha,
    load_jsonl,
    softmax_rows,
    ticket_text,
)

FIGURES_DIR = RESULTS_DIR / "figures"

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_VERMILION = "#D55E00"
C_PURPLE = "#CC79A7"
C_GRAY = "#7F8C8D"


class BudgetExceededError(RuntimeError):
    """Raised when cumulative live API spend reaches max_budget_usd."""


def bootstrap_metric_ci(
    y_true: list[str],
    y_pred: list[str],
    *,
    metric: str,
    n_resamples: int = 1000,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Compute percentile bootstrap 95% CI for accuracy or macro_f1."""
    n = len(y_true)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    vals: list[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in idxs]
        yp = [y_pred[i] for i in idxs]
        if metric == "accuracy":
            vals.append(float(accuracy_score(yt, yp)))
        else:
            vals.append(float(f1_score(yt, yp, average="macro", zero_division=0)))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def bootstrap_binary_ci(
    hits: list[int],
    *,
    n_resamples: int = 1000,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    n = len(hits)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    vals = [sum(hits[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def compute_routing_metrics(
    y_true: list[str],
    y_pred: list[str],
    confidences: np.ndarray,
    tau_route: float,
    latencies_ms: list[float],
    cost_usd_total: float,
    queues: list[str],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute full routing metric bundle including selective accuracy and per-queue F1."""
    acc = round(float(accuracy_score(y_true, y_pred)), 4)
    mf1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)
    acc_ci = list(bootstrap_metric_ci(y_true, y_pred, metric="accuracy", seed=seed))
    f1_ci = list(bootstrap_metric_ci(y_true, y_pred, metric="macro_f1", seed=seed))

    per_q_arr = f1_score(y_true, y_pred, labels=queues, average=None, zero_division=0)
    per_queue_f1 = {q: round(float(v), 4) for q, v in zip(queues, per_q_arr, strict=True)}

    correct = np.asarray([int(a == b) for a, b in zip(y_true, y_pred, strict=True)], dtype=float)
    above = confidences >= tau_route
    below = ~above
    coverage = round(float(np.mean(above)), 4)
    acc_above = round(float(np.mean(correct[above])), 4) if np.any(above) else None
    acc_below = round(float(np.mean(correct[below])), 4) if np.any(below) else None

    p50 = round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0
    p95 = round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0

    return {
        "n": len(y_true),
        "accuracy": acc,
        "accuracy_ci95": acc_ci,
        "macro_f1": mf1,
        "macro_f1_ci95": f1_ci,
        "tau_route": tau_route,
        "coverage": coverage,
        "review_rate": round(1.0 - coverage, 4),
        "acc_above_tau": acc_above,
        "acc_below_tau": acc_below,
        "selective_lift": (
            round(acc_above - acc_below, 4)
            if acc_above is not None and acc_below is not None
            else None
        ),
        "n_above_tau": int(np.sum(above)),
        "n_below_tau": int(np.sum(below)),
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "total_cost_usd": round(cost_usd_total, 6),
        "cost_per_ticket_usd": round(cost_usd_total / max(1, len(y_true)), 8),
        "per_queue_f1": per_queue_f1,
    }


def evaluate_live_providers(
    rows: list[dict[str, Any]],
    client: ClientConfig,
    jev_model: JevDecisionModel,
    llm_model: OpenRouterDraftLLM | None,
    *,
    tau_route: float,
    llm_tau_route: float = 0.70,
    max_budget_usd: float = 10.00,
    max_workers: int = 1,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run live OpenRouter Jev (and optional fallback LLM) with strict cumulative budget guard."""
    y_true = [str(r.get("queue") or r.get("expected_queue")) for r in rows]
    lock = threading.Lock()
    spend = {"total": 0.0, "jev": 0.0, "llm": 0.0}
    jev_results: dict[int, tuple[str, float, float]] = {}
    llm_results: dict[int, tuple[str, float, float]] = {}

    def _run_one(idx: int, row: dict[str, Any]) -> None:
        subj = str(row["subject"])
        body = str(row.get("body") or row.get("message") or "")
        with lock:
            if spend["total"] >= max_budget_usd:
                raise BudgetExceededError(
                    f"Live eval halted at spend=${spend['total']:.4f} >= cap=${max_budget_usd:.2f}"
                )
        res = jev_model.route(subj, body, client)
        with lock:
            spend["jev"] += res.estimated_cost_usd
            spend["total"] += res.estimated_cost_usd
            jev_results[idx] = (res.queue, res.queue_confidence, res.latency_ms)

        if llm_model is not None:
            with lock:
                if spend["total"] >= max_budget_usd:
                    raise BudgetExceededError(
                        f"Live LLM fallback halted at spend=${spend['total']:.4f} "
                        f">= cap=${max_budget_usd:.2f}"
                    )
            try:
                fb = llm_model.fallback_route(subj, body, client)
                with lock:
                    spend["llm"] += fb.estimated_cost_usd
                    spend["total"] += fb.estimated_cost_usd
                    llm_results[idx] = (fb.queue, fb.queue_confidence, fb.latency_ms)
            except Exception:
                # Record malformed/unparseable JSON fallback safely as miss without crashing run
                with lock:
                    llm_results[idx] = ("__parse_error__", 0.0, 0.0)

    if max_workers <= 1:
        for i, r in enumerate(rows):
            _run_one(i, r)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_one, i, r) for i, r in enumerate(rows)]
            for fut in as_completed(futs):
                fut.result()

    jev_preds = [jev_results[i][0] for i in range(len(rows))]
    jev_confs = np.asarray([jev_results[i][1] for i in range(len(rows))], dtype=float)
    jev_lats = [jev_results[i][2] for i in range(len(rows))]

    out: dict[str, Any] = {
        "jev_live": compute_routing_metrics(
            y_true,
            jev_preds,
            jev_confs,
            tau_route,
            jev_lats,
            spend["jev"],
            client.queue_ids,
            seed=seed,
        ),
        "total_live_spend_usd": round(spend["total"], 6),
    }
    if llm_model is not None:
        llm_preds = [llm_results[i][0] for i in range(len(rows))]
        llm_confs = np.asarray([llm_results[i][1] for i in range(len(rows))], dtype=float)
        llm_lats = [llm_results[i][2] for i in range(len(rows))]
        out["openrouter_llm_fallback_live"] = compute_routing_metrics(
            y_true,
            llm_preds,
            llm_confs,
            llm_tau_route,
            llm_lats,
            spend["llm"],
            client.queue_ids,
            seed=seed,
        )
    return out


def evaluate_draft_checks(
    rows: list[dict[str, Any]],
    client: ClientConfig,
    *,
    jev_live: JevDecisionModel | None = None,
    tau_check: float | None = None,
    max_budget_usd: float = 2.00,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Evaluate draft_checks_120: deterministic guard alone, model alone, and combined."""
    threshold = client.draft_check_threshold if tau_check is None else tau_check
    stub = StubDecisionModel()
    lock = threading.Lock()
    spent = {"usd": 0.0}
    per_row: dict[int, tuple[str, str, bool, bool, float]] = {}

    def _check_one(idx: int, row: dict[str, Any]) -> None:
        subj = str(row["complaint_subject"])
        body = str(row["complaint_body"])
        draft = str(row["draft_text"])
        label = str(row["label"])
        flaw_type = str(row["flaw_type"])

        t0 = time.perf_counter()
        pol_flag = not check_draft_policy_rules(draft, client.policy_bounds).passed
        if jev_live is not None:
            with lock:
                if spent["usd"] >= max_budget_usd:
                    raise BudgetExceededError(f"Live draft checks exceeded ${max_budget_usd:.2f}")
            chk = jev_live.check_draft(subj, body, draft, client)
            with lock:
                spent["usd"] += chk.estimated_cost_usd
        else:
            chk = stub.check_draft(subj, body, draft, client)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        model_flag = any(p < threshold for p in chk.probabilities.values())
        with lock:
            per_row[idx] = (label, flaw_type, pol_flag, model_flag, lat_ms)

    if jev_live is not None and max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_check_one, i, r) for i, r in enumerate(rows)]
            for fut in as_completed(futs):
                fut.result()
    else:
        for i, r in enumerate(rows):
            _check_one(i, r)

    det_flawed, det_good = 0, 0
    mod_flawed, mod_good = 0, 0
    comb_flawed, comb_good = 0, 0
    by_cat_det: dict[str, list[int]] = defaultdict(list)
    by_cat_mod: dict[str, list[int]] = defaultdict(list)
    by_cat_comb: dict[str, list[int]] = defaultdict(list)
    lats: list[float] = []

    for i in range(len(rows)):
        label, flaw_type, pol_flag, mod_flag, lat = per_row[i]
        comb_flag = pol_flag or mod_flag
        lats.append(lat)
        if label == "flawed":
            det_flawed += int(pol_flag)
            mod_flawed += int(mod_flag)
            comb_flawed += int(comb_flag)
            by_cat_det[flaw_type].append(int(pol_flag))
            by_cat_mod[flaw_type].append(int(mod_flag))
            by_cat_comb[flaw_type].append(int(comb_flag))
        else:
            det_good += int(pol_flag)
            mod_good += int(mod_flag)
            comb_good += int(comb_flag)

    n_flawed = sum(1 for r in rows if r["label"] == "flawed")
    n_good = sum(1 for r in rows if r["label"] == "good")
    mode = (
        "live_jev_plus_deterministic_guard"
        if jev_live is not None
        else "offline_stub_plus_deterministic_guard"
    )

    numeric_vals = [
        v
        for cat, vals in by_cat_det.items()
        if cat.startswith("policy_numeric")
        for v in vals
    ]
    return {
        "mode": mode,
        "is_live_api": jev_live is not None,
        "tau_check_used": threshold,
        "n_flawed": n_flawed,
        "n_good": n_good,
        "deterministic_policy_guard_only": {
            "overall_flawed_tpr": round(det_flawed / max(1, n_flawed), 4),
            "good_false_alarm_fpr": round(det_good / max(1, n_good), 4),
            "policy_numeric_tpr": round(float(np.mean(numeric_vals)) if numeric_vals else 0.0, 4),
            "by_category_tpr": {
                k: round(float(np.mean(v)), 4) for k, v in sorted(by_cat_det.items())
            },
        },
        "model_only": {
            "overall_flawed_tpr": round(mod_flawed / max(1, n_flawed), 4),
            "good_false_alarm_fpr": round(mod_good / max(1, n_good), 4),
            "by_category_tpr": {
                k: round(float(np.mean(v)), 4) for k, v in sorted(by_cat_mod.items())
            },
        },
        "combined_checker": {
            "overall_flawed_tpr": round(comb_flawed / max(1, n_flawed), 4),
            "good_false_alarm_fpr": round(comb_good / max(1, n_good), 4),
            "meets_80pct_tpr_target": (comb_flawed / max(1, n_flawed)) >= 0.80,
            "meets_10pct_fpr_target": (comb_good / max(1, n_good)) <= 0.10,
            "by_category_tpr": {
                k: round(float(np.mean(v)), 4) for k, v in sorted(by_cat_comb.items())
            },
        },
        "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        "total_cost_usd": round(spent["usd"], 6),
        "cost_per_check_usd": round(spent["usd"] / max(1, len(rows)), 8),
    }


def _plot_figures(hpo: dict[str, Any], eval_data: dict[str, Any]) -> list[str]:
    """Generate 4 publication-grade 300-DPI PNG figures with Okabe-Ito colorblind-safe palette."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )
    created: list[str] = []

    # Figure 1: Equal-Budget Validation HPO + Hybrid Recall Alpha Sweep
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.4), dpi=300)
    r_hpo = hpo["routing_hpo"]
    local_hpo_keys = [
        ("bge_zero_shot_yaml_prototype", "BGE-small\nZero-Shot", C_TEAL),
        ("tfidf_logistic_regression", "TF-IDF +\nLogReg", C_BLUE),
        ("tfidf_calibrated_linear_svc", "TF-IDF +\nCalLinearSVC", C_ORANGE),
    ]
    for i, (key, _label, col) in enumerate(local_hpo_keys):
        f1s = [t["val_macro_f1"] for t in r_hpo[key]["trials"]]
        jitter = np.linspace(-0.14, 0.14, len(f1s))
        ax1.scatter(np.full(len(f1s), i) + jitter, f1s, color=col, alpha=0.55, s=20)
        best_v = max(f1s)
        ax1.scatter([i], [best_v], color=col, edgecolor="black", s=65, zorder=5)
        ax1.text(i, best_v + 0.03, f"{best_v:.3f}", ha="center", fontsize=8.3, fontweight="bold")
    xticks = [0, 1, 2]
    xlabels = [m[1] for m in local_hpo_keys]
    if "jev_live_typesafe_1_14" in r_hpo:
        jv = r_hpo["jev_live_typesafe_1_14"]["best_val_macro_f1"]
        xi = len(xticks)
        ax1.scatter([xi], [jv], color=C_PURPLE, edgecolor="black", s=75, marker="D", zorder=5)
        ax1.text(xi, jv + 0.03, f"{jv:.3f}", ha="center", fontsize=8.3, fontweight="bold")
        xticks.append(xi)
        xlabels.append("Jev-1.14\n(val n=160)")
    if "openrouter_llm_fallback_live" in r_hpo:
        lv = r_hpo["openrouter_llm_fallback_live"]["best_val_macro_f1"]
        xi = len(xticks)
        ax1.scatter([xi], [lv], color=C_VERMILION, edgecolor="black", s=75, marker="s", zorder=5)
        ax1.text(xi, lv + 0.03, f"{lv:.3f}", ha="center", fontsize=8.3, fontweight="bold")
        xticks.append(xi)
        xlabels.append("GPT-4o-mini\n(val n=160)")
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(xlabels, fontsize=7.6)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_ylabel("Validation Macro-F1")
    ax1.set_title("A. Equal-Budget Routing HPO & Val Calibration")

    ret_trials = hpo["retrieval_hpo"]["trials"]
    alphas = [t["alpha"] for t in ret_trials]
    h3 = [t["hit_at_3"] for t in ret_trials]
    h1 = [t["hit_at_1"] for t in ret_trials]
    ax2.plot(alphas, h3, marker="o", color=C_BLUE, linewidth=2, label="Hit@3")
    ax2.plot(alphas, h1, marker="s", color=C_ORANGE, linewidth=1.8, linestyle="--", label="Hit@1")
    ax2.axhline(0.85, color=C_VERMILION, linestyle=":", linewidth=1.4, label="Target (0.85)")
    for a, v in zip(alphas, h3, strict=True):
        ax2.text(a, v + 0.025, f"{v:.3f}", ha="center", fontsize=8)
    ax2.set_xticks(alphas)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel("Dense Weight α (0 = BM25, 1 = BGE-small)")
    ax2.set_ylabel("Validation Recall Rate (n=400)")
    ax2.set_title("B. Hybrid Retrieval Weight HPO")
    ax2.legend(loc="lower right", frameon=True, fontsize=8)
    fig.tight_layout()
    p1 = FIGURES_DIR / "fig1_hpo_validation.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    created.append(str(p1.relative_to(REPO_ROOT)))

    # Figure 2: Frozen Test (400) vs Real Twitter (50) Routing Macro-F1 with 95% CIs
    t400 = eval_data["routing_test_eval_400"]
    tw50 = eval_data["routing_twitter_50"]
    all_models = [
        ("jev_live", "Jev-1.14\n(Zero-Shot)"),
        ("openrouter_llm_fallback_live", "GPT-4o-mini\n(Fallback)"),
        ("bge_zero_shot_yaml_prototype", "BGE-small\n(Zero-Shot)"),
        ("tfidf_logistic_regression", "TF-IDF +\nLogReg"),
        ("tfidf_calibrated_linear_svc", "TF-IDF +\nCalSVC"),
    ]
    present = [(k, lbl) for k, lbl in all_models if k in t400 and k in tw50]
    x = np.arange(len(present))
    w = 0.35

    fig, ax = plt.subplots(figsize=(8.6, 3.5), dpi=300)
    f1_t = [t400[k]["macro_f1"] for k, _ in present]
    err_t_lo = [max(0.0, t400[k]["macro_f1"] - t400[k]["macro_f1_ci95"][0]) for k, _ in present]
    err_t_hi = [max(0.0, t400[k]["macro_f1_ci95"][1] - t400[k]["macro_f1"]) for k, _ in present]

    f1_tw = [tw50[k]["macro_f1"] for k, _ in present]
    err_tw_lo = [max(0.0, tw50[k]["macro_f1"] - tw50[k]["macro_f1_ci95"][0]) for k, _ in present]
    err_tw_hi = [max(0.0, tw50[k]["macro_f1_ci95"][1] - tw50[k]["macro_f1"]) for k, _ in present]

    b1 = ax.bar(
        x - w / 2, f1_t, w, yerr=[err_t_lo, err_t_hi], capsize=3.5,
        color=C_BLUE, label="Frozen Test Split (n=400, Tobi-Bueck)"
    )
    b2 = ax.bar(
        x + w / 2, f1_tw, w, yerr=[err_tw_lo, err_tw_hi], capsize=3.5,
        color=C_TEAL, label="Real Twitter Corpus (n=50, zero-shot transfer)"
    )
    for bar, hi_err in zip(b1, err_t_hi, strict=True):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + hi_err + 0.02, f"{h:.2f}",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold"
        )
    for bar, hi_err in zip(b2, err_tw_hi, strict=True):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + hi_err + 0.02, f"{h:.2f}",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold"
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in present])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Macro-F1 (with bootstrap 95% CI)")
    ax.set_title("Routing Macro-F1: Frozen Synthetic Test vs. Real Twitter Complaints")
    ax.legend(loc="upper right", frameon=True, fontsize=8.2)
    fig.tight_layout()
    p2 = FIGURES_DIR / "fig2_routing_comparison.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    created.append(str(p2.relative_to(REPO_ROOT)))

    # Figure 3: Selective Accuracy Above vs Below Confidence Gate tau_route
    fig, ax = plt.subplots(figsize=(8.6, 3.3), dpi=300)
    above_v = [t400[k]["acc_above_tau"] or 0.0 for k, _ in present]
    below_v = [t400[k]["acc_below_tau"] or 0.0 for k, _ in present]
    covs = [t400[k]["coverage"] * 100.0 for k, _ in present]
    taus = [t400[k]["tau_route"] for k, _ in present]

    b_hi = ax.bar(x - w / 2, above_v, w, color=C_TEAL, label="Auto-Routed (conf ≥ τ)")
    b_lo = ax.bar(x + w / 2, below_v, w, color=C_GRAY, label="Review Queue (conf < τ)")
    for i, bar in enumerate(b_hi):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + 0.02,
            f"{h:.2f}\n({covs[i]:.0f}%)", ha="center", va="bottom", fontsize=7.8
        )
    for bar in b_lo:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}",
            ha="center", va="bottom", fontsize=7.8
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{lbl.replace(chr(10), ' ')}\n(τ={taus[i]:.2f})" for i, (_, lbl) in enumerate(present)]
    )
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Queue Accuracy (Frozen test_eval_400)")
    ax.set_title("Confidence Gate Validation: Auto-Routed Accuracy vs. Review Queue")
    ax.legend(loc="upper left", frameon=True, fontsize=8.4)
    fig.tight_layout()
    p3 = FIGURES_DIR / "fig3_selective_accuracy.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    created.append(str(p3.relative_to(REPO_ROOT)))

    # Figure 4: Draft Checks Breakdown (policy_rules.py vs Jev alone vs Combined)
    dc = eval_data["draft_checks_120"]
    cats = [
        "ignores_issue",
        "policy_semantic",
        "policy_numeric",
        "misses_missing_info",
        "inappropriate_tone",
    ]
    cat_labels = [
        "Ignores\nIssue",
        "Policy\nSemantic",
        "Policy\nNumeric",
        "Misses\nInfo",
        "Rude\nTone",
        "Good Drafts\n(FPR ↓)",
    ]
    det_vals = [dc["deterministic_policy_guard_only"]["by_category_tpr"][c] for c in cats] + [
        dc["deterministic_policy_guard_only"]["good_false_alarm_fpr"]
    ]
    mod_vals = [dc["model_only"]["by_category_tpr"][c] for c in cats] + [
        dc["model_only"]["good_false_alarm_fpr"]
    ]
    comb_vals = [dc["combined_checker"]["by_category_tpr"][c] for c in cats] + [
        dc["combined_checker"]["good_false_alarm_fpr"]
    ]
    xc = np.arange(len(cat_labels))
    w3 = 0.26
    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=300)
    b_det = ax.bar(xc - w3, det_vals, w3, color=C_ORANGE, label="policy_rules.py only")
    m_lbl = "Live Jev-1.14 only" if dc["is_live_api"] else "Offline Stub only"
    c_lbl = (
        "Live Jev-1.14 + policy_rules.py"
        if dc["is_live_api"]
        else "Offline Stub + policy_rules.py"
    )
    b_mod = ax.bar(xc, mod_vals, w3, color=C_PURPLE, label=m_lbl)
    b_cmb = ax.bar(xc + w3, comb_vals, w3, color=C_BLUE, label=c_lbl)
    for bar_group in (b_det, b_mod, b_cmb):
        for bar in bar_group:
            h = bar.get_height()
            if abs(h - 0.75) < 0.04:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h - 0.07,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="white",
                    fontweight="bold",
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.02,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                )
    ax.axhline(0.80, color=C_TEAL, linestyle="--", linewidth=1.3, label="Flawed TPR target (≥0.80)")
    ax.axhline(0.10, color=C_VERMILION, linestyle=":", linewidth=1.3, label="Good FPR cap (≤0.10)")
    ax.set_xticks(xc)
    ax.set_xticklabels(cat_labels)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Flag Rate (TPR on Flawed / FPR on Good)")
    ax.set_title("Draft Verification Benchmark (n=120: 60 Flawed / 60 Good)", pad=44)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=True,
        fontsize=7.8,
        ncol=3,
    )
    fig.tight_layout()
    p4 = FIGURES_DIR / "fig4_draft_checks_breakdown.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    created.append(str(p4.relative_to(REPO_ROOT)))

    return created


def run_frozen_eval(
    *,
    live: bool = False,
    max_budget_usd: float = 10.00,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    ensure_processed_splits(seed=seed)
    hpo_path = RESULTS_DIR / "hpo_runs.json"
    if not hpo_path.exists():
        raise FileNotFoundError(f"{hpo_path} not found; run eval/hpo_baselines.py first.")
    hpo = json.loads(hpo_path.read_text(encoding="utf-8"))

    case_store = load_jsonl(PROCESSED_DIR / "case_store.jsonl")
    val_rows = load_jsonl(PROCESSED_DIR / "val.jsonl")
    test_eval_400 = load_jsonl(PROCESSED_DIR / "test_eval_400.jsonl")
    twitter_50 = load_jsonl(REPO_ROOT / "data" / "twitter_50_labelled.jsonl")
    draft_120 = load_jsonl(REPO_ROOT / "data" / "draft_checks_120.jsonl")

    client = TaxonomyRegistry(REPO_ROOT / "configs" / "clients").get("acme_support")
    queues = client.queue_ids
    embed_cache = get_or_build_bge_cache(case_store, val_rows, test_eval_400, twitter_50)

    x_train = [ticket_text(r) for r in case_store]
    y_train = [str(r["queue"]) for r in case_store]

    # Fit winning sklearn pipelines once on case_store
    fitted_pipes: dict[str, Any] = {}
    for model_key in ("tfidf_logistic_regression", "tfidf_calibrated_linear_svc"):
        m_cfg = hpo["routing_hpo"][model_key]["best_config"]
        pipe = build_trained_pipeline(model_key, m_cfg, seed=seed)
        pipe.fit(x_train, y_train)
        fitted_pipes[model_key] = pipe

    bge_cfg = hpo["routing_hpo"]["bge_zero_shot_yaml_prototype"]["best_config"]
    proto_vecs = bge_embed_texts(build_prototype_texts(client, bge_cfg["template"]))

    def _eval_local_models(
        rows: list[dict[str, Any]],
        vecs: np.ndarray,
        label_key: str,
    ) -> dict[str, Any]:
        y_true = [str(r[label_key]) for r in rows]
        x_eval = [ticket_text(r) for r in rows]
        out: dict[str, Any] = {}

        lats_bge: list[float] = []
        preds_bge: list[str] = []
        confs_bge: list[float] = []
        for i in range(len(rows)):
            t0 = time.perf_counter()
            sims = vecs[i : i + 1] @ proto_vecs.T
            probs = softmax_rows(sims, temperature=float(bge_cfg["temperature"]))[0]
            best_idx = int(np.argmax(probs))
            lats_bge.append((time.perf_counter() - t0) * 1000.0)
            preds_bge.append(queues[best_idx])
            confs_bge.append(float(probs[best_idx]))
        out["bge_zero_shot_yaml_prototype"] = compute_routing_metrics(
            y_true,
            preds_bge,
            np.asarray(confs_bge, dtype=float),
            float(bge_cfg["tau_route"]),
            lats_bge,
            0.0,
            queues,
            seed=seed,
        )

        for model_key, pipe in fitted_pipes.items():
            m_cfg = hpo["routing_hpo"][model_key]["best_config"]
            lats: list[float] = []
            preds: list[str] = []
            confs: list[float] = []
            classes = list(pipe.named_steps["clf"].classes_)
            for text_item in x_eval:
                t0 = time.perf_counter()
                probs = pipe.predict_proba([text_item])[0]
                idx = int(np.argmax(probs))
                lats.append((time.perf_counter() - t0) * 1000.0)
                preds.append(str(classes[idx]))
                confs.append(float(probs[idx]))
            out[model_key] = compute_routing_metrics(
                y_true,
                preds,
                np.asarray(confs, dtype=float),
                float(m_cfg["tau_route"]),
                lats,
                0.0,
                queues,
                seed=seed,
            )
        return out

    print("1/4 Evaluating 3 local models on frozen test_eval_400 (n=400) & twitter_50 (n=50)...")
    routing_test_400 = _eval_local_models(test_eval_400, embed_cache["test_eval_400"], "queue")
    routing_twitter_50 = _eval_local_models(twitter_50, embed_cache["twitter_50"], "expected_queue")

    live_spend_usd = float(hpo.get("live_hpo_spend_usd", 0.0))
    jev_live_client: JevDecisionModel | None = None
    jev_tau_route = client.confidence_threshold
    jev_tau_check = client.draft_check_threshold
    if "jev_live_typesafe_1_14" in hpo["routing_hpo"]:
        jev_cfg = hpo["routing_hpo"]["jev_live_typesafe_1_14"]["best_config"]
        jev_tau_route = float(jev_cfg["tau_route"])
        jev_tau_check = float(jev_cfg["tau_check"])
    llm_tau_route = 0.70
    if "openrouter_llm_fallback_live" in hpo["routing_hpo"]:
        llm_tau_route = float(
            hpo["routing_hpo"]["openrouter_llm_fallback_live"]["best_config"]["tau_route"]
        )

    if live:
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key or api_key == "your_key_here":
            raise RuntimeError("--live requested but OPENROUTER_API_KEY is missing or placeholder.")
        jev_live_client = JevDecisionModel(
            api_key=api_key, model_id="typesafe/jev-1.14", max_retries=4
        )
        llm_live_client = OpenRouterDraftLLM(
            api_key=api_key, model_id="openai/gpt-4o-mini", max_retries=4
        )

        print(
            f"2/4 Evaluating LIVE Jev (tau={jev_tau_route}) + GPT-4o-mini (tau={llm_tau_route}) "
            f"on frozen test_eval_400..."
        )
        live_400 = evaluate_live_providers(
            test_eval_400,
            client,
            jev_live_client,
            llm_live_client,
            tau_route=jev_tau_route,
            llm_tau_route=llm_tau_route,
            max_budget_usd=max(0.0, max_budget_usd - live_spend_usd),
            max_workers=8,
            seed=seed,
        )
        live_spend_usd += live_400.pop("total_live_spend_usd")
        routing_test_400.update(live_400)

        print("    Evaluating LIVE Jev + GPT-4o-mini on real twitter_50...")
        live_50 = evaluate_live_providers(
            twitter_50,
            client,
            jev_live_client,
            llm_live_client,
            tau_route=jev_tau_route,
            llm_tau_route=llm_tau_route,
            max_budget_usd=max(0.0, max_budget_usd - live_spend_usd),
            max_workers=8,
            seed=seed,
        )
        live_spend_usd += live_50.pop("total_live_spend_usd")
        routing_twitter_50.update(live_50)

    # Recall evaluation on frozen test_eval_400
    best_alpha = float(hpo["retrieval_hpo"]["best_alpha"])
    recall_alphas = sorted({0.0, best_alpha, 1.0})
    print(f"3/4 Evaluating Recall Hit@3 on frozen test_eval_400 for alpha in {recall_alphas}...")
    recall_rows = evaluate_hybrid_retrieval(
        case_store,
        embed_cache["case_store"],
        test_eval_400,
        embed_cache["test_eval_400"],
        recall_alphas,
    )
    store_queues = [str(r["queue"]) for r in case_store]
    bm25 = BM25Okapi(
        [tokenize_for_retrieval(f"{r['subject']} {r['body']} {r['queue']}") for r in case_store]
    )
    dense_mat = np.clip(
        (embed_cache["test_eval_400"] @ embed_cache["case_store"].T + 1.0) / 2.0, 0.0, 1.0
    )
    lex_mat = np.zeros_like(dense_mat)
    for i, qr in enumerate(test_eval_400):
        sc = np.asarray(
            bm25.get_scores(tokenize_for_retrieval(f"{qr['subject']} {qr['body']}")),
            dtype=np.float32,
        )
        m = float(np.max(sc)) if sc.size else 0.0
        if m > 0.0:
            lex_mat[i] = sc / m
    for row_rec in recall_rows:
        alpha = float(row_rec["alpha"])
        blended = alpha * dense_mat + (1.0 - alpha) * lex_mat
        top3 = np.argpartition(-blended, kth=3, axis=1)[:, :3]
        hits3 = [
            int(str(test_eval_400[i]["queue"]) in [store_queues[j] for j in top3[i]])
            for i in range(len(test_eval_400))
        ]
        row_rec["hit_at_3_ci95"] = list(bootstrap_binary_ci(hits3, seed=seed))
        row_rec["is_selected_alpha"] = alpha == best_alpha

    # Draft checks evaluation on data/draft_checks_120.jsonl (+ optional boundary stress set)
    print(f"4/4 Evaluating draft_checks_120.jsonl (live={live}, tau_check={jev_tau_check})...")
    draft_checks_res = evaluate_draft_checks(
        draft_120,
        client,
        jev_live=jev_live_client,
        tau_check=jev_tau_check,
        max_budget_usd=max(0.0, max_budget_usd - live_spend_usd),
        max_workers=8,
    )
    live_spend_usd += float(draft_checks_res["total_cost_usd"])

    boundary_path = REPO_ROOT / "data" / "draft_checks_boundary_40.jsonl"
    boundary_checks_res: dict[str, Any] | None = None
    if boundary_path.exists():
        boundary_40 = load_jsonl(boundary_path)
        print(
            f"    Evaluating draft_checks_boundary_40.jsonl (live={live}, "
            f"tau_check={jev_tau_check})..."
        )
        boundary_checks_res = evaluate_draft_checks(
            boundary_40,
            client,
            jev_live=jev_live_client,
            tau_check=jev_tau_check,
            max_budget_usd=max(0.0, max_budget_usd - live_spend_usd),
            max_workers=8,
        )
        live_spend_usd += float(boundary_checks_res["total_cost_usd"])

    eval_summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "git_commit_before_run": git_head_sha(),
        "seed": seed,
        "live_api_executed": live,
        "live_api_status": (
            "Full live OpenRouter Jev (typesafe/jev-1.14) + OpenRouter LLM (openai/gpt-4o-mini) "
            "evaluated alongside local models."
            if live
            else "Local $0 evaluation only; run with `--live` once OPENROUTER_API_KEY is exported."
        ),
        "total_live_api_spend_usd": round(live_spend_usd, 6),
        "hpo_live_spend_usd": round(float(hpo.get("live_hpo_spend_usd", 0.0)), 6),
        "embedding_model": BGE_MODEL_NAME,
        "routing_test_eval_400": routing_test_400,
        "routing_twitter_50": routing_twitter_50,
        "recall_test_eval_400": {
            "selected_alpha": best_alpha,
            "comparisons": recall_rows,
        },
        "draft_checks_120": draft_checks_res,
        "draft_checks_boundary_40": boundary_checks_res,
        "user_study_status": {
            "harness_verified": True,
            "live_classmate_pilot_completed": False,
            "note": (
                "Counterbalanced /study UI and eval/score_user_study.py are implemented and "
                "verified on synthetic test fixtures; zero classmate data fabricated."
            ),
        },
    }

    figures = _plot_figures(hpo, eval_summary)
    eval_summary["figures"] = figures

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "eval_summary.json").write_text(
        json.dumps(eval_summary, indent=2) + "\n", encoding="utf-8"
    )

    routing_csv: list[dict[str, Any]] = []
    for ds_name, blob in (("test_eval_400", routing_test_400), ("twitter_50", routing_twitter_50)):
        for m_name, m in blob.items():
            routing_csv.append(
                {
                    "dataset": ds_name,
                    "model": m_name,
                    "n": m["n"],
                    "accuracy": m["accuracy"],
                    "accuracy_ci95_lo": m["accuracy_ci95"][0],
                    "accuracy_ci95_hi": m["accuracy_ci95"][1],
                    "macro_f1": m["macro_f1"],
                    "macro_f1_ci95_lo": m["macro_f1_ci95"][0],
                    "macro_f1_ci95_hi": m["macro_f1_ci95"][1],
                    "tau_route": m["tau_route"],
                    "coverage": m["coverage"],
                    "acc_above_tau": m["acc_above_tau"],
                    "acc_below_tau": m["acc_below_tau"],
                    "p50_latency_ms": m["p50_latency_ms"],
                    "p95_latency_ms": m["p95_latency_ms"],
                    "cost_per_ticket_usd": m["cost_per_ticket_usd"],
                    "total_cost_usd": m["total_cost_usd"],
                }
            )
    with (RESULTS_DIR / "routing_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(routing_csv[0].keys()))
        w.writeheader()
        w.writerows(routing_csv)

    per_q_csv: list[dict[str, Any]] = []
    for q in queues:
        row_q: dict[str, Any] = {"queue": q}
        for m_name, m in routing_test_400.items():
            row_q[f"test400_{m_name}"] = m["per_queue_f1"][q]
        for m_name, m in routing_twitter_50.items():
            row_q[f"twitter50_{m_name}"] = m["per_queue_f1"][q]
        per_q_csv.append(row_q)
    with (RESULTS_DIR / "per_queue_f1.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_q_csv[0].keys()))
        w.writeheader()
        w.writerows(per_q_csv)

    with (RESULTS_DIR / "recall_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recall_rows[0].keys()))
        w.writeheader()
        w.writerows(recall_rows)

    dc_rows = []
    for cat, val in sorted(draft_checks_res["combined_checker"]["by_category_tpr"].items()):
        dc_rows.append(
            {
                "slice": cat,
                "metric": "flawed_tpr",
                "policy_rules_only": draft_checks_res["deterministic_policy_guard_only"][
                    "by_category_tpr"
                ][cat],
                "model_only": draft_checks_res["model_only"]["by_category_tpr"][cat],
                "combined_checker": val,
                "mode": draft_checks_res["mode"],
            }
        )
    dc_rows.append(
        {
            "slice": "good_drafts_60",
            "metric": "false_alarm_fpr",
            "policy_rules_only": draft_checks_res["deterministic_policy_guard_only"][
                "good_false_alarm_fpr"
            ],
            "model_only": draft_checks_res["model_only"]["good_false_alarm_fpr"],
            "combined_checker": draft_checks_res["combined_checker"]["good_false_alarm_fpr"],
            "mode": draft_checks_res["mode"],
        }
    )
    with (RESULTS_DIR / "draft_checks_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dc_rows[0].keys()))
        w.writeheader()
        w.writerows(dc_rows)

    print(
        f"Frozen evaluation complete! Total live spend: ${live_spend_usd:.4f} | "
        f"Draft checks TPR={draft_checks_res['combined_checker']['overall_flawed_tpr']:.3f}, "
        f"FPR={draft_checks_res['combined_checker']['good_false_alarm_fpr']:.3f} | "
        f"Figures: {figures}"
    )
    return eval_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen eval on test splits & benchmarks.")
    parser.add_argument("--live", action="store_true", help="Run live OpenRouter Jev & LLM eval.")
    parser.add_argument(
        "--replot-only",
        action="store_true",
        help="Regenerate figures from saved hpo_runs.json and eval_summary.json.",
    )
    parser.add_argument("--max-budget-usd", type=float, default=10.00)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.replot_only:
        hpo = json.loads((RESULTS_DIR / "hpo_runs.json").read_text(encoding="utf-8"))
        eval_data = json.loads((RESULTS_DIR / "eval_summary.json").read_text(encoding="utf-8"))
        figs = _plot_figures(hpo, eval_data)
        print(f"Replotted figures: {figs}")
        return
    run_frozen_eval(live=args.live, max_budget_usd=args.max_budget_usd, seed=args.seed)


if __name__ == "__main__":
    main()
