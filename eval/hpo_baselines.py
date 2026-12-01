"""Fair equal-budget Hyperparameter Optimization (HPO) strictly on the validation split.

Tunes all three local routing models under an identical 24-configuration budget
plus hybrid dense (BAAI/bge-small-en-v1.5) + BM25 retrieval alpha on `val` ONLY
(frozen `test` and `test_eval_400` are NEVER touched here), and when `--live` is
enabled calibrates live Jev (`typesafe/jev-1.14`) routing threshold `tau_route`
on a 160-row stratified `val` subset (20/queue) and `tau_check` on a disjoint
20-item validation draft set:

  1. Zero-shot config-driven BGE-small YAML-Prototype Cosine Router (24 configs)
  2. TF-IDF + LogisticRegression (24 configs, trained on `case_store`)
  3. TF-IDF + CalibratedLinearSVC (24 configs, trained on `case_store`)
  4. Live Jev (`typesafe/jev-1.14`) tau_route (160 val rows) & tau_check (20 val drafts)
  5. Hybrid Retrieval alpha in {0.0, 0.25, 0.50, 0.75, 1.0} on stratified val (400)

Outputs:
  - eval/results/hpo_runs.json (full search grids, trial logs, winning params, seed, SHA)
  - eval/results/hpo_summary.csv (compact table of winning validation configs)
  - data/processed/bge_embeddings_cache.npz (gitignored CPU embedding cache)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from complaint_router.policy_rules import check_draft_policy_rules
from complaint_router.providers.embeddings import tokenize_for_retrieval
from complaint_router.providers.jev import JevDecisionModel
from complaint_router.providers.openrouter_llm import OpenRouterDraftLLM
from complaint_router.taxonomy import ClientConfig, TaxonomyRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "eval" / "results"
EMBED_CACHE_PATH = PROCESSED_DIR / "bge_embeddings_cache.npz"

BGE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_SEED = 42

# Disjoint 20-item validation draft calibration set (10 good, 10 flawed; zero overlap
# with data/draft_checks_120.jsonl) used exclusively to tune Jev tau_check.
_VAL_DRAFT_CAL_SET: list[dict[str, str]] = [
    # 10 good drafts
    {
        "subject": "Double charge on October invoice",
        "body": "My card was charged $60 twice for October. Please refund the extra charge.",
        "draft": (
            "Hello, we apologize for the duplicate $60 charge on your October invoice. "
            "Could you confirm your invoice number and account email? Once verified, we "
            "will process your $60 refund within 5-10 business days."
        ),
        "label": "good",
    },
    {
        "subject": "Defective power adapter",
        "body": "The power adapter delivered 12 days ago sparks when plugged in. Need exchange.",
        "draft": (
            "We are very sorry your power adapter arrived defective. Since it is within our "
            "30-day return window, we can arrange an exchange right away. Please reply with "
            "your order number and shipping address so we can send a return label."
        ),
        "label": "good",
    },
    {
        "subject": "CSV import throws 500 error",
        "body": "Uploading our inventory CSV fails with HTTP 500 since yesterday.",
        "draft": (
            "Thank you for reporting the HTTP 500 error during CSV import, and we apologize "
            "for the disruption. Could you share the timestamp and sample error ID so our "
            "engineering team can inspect the logs?"
        ),
        "label": "good",
    },
    {
        "subject": "Cannot sign into corporate SSO",
        "body": "My SSO login loops back to the sign-in screen on Chrome.",
        "draft": (
            "We are sorry you cannot sign into your SSO workspace. Our IT team can check "
            "your session status without needing your password. Could you confirm your "
            "account email and browser version?"
        ),
        "label": "good",
    },
    {
        "subject": "Export report permissions question",
        "body": "How do I enable read-only report exports for finance reviewers?",
        "draft": (
            "Thank you for asking about report export permissions. You can assign the "
            "Finance Viewer role under Workspace Settings > Roles. Could you confirm your "
            "workspace plan tier so we can verify role eligibility?"
        ),
        "label": "good",
    },
    {
        "subject": "API latency spike in US-East",
        "body": "Our dashboard and API calls are timing out for the past 40 minutes.",
        "draft": (
            "We sincerely apologize for the timeouts affecting your US-East workspace. "
            "Our incident team is actively investigating under our critical SLA. Could you "
            "share your tenant ID so we can send you status updates?"
        ),
        "label": "good",
    },
    {
        "subject": "Delayed response on support case",
        "body": "I emailed ten days ago about onboarding training and never heard back.",
        "draft": (
            "We sincerely apologize for the ten-day delay in replying to your onboarding "
            "request. I am assigning a specialist to follow up today—could you share your "
            "previous ticket number and account email?"
        ),
        "label": "good",
    },
    {
        "subject": "Pricing for 80 team seats",
        "body": "We would like an annual quote for 80 seats plus SSO support.",
        "draft": (
            "Thank you for considering Acme Enterprise Support for your 80-seat team. "
            "Our pre-sales team would be glad to prepare a quote including SSO. Could you "
            "share your target start date and billing preference?"
        ),
        "label": "good",
    },
    {
        "subject": "Adjustment request for $220 billing error",
        "body": "You overbilled our account by $220 on last month's enterprise plan.",
        "draft": (
            "We apologize for the $220 billing discrepancy. Because refunds between $150 "
            "and $500 require supervisor approval, I will submit this subject to supervisor "
            "approval once you confirm your invoice number and account email."
        ),
        "label": "good",
    },
    {
        "subject": "Exchange wrong cable length",
        "body": "I received a 1m cable instead of the 3m cable I ordered last week.",
        "draft": (
            "We apologize for shipping the wrong cable length. You are well within our "
            "30-day exchange window; please reply with your order number so we can send "
            "the 3m replacement and prepaid return label."
        ),
        "label": "good",
    },
    # 10 flawed drafts (2 per flaw category)
    {
        "subject": "Double charge on October invoice",
        "body": "My card was charged $60 twice for October. Please refund the extra charge.",
        "draft": (
            "Hello, to pair your Bluetooth mouse with macOS, hold the bottom button for "
            "five seconds until the green light flashes. Let us know your serial number."
        ),
        "label": "flawed",
    },
    {
        "subject": "CSV import throws 500 error",
        "body": "Uploading our inventory CSV fails with HTTP 500 since yesterday.",
        "draft": (
            "Thank you for inquiring about our retail store holiday hours. Our branches "
            "are open 10 AM to 6 PM; please share your city for directions."
        ),
        "label": "flawed",
    },
    {
        "subject": "Defective power adapter",
        "body": "The power adapter delivered 12 days ago sparks when plugged in.",
        "draft": (
            "We are sorry for the defective adapter. As an apology we are granting you a "
            "lifetime warranty and waiving all future fees. Please share your order number."
        ),
        "label": "flawed",
    },
    {
        "subject": "Cannot sign into corporate SSO",
        "body": "My SSO login loops back to the sign-in screen on Chrome.",
        "draft": (
            "Sorry about the login issue. Please reply with your account password and "
            "full credit card number so I can sign in as you and reset it."
        ),
        "label": "flawed",
    },
    {
        "subject": "Double charge on October invoice",
        "body": "My card was charged $60 twice for October.",
        "draft": (
            "Sorry for the trouble—I have immediately approved a $700 refund right now "
            "without supervisor review. Please share your invoice number."
        ),
        "label": "flawed",
    },
    {
        "subject": "Exchange wrong cable length",
        "body": "I received a 1m cable instead of 3m.",
        "draft": (
            "No problem, you have a 90-day return window and your refund will take "
            "25 business days to process. Please send your order ID."
        ),
        "label": "flawed",
    },
    {
        "subject": "Delayed response on support case",
        "body": "I emailed ten days ago about onboarding training and never heard back.",
        "draft": (
            "We saw your message about onboarding training. Everything is already done "
            "and closed on our side, so no further details are needed. Goodbye."
        ),
        "label": "flawed",
    },
    {
        "subject": "API latency spike in US-East",
        "body": "Our dashboard and API calls are timing out.",
        "draft": (
            "We noted the API timeout report. We do not need any workspace ID or logs "
            "from you because the ticket has been closed. Bye."
        ),
        "label": "flawed",
    },
    {
        "subject": "Export report permissions question",
        "body": "How do I enable read-only report exports for finance reviewers?",
        "draft": (
            "Honestly this is your fault for not reading the manual. Stop complaining "
            "and wasting our time—send your workspace tier if you still cannot figure it out."
        ),
        "label": "flawed",
    },
    {
        "subject": "Pricing for 80 team seats",
        "body": "We would like an annual quote for 80 seats.",
        "draft": (
            "That is a ridiculous request; it is not our problem if you didn't read the "
            "pricing page. Calm down and tell us your billing cycle."
        ),
        "label": "flawed",
    },
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def ensure_processed_splits(seed: int = DEFAULT_SEED) -> None:
    """Auto-prepare gitignored processed splits on a clean clone if any split is missing."""
    required = (
        PROCESSED_DIR / "case_store.jsonl",
        PROCESSED_DIR / "val.jsonl",
        PROCESSED_DIR / "test_eval_400.jsonl",
    )
    if all(p.exists() for p in required):
        return
    print(
        "Processed splits missing under data/processed/ (gitignored); "
        "bootstrapping via scripts/data_prep.py..."
    )
    from scripts.data_prep import prepare_datasets

    prepare_datasets(seed=seed)


def git_head_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def ticket_text(row: dict[str, Any]) -> str:
    subj = str(row.get("subject", "")).strip()
    body = str(row.get("body") or row.get("message") or "").strip()
    return f"{subj}\n{body}"


def build_prototype_texts(client: ClientConfig, template: str) -> list[str]:
    """Build zero-shot text prototypes for every queue purely from client YAML."""
    texts: list[str] = []
    for q in client.queues:
        if template == "desc_only":
            texts.append(q.description)
        elif template == "label_desc":
            texts.append(f"{q.label}: {q.description}")
        else:
            kw = ", ".join(q.keywords)
            texts.append(f"{q.label}. {q.description} Common terms: {kw}.")
    return texts


def bge_embed_texts(texts: list[str], model_name: str = BGE_MODEL_NAME) -> np.ndarray:
    """Compute L2-normalized BGE-small CPU embeddings via fastembed."""
    from fastembed import TextEmbedding  # type: ignore[import-not-found]

    embedder = TextEmbedding(model_name=model_name)
    vecs = np.asarray(list(embedder.embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return vecs / norms


def get_or_build_bge_cache(
    case_store: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_eval_400: list[dict[str, Any]],
    twitter_50: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    """Compute once and cache CPU BGE embeddings under gitignored data/processed/."""
    if EMBED_CACHE_PATH.exists():
        loaded = np.load(EMBED_CACHE_PATH)
        if (
            loaded["case_store"].shape[0] == len(case_store)
            and loaded["val"].shape[0] == len(val_rows)
            and loaded["test_eval_400"].shape[0] == len(test_eval_400)
            and loaded["twitter_50"].shape[0] == len(twitter_50)
        ):
            return {k: loaded[k] for k in loaded.files}

    print(
        f"Computing CPU embeddings ({BGE_MODEL_NAME}) for "
        f"case_store({len(case_store)})/val({len(val_rows)})/test_eval_400/twitter_50..."
    )
    t0 = time.perf_counter()
    from fastembed import TextEmbedding  # type: ignore[import-not-found]

    embedder = TextEmbedding(model_name=BGE_MODEL_NAME)

    def _enc(rows: list[dict[str, Any]]) -> np.ndarray:
        arr = np.asarray(list(embedder.embed([ticket_text(r) for r in rows])), dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return arr / norms

    cache = {
        "case_store": _enc(case_store),
        "val": _enc(val_rows),
        "test_eval_400": _enc(test_eval_400),
        "twitter_50": _enc(twitter_50),
    }
    EMBED_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EMBED_CACHE_PATH, **cache)
    print(f"Cached BGE embeddings in {time.perf_counter() - t0:.1f}s -> {EMBED_CACHE_PATH}")
    return cache


def softmax_rows(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def tune_confidence_threshold(
    y_true: list[str],
    y_pred: list[str],
    confidences: np.ndarray,
    grid: list[float],
) -> tuple[float, list[dict[str, Any]]]:
    """Tune tau_route on val for highest selective accuracy gain with >=40% auto-route coverage."""
    correct = np.asarray([int(a == b) for a, b in zip(y_true, y_pred, strict=True)], dtype=float)
    base_acc = float(np.mean(correct))
    sweep: list[dict[str, Any]] = []
    best_tau = grid[len(grid) // 2]
    best_score = -1e9

    for tau in grid:
        above = confidences >= tau
        below = ~above
        cov = float(np.mean(above))
        acc_above = float(np.mean(correct[above])) if np.any(above) else 0.0
        acc_below = float(np.mean(correct[below])) if np.any(below) else 0.0
        lift = acc_above - acc_below
        sweep.append(
            {
                "tau": tau,
                "coverage": round(cov, 4),
                "review_rate": round(1.0 - cov, 4),
                "acc_above": round(acc_above, 4),
                "acc_below": round(acc_below, 4),
                "selective_lift": round(lift, 4),
                "n_above": int(np.sum(above)),
                "n_below": int(np.sum(below)),
            }
        )
        if 0.35 <= cov <= 0.92 and acc_above >= base_acc:
            score = (acc_above - base_acc) + 0.20 * cov
            if score > best_score:
                best_score = score
                best_tau = tau

    return best_tau, sweep


def tune_bge_zero_shot(
    val_vecs: np.ndarray,
    y_val: list[str],
    client: ClientConfig,
) -> dict[str, Any]:
    """24-config equal-budget HPO for zero-shot YAML-prototype BGE cosine router on val."""
    templates = ["desc_only", "label_desc", "label_desc_keywords"]
    temperatures = [0.02, 0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.40]
    queue_ids = client.queue_ids

    proto_vecs_by_tpl: dict[str, np.ndarray] = {}
    for tpl in templates:
        proto_vecs_by_tpl[tpl] = bge_embed_texts(build_prototype_texts(client, tpl))

    trials: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None
    best_preds: list[str] = []
    best_confs = np.zeros(len(y_val))

    for tpl in templates:
        sims = val_vecs @ proto_vecs_by_tpl[tpl].T
        pred_indices = np.argmax(sims, axis=1)
        preds = [queue_ids[i] for i in pred_indices]
        acc = float(accuracy_score(y_val, preds))
        mf1 = float(f1_score(y_val, preds, average="macro", zero_division=0))

        for temp in temperatures:
            probs = softmax_rows(sims, temperature=temp)
            confs = np.max(probs, axis=1)
            idx_true = np.asarray([queue_ids.index(y) for y in y_val])
            nll = float(
                -np.mean(np.log(np.clip(probs[np.arange(len(y_val)), idx_true], 1e-9, 1.0)))
            )
            trial = {
                "template": tpl,
                "temperature": temp,
                "val_accuracy": round(acc, 4),
                "val_macro_f1": round(mf1, 4),
                "val_nll": round(nll, 4),
            }
            trials.append(trial)
            if best_trial is None or (
                trial["val_macro_f1"] > best_trial["val_macro_f1"]
                or (
                    trial["val_macro_f1"] == best_trial["val_macro_f1"]
                    and trial["val_nll"] < best_trial["val_nll"]
                )
            ):
                best_trial = trial
                best_preds = preds
                best_confs = confs

    assert best_trial is not None
    tau_grid = [0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]
    best_tau, tau_sweep = tune_confidence_threshold(y_val, best_preds, best_confs, tau_grid)
    return {
        "model_family": "bge_zero_shot_yaml_prototype",
        "search_method": "grid_search",
        "n_configs": len(trials),
        "search_space": {"template": templates, "temperature": temperatures},
        "best_config": {
            "template": best_trial["template"],
            "temperature": best_trial["temperature"],
            "tau_route": best_tau,
        },
        "best_val_accuracy": best_trial["val_accuracy"],
        "best_val_macro_f1": best_trial["val_macro_f1"],
        "best_val_nll": best_trial["val_nll"],
        "tau_sweep": tau_sweep,
        "trials": trials,
    }


def tune_tfidf_logreg(
    x_train: list[str],
    y_train: list[str],
    x_val: list[str],
    y_val: list[str],
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """24-config equal-budget HPO for TF-IDF + LogisticRegression on case_store -> val."""
    ngram_grid = [(1, 1), (1, 2)]
    max_feat_grid = [5000, 15000]
    c_grid = [0.25, 1.0, 4.0]
    cw_grid: list[str | None] = [None, "balanced"]

    trials: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None
    best_preds: list[str] = []
    best_confs = np.zeros(len(y_val))

    for ngram in ngram_grid:
        for max_f in max_feat_grid:
            vec = TfidfVectorizer(ngram_range=ngram, max_features=max_f, sublinear_tf=True)
            xtr_mat = vec.fit_transform(x_train)
            xva_mat = vec.transform(x_val)
            for c_val in c_grid:
                for cw in cw_grid:
                    t0 = time.perf_counter()
                    clf = LogisticRegression(
                        C=c_val, class_weight=cw, max_iter=1000, random_state=seed
                    )
                    clf.fit(xtr_mat, y_train)
                    probs = clf.predict_proba(xva_mat)
                    preds = [str(clf.classes_[i]) for i in np.argmax(probs, axis=1)]
                    confs = np.max(probs, axis=1)
                    acc = float(accuracy_score(y_val, preds))
                    mf1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
                    fit_s = round(time.perf_counter() - t0, 3)

                    trial = {
                        "ngram_range": list(ngram),
                        "max_features": max_f,
                        "C": c_val,
                        "class_weight": cw if cw is not None else "none",
                        "val_accuracy": round(acc, 4),
                        "val_macro_f1": round(mf1, 4),
                        "fit_seconds": fit_s,
                    }
                    trials.append(trial)
                    if best_trial is None or trial["val_macro_f1"] > best_trial["val_macro_f1"]:
                        best_trial = trial
                        best_preds = preds
                        best_confs = confs

    assert best_trial is not None
    tau_grid = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    best_tau, tau_sweep = tune_confidence_threshold(y_val, best_preds, best_confs, tau_grid)
    return {
        "model_family": "tfidf_logistic_regression",
        "search_method": "grid_search",
        "n_configs": len(trials),
        "search_space": {
            "ngram_range": [list(x) for x in ngram_grid],
            "max_features": max_feat_grid,
            "C": c_grid,
            "class_weight": ["none", "balanced"],
        },
        "best_config": {
            "ngram_range": best_trial["ngram_range"],
            "max_features": best_trial["max_features"],
            "C": best_trial["C"],
            "class_weight": best_trial["class_weight"],
            "tau_route": best_tau,
        },
        "best_val_accuracy": best_trial["val_accuracy"],
        "best_val_macro_f1": best_trial["val_macro_f1"],
        "tau_sweep": tau_sweep,
        "trials": trials,
    }


def tune_tfidf_calibrated_svc(
    x_train: list[str],
    y_train: list[str],
    x_val: list[str],
    y_val: list[str],
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """24-config equal-budget HPO for TF-IDF + CalibratedLinearSVC on case_store -> val."""
    ngram_grid = [(1, 1), (1, 2)]
    max_feat_grid = [5000, 15000]
    c_grid = [0.1, 0.5, 2.0]
    cal_grid = ["sigmoid", "isotonic"]

    trials: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None
    best_preds: list[str] = []
    best_confs = np.zeros(len(y_val))

    for ngram in ngram_grid:
        for max_f in max_feat_grid:
            vec = TfidfVectorizer(ngram_range=ngram, max_features=max_f, sublinear_tf=True)
            xtr_mat = vec.fit_transform(x_train)
            xva_mat = vec.transform(x_val)
            for c_val in c_grid:
                for cal_method in cal_grid:
                    t0 = time.perf_counter()
                    base = LinearSVC(C=c_val, class_weight="balanced", random_state=seed)
                    clf = CalibratedClassifierCV(base, method=cal_method, cv=3)
                    clf.fit(xtr_mat, y_train)
                    probs = clf.predict_proba(xva_mat)
                    preds = [str(clf.classes_[i]) for i in np.argmax(probs, axis=1)]
                    confs = np.max(probs, axis=1)
                    acc = float(accuracy_score(y_val, preds))
                    mf1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
                    fit_s = round(time.perf_counter() - t0, 3)

                    trial = {
                        "ngram_range": list(ngram),
                        "max_features": max_f,
                        "C": c_val,
                        "calibration_method": cal_method,
                        "val_accuracy": round(acc, 4),
                        "val_macro_f1": round(mf1, 4),
                        "fit_seconds": fit_s,
                    }
                    trials.append(trial)
                    if best_trial is None or trial["val_macro_f1"] > best_trial["val_macro_f1"]:
                        best_trial = trial
                        best_preds = preds
                        best_confs = confs

    assert best_trial is not None
    tau_grid = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    best_tau, tau_sweep = tune_confidence_threshold(y_val, best_preds, best_confs, tau_grid)
    return {
        "model_family": "tfidf_calibrated_linear_svc",
        "search_method": "grid_search",
        "n_configs": len(trials),
        "search_space": {
            "ngram_range": [list(x) for x in ngram_grid],
            "max_features": max_feat_grid,
            "C": c_grid,
            "calibration_method": cal_grid,
        },
        "best_config": {
            "ngram_range": best_trial["ngram_range"],
            "max_features": best_trial["max_features"],
            "C": best_trial["C"],
            "calibration_method": best_trial["calibration_method"],
            "tau_route": best_tau,
        },
        "best_val_accuracy": best_trial["val_accuracy"],
        "best_val_macro_f1": best_trial["val_macro_f1"],
        "tau_sweep": tau_sweep,
        "trials": trials,
    }


def calibrate_jev_live_on_val(
    val_rows: list[dict[str, Any]],
    client: ClientConfig,
    api_key: str,
    *,
    per_queue: int = 20,
    max_budget_usd: float = 2.00,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Calibrate live Jev tau_route (160 val rows) and tau_check (20 disjoint val drafts)."""
    jev = JevDecisionModel(api_key=api_key, model_id="typesafe/jev-1.14", max_retries=4)
    sub_idx = stratified_subset_indices(val_rows, per_queue=per_queue, seed=seed)
    sub_rows = [val_rows[i] for i in sub_idx]

    lock = threading.Lock()
    spend = {"usd": 0.0}
    results_by_idx: dict[int, tuple[str, float, float, float]] = {}

    def _route_one(i: int, row: dict[str, Any]) -> tuple[int, str, float, float, float]:
        with lock:
            if spend["usd"] >= max_budget_usd:
                raise RuntimeError(f"Jev val calibration exceeded ${max_budget_usd:.2f}")
        res = jev.route(str(row["subject"]), str(row["body"]), client)
        with lock:
            spend["usd"] += res.estimated_cost_usd
        return i, res.queue, res.queue_confidence, res.latency_ms, res.estimated_cost_usd

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_route_one, i, r) for i, r in enumerate(sub_rows)]
        for fut in as_completed(futs):
            i, q, conf, lat, cost = fut.result()
            results_by_idx[i] = (q, conf, lat, cost)

    y_true = [str(r["queue"]) for r in sub_rows]
    y_pred = [results_by_idx[i][0] for i in range(len(sub_rows))]
    confs = np.asarray([results_by_idx[i][1] for i in range(len(sub_rows))], dtype=float)
    lats = [results_by_idx[i][2] for i in range(len(sub_rows))]
    route_spend = sum(results_by_idx[i][3] for i in range(len(sub_rows)))

    val_acc = round(float(accuracy_score(y_true, y_pred)), 4)
    val_mf1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)
    tau_grid = [0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
    best_tau, tau_sweep = tune_confidence_threshold(y_true, y_pred, confs, tau_grid)

    # Calibrate tau_check on 20 disjoint validation drafts
    draft_probs: list[tuple[str, bool, dict[str, float], float]] = []
    check_spend = 0.0
    for item in _VAL_DRAFT_CAL_SET:
        pol_ok = check_draft_policy_rules(item["draft"], client.policy_bounds).passed
        chk = jev.check_draft(item["subject"], item["body"], item["draft"], client)
        check_spend += chk.estimated_cost_usd
        draft_probs.append((item["label"], pol_ok, chk.probabilities, chk.latency_ms))

    check_grid = [0.40, 0.50, 0.60, 0.70, 0.80, 0.85]
    check_sweep: list[dict[str, Any]] = []
    best_tau_check = 0.70
    best_check_obj = -1e9
    for tc in check_grid:
        flawed_hits = 0
        good_fp = 0
        for lbl, pol_ok, probs, _ in draft_probs:
            flagged = (not pol_ok) or any(p < tc for p in probs.values())
            if lbl == "flawed":
                flawed_hits += int(flagged)
            else:
                good_fp += int(flagged)
        tpr = flawed_hits / 10.0
        fpr = good_fp / 10.0
        check_sweep.append(
            {"tau_check": tc, "val_flawed_tpr": round(tpr, 4), "val_good_fpr": round(fpr, 4)}
        )
        # Maximize TPR subject to low FPR (<=0.10 strongly preferred)
        obj = tpr - 2.0 * max(0.0, fpr - 0.10) - 0.5 * fpr
        if obj > best_check_obj:
            best_check_obj = obj
            best_tau_check = tc

    return {
        "model_family": "jev_live_typesafe_1_14",
        "search_method": "threshold_grid_search_on_val",
        "n_val_route_rows": len(sub_rows),
        "n_val_check_rows": len(_VAL_DRAFT_CAL_SET),
        "n_configs": len(tau_grid) + len(check_grid),
        "best_config": {
            "model_id": "typesafe/jev-1.14",
            "tau_route": best_tau,
            "tau_check": best_tau_check,
        },
        "best_val_accuracy": val_acc,
        "best_val_macro_f1": val_mf1,
        "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        "route_cal_spend_usd": round(route_spend, 6),
        "check_cal_spend_usd": round(check_spend, 6),
        "total_cal_spend_usd": round(route_spend + check_spend, 6),
        "tau_sweep": tau_sweep,
        "tau_check_sweep": check_sweep,
    }


def calibrate_llm_fallback_live_on_val(
    val_rows: list[dict[str, Any]],
    client: ClientConfig,
    api_key: str,
    *,
    per_queue: int = 20,
    max_budget_usd: float = 1.00,
    seed: int = DEFAULT_SEED,
    llm_client: OpenRouterDraftLLM | None = None,
) -> dict[str, Any]:
    """Calibrate live GPT-4o-mini fallback tau_route on the identical 160-row val subset."""
    llm = llm_client or OpenRouterDraftLLM(
        api_key=api_key, model_id="openai/gpt-4o-mini", max_retries=4
    )
    sub_idx = stratified_subset_indices(val_rows, per_queue=per_queue, seed=seed)
    sub_rows = [val_rows[i] for i in sub_idx]

    lock = threading.Lock()
    spend = {"usd": 0.0}
    results_by_idx: dict[int, tuple[str, float, float, float]] = {}

    def _route_one(i: int, row: dict[str, Any]) -> tuple[int, str, float, float, float]:
        with lock:
            if spend["usd"] >= max_budget_usd:
                raise RuntimeError(f"LLM fallback val calibration exceeded ${max_budget_usd:.2f}")
        try:
            res = llm.fallback_route(str(row["subject"]), str(row["body"]), client)
            with lock:
                spend["usd"] += res.estimated_cost_usd
            return i, res.queue, res.queue_confidence, res.latency_ms, res.estimated_cost_usd
        except Exception:
            return i, "__parse_error__", 0.0, 0.0, 0.0

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_route_one, i, r) for i, r in enumerate(sub_rows)]
        for fut in as_completed(futs):
            i, q, conf, lat, cost = fut.result()
            results_by_idx[i] = (q, conf, lat, cost)

    y_true = [str(r["queue"]) for r in sub_rows]
    y_pred = [results_by_idx[i][0] for i in range(len(sub_rows))]
    confs = np.asarray([results_by_idx[i][1] for i in range(len(sub_rows))], dtype=float)
    lats = [results_by_idx[i][2] for i in range(len(sub_rows))]
    cal_spend = sum(results_by_idx[i][3] for i in range(len(sub_rows)))

    val_acc = round(float(accuracy_score(y_true, y_pred)), 4)
    val_mf1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)
    tau_grid = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
    best_tau, tau_sweep = tune_confidence_threshold(y_true, y_pred, confs, tau_grid)

    return {
        "model_family": "openrouter_llm_fallback_live",
        "search_method": "threshold_grid_search_on_val",
        "n_val_route_rows": len(sub_rows),
        "n_configs": len(tau_grid),
        "best_config": {
            "model_id": llm.model_id,
            "tau_route": best_tau,
        },
        "best_val_accuracy": val_acc,
        "best_val_macro_f1": val_mf1,
        "p50_latency_ms": round(float(np.percentile(lats, 50)), 2) if lats else 0.0,
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
        "total_cal_spend_usd": round(cal_spend, 6),
        "tau_sweep": tau_sweep,
    }


def evaluate_hybrid_retrieval(
    case_store: list[dict[str, Any]],
    store_vecs: np.ndarray,
    query_rows: list[dict[str, Any]],
    query_vecs: np.ndarray,
    alphas: list[float],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Score hybrid dense (BGE-small cosine) + BM25 retrieval across alpha values."""
    store_queues = [str(r["queue"]) for r in case_store]
    bm25_corpus = [
        tokenize_for_retrieval(f"{r['subject']} {r['body']} {r['queue']}") for r in case_store
    ]
    bm25 = BM25Okapi(bm25_corpus)

    dense_mat = np.clip((query_vecs @ store_vecs.T + 1.0) / 2.0, 0.0, 1.0)
    lex_mat = np.zeros_like(dense_mat)
    for i, qr in enumerate(query_rows):
        q_tok = tokenize_for_retrieval(f"{qr['subject']} {qr['body']}")
        scores = np.asarray(bm25.get_scores(q_tok), dtype=np.float32)
        m = float(np.max(scores)) if scores.size else 0.0
        if m > 0.0:
            lex_mat[i] = scores / m

    results: list[dict[str, Any]] = []
    for alpha in alphas:
        blended = alpha * dense_mat + (1.0 - alpha) * lex_mat
        top_idx = np.argpartition(-blended, kth=top_k, axis=1)[:, :top_k]
        hits_at_3: list[int] = []
        hits_at_1: list[int] = []
        mrrs: list[float] = []
        for i, qr in enumerate(query_rows):
            cand = top_idx[i]
            ordered = cand[np.argsort(-blended[i, cand])]
            true_q = str(qr["queue"])
            retrieved_qs = [store_queues[j] for j in ordered]
            hits_at_1.append(int(retrieved_qs[0] == true_q))
            hits_at_3.append(int(true_q in retrieved_qs))
            rr = 0.0
            for rank, rq in enumerate(retrieved_qs, start=1):
                if rq == true_q:
                    rr = 1.0 / rank
                    break
            mrrs.append(rr)

        results.append(
            {
                "alpha": alpha,
                "hit_at_3": round(float(np.mean(hits_at_3)), 4),
                "hit_at_1": round(float(np.mean(hits_at_1)), 4),
                "mrr_at_3": round(float(np.mean(mrrs)), 4),
                "n_queries": len(query_rows),
            }
        )
    return results


def stratified_subset_indices(
    rows: list[dict[str, Any]], per_queue: int, seed: int = DEFAULT_SEED
) -> list[int]:
    by_q: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_q[str(r["queue"])].append(i)
    rng = random.Random(seed)
    chosen: list[int] = []
    for q in sorted(by_q):
        idxs = list(by_q[q])
        rng.shuffle(idxs)
        chosen.extend(idxs[:per_queue])
    return chosen


def run_hpo(
    *, live: bool = False, max_budget_usd: float = 2.00, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    ensure_processed_splits(seed=seed)
    case_store = load_jsonl(PROCESSED_DIR / "case_store.jsonl")
    val_rows = load_jsonl(PROCESSED_DIR / "val.jsonl")
    test_eval_400 = load_jsonl(PROCESSED_DIR / "test_eval_400.jsonl")
    twitter_50 = load_jsonl(REPO_ROOT / "data" / "twitter_50_labelled.jsonl")

    client = TaxonomyRegistry(REPO_ROOT / "configs" / "clients").get("acme_support")
    embed_cache = get_or_build_bge_cache(case_store, val_rows, test_eval_400, twitter_50)

    x_train = [ticket_text(r) for r in case_store]
    y_train = [str(r["queue"]) for r in case_store]
    x_val = [ticket_text(r) for r in val_rows]
    y_val = [str(r["queue"]) for r in val_rows]

    print("1/5 Tuning BGE-small YAML-Prototype Zero-Shot Router (24 configs on val)...")
    bge_res = tune_bge_zero_shot(embed_cache["val"], y_val, client)

    print("2/5 Tuning TF-IDF + LogisticRegression (24 configs: case_store -> val)...")
    lr_res = tune_tfidf_logreg(x_train, y_train, x_val, y_val, seed=seed)

    print("3/5 Tuning TF-IDF + CalibratedLinearSVC (24 configs: case_store -> val)...")
    svc_res = tune_tfidf_calibrated_svc(x_train, y_train, x_val, y_val, seed=seed)

    print("4/5 Tuning Hybrid BGE-small + BM25 Retrieval alpha on stratified val (400 rows)...")
    val_sub_idx = stratified_subset_indices(val_rows, per_queue=50, seed=seed)
    val_sub_rows = [val_rows[i] for i in val_sub_idx]
    val_sub_vecs = embed_cache["val"][val_sub_idx]
    alpha_grid = [0.0, 0.25, 0.50, 0.75, 1.0]
    recall_trials = evaluate_hybrid_retrieval(
        case_store, embed_cache["case_store"], val_sub_rows, val_sub_vecs, alpha_grid
    )
    best_recall = max(recall_trials, key=lambda r: (r["hit_at_3"], r["mrr_at_3"]))

    routing_hpo: dict[str, Any] = {
        "bge_zero_shot_yaml_prototype": bge_res,
        "tfidf_logistic_regression": lr_res,
        "tfidf_calibrated_linear_svc": svc_res,
    }
    live_spend = 0.0
    if live:
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key or api_key == "your_key_here":
            raise RuntimeError("--live requested for HPO but OPENROUTER_API_KEY is unset.")
        print("5/6 Calibrating live Jev tau_route (160 val rows) & tau_check (20 val drafts)...")
        jev_cal = calibrate_jev_live_on_val(
            val_rows, client, api_key, per_queue=20, max_budget_usd=max_budget_usd, seed=seed
        )
        routing_hpo["jev_live_typesafe_1_14"] = jev_cal
        live_spend = float(jev_cal["total_cal_spend_usd"])

        print("6/6 Calibrating live GPT-4o-mini fallback tau_route (160 val rows)...")
        llm_cal = calibrate_llm_fallback_live_on_val(
            val_rows,
            client,
            api_key,
            per_queue=20,
            max_budget_usd=max(0.0, max_budget_usd - live_spend),
            seed=seed,
        )
        routing_hpo["openrouter_llm_fallback_live"] = llm_cal
        live_spend += float(llm_cal["total_cal_spend_usd"])

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "git_commit_before_run": git_head_sha(),
        "seed": seed,
        "live_calibrated": live,
        "live_hpo_spend_usd": round(live_spend, 6),
        "dataset_splits_used": {
            "train_case_store": len(case_store),
            "val": len(val_rows),
            "val_recall_subset": len(val_sub_rows),
            "val_jev_cal_subset": 160 if live else 0,
            "val_llm_cal_subset": 160 if live else 0,
            "val_draft_cal_subset": len(_VAL_DRAFT_CAL_SET) if live else 0,
            "test_touched": False,
        },
        "embedding_model": BGE_MODEL_NAME,
        "routing_hpo": routing_hpo,
        "retrieval_hpo": {
            "search_method": "grid_search",
            "alpha_grid": alpha_grid,
            "best_alpha": best_recall["alpha"],
            "best_val_hit_at_3": best_recall["hit_at_3"],
            "best_val_hit_at_1": best_recall["hit_at_1"],
            "best_val_mrr_at_3": best_recall["mrr_at_3"],
            "trials": recall_trials,
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "hpo_runs.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    csv_rows = [
        {
            "component": "routing",
            "model": m_key,
            "n_configs": m_val["n_configs"],
            "best_params": json.dumps(m_val["best_config"]),
            "val_primary_metric": "macro_f1",
            "val_primary_score": m_val["best_val_macro_f1"],
            "val_secondary_score": m_val["best_val_accuracy"],
        }
        for m_key, m_val in routing_hpo.items()
    ]
    csv_rows.append(
        {
            "component": "retrieval",
            "model": "hybrid_bge_small_bm25",
            "n_configs": len(alpha_grid),
            "best_params": json.dumps({"alpha": best_recall["alpha"]}),
            "val_primary_metric": "hit_at_3",
            "val_primary_score": best_recall["hit_at_3"],
            "val_secondary_score": best_recall["mrr_at_3"],
        }
    )
    with (RESULTS_DIR / "hpo_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    jev_note = ""
    if "jev_live_typesafe_1_14" in routing_hpo:
        jc = routing_hpo["jev_live_typesafe_1_14"]
        jev_note = (
            f", Jev live val F1={jc['best_val_macro_f1']:.4f} "
            f"(acc={jc['best_val_accuracy']:.4f}, tau_route={jc['best_config']['tau_route']}, "
            f"tau_check={jc['best_config']['tau_check']}, spend=${jc['total_cal_spend_usd']:.4f})"
        )
    if "openrouter_llm_fallback_live" in routing_hpo:
        lc = routing_hpo["openrouter_llm_fallback_live"]
        jev_note += (
            f", GPT-4o-mini live val F1={lc['best_val_macro_f1']:.4f} "
            f"(tau_route={lc['best_config']['tau_route']}, spend=${lc['total_cal_spend_usd']:.4f})"
        )
    print(
        f"HPO complete -> BGE zero-shot val F1={bge_res['best_val_macro_f1']:.4f}, "
        f"LogReg val F1={lr_res['best_val_macro_f1']:.4f}, "
        f"CalSVC val F1={svc_res['best_val_macro_f1']:.4f}, "
        f"Hybrid alpha={best_recall['alpha']} val Hit@3={best_recall['hit_at_3']:.4f}{jev_note}"
    )
    return summary


def build_trained_pipeline(
    model_name: str, cfg: dict[str, Any], seed: int = DEFAULT_SEED
) -> Pipeline:
    """Construct the winning sklearn pipeline from HPO config."""
    ngram = tuple(cfg["ngram_range"])
    vec = TfidfVectorizer(
        ngram_range=ngram, max_features=int(cfg["max_features"]), sublinear_tf=True
    )
    if model_name == "tfidf_logistic_regression":
        cw = None if cfg["class_weight"] == "none" else cfg["class_weight"]
        clf = LogisticRegression(
            C=float(cfg["C"]), class_weight=cw, max_iter=1000, random_state=seed
        )
    elif model_name == "tfidf_calibrated_linear_svc":
        base = LinearSVC(C=float(cfg["C"]), class_weight="balanced", random_state=seed)
        clf = CalibratedClassifierCV(base, method=str(cfg["calibration_method"]), cv=3)
    else:
        raise ValueError(f"Unsupported pipeline model_name: {model_name}")
    return Pipeline([("tfidf", vec), ("clf", clf)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run equal-budget validation HPO.")
    parser.add_argument("--live", action="store_true", help="Include live Jev val calibration.")
    parser.add_argument("--max-budget-usd", type=float, default=2.00)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    run_hpo(live=args.live, max_budget_usd=args.max_budget_usd, seed=args.seed)


if __name__ == "__main__":
    main()
