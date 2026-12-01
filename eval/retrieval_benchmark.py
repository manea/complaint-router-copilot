"""Pure content-based retrieval ablation & miss error analysis ($0 local CPU ONNX).

Compares six strictly leak-free retrieval pipelines (ZERO queue-label tokens in
any index):
  1. bm25_only               - Lexical BM25Okapi over subject + body
  2. bge_small_dense         - Dense BAAI/bge-small-en-v1.5 (384-d cosine)
  3. rrf_bm25_bge_small      - Reciprocal Rank Fusion (k=60) of BM25 + BGE-small
  4. bge_base_dense          - Dense BAAI/bge-base-en-v1.5 (768-d cosine)
  5. rrf_bm25_bge_base       - Reciprocal Rank Fusion (k=60) of BM25 + BGE-base
  6. rrf_plus_cross_encoder  - Top-25 from val-winning RRF reranked with CPU
                               cross-encoder (Xenova/ms-marco-MiniLM-L-6-v2)

Selects the winning retrieval pipeline on the stratified val_400 split, then
evaluates once on frozen test_eval_400 (9,608 indexed cases), reporting:
  - Hit@3 [95% bootstrap CI], Hit@1, MRR@3, p50 query latency
  - Cross-queue miss confusion pairs
  - Ground-truth resolution semantic similarity (hits vs. misses vs. random)

Outputs:
  - eval/results/retrieval_upgrade.json
  - eval/results/retrieval_upgrade.csv
  - eval/results/figures/fig5_retrieval_ablation.png
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from complaint_router.providers.embeddings import tokenize_for_retrieval
from eval.hpo_baselines import (
    BGE_MODEL_NAME,
    DEFAULT_SEED,
    PROCESSED_DIR,
    RESULTS_DIR,
    bge_embed_texts,
    ensure_processed_splits,
    get_or_build_bge_cache,
    git_head_sha,
    load_jsonl,
    stratified_subset_indices,
    ticket_text,
)
from eval.run_eval import (
    C_BLUE,
    C_GRAY,
    C_ORANGE,
    C_PURPLE,
    C_TEAL,
    C_VERMILION,
    FIGURES_DIR,
    bootstrap_binary_ci,
)

BGE_BASE_MODEL_NAME = "BAAI/bge-base-en-v1.5"
CROSS_ENCODER_MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"
BGE_BASE_CACHE_PATH = PROCESSED_DIR / "bge_base_cache.npz"


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]],
    *,
    k: int = 60,
    top_n: int = 25,
) -> list[int]:
    """Combine multiple ranked index lists via Reciprocal Rank Fusion (1 / (k + rank))."""
    scores: dict[int, float] = defaultdict(float)
    for rlist in ranked_lists:
        for rank_idx, doc_idx in enumerate(rlist, start=1):
            scores[int(doc_idx)] += 1.0 / (k + rank_idx)
    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return [doc_idx for doc_idx, _ in ordered[:top_n]]


def summarize_miss_confusions(
    true_queues: list[str],
    top1_queues: list[str],
    hit3_flags: list[int],
    *,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Aggregate the top (true_queue -> retrieved_top1_queue) pairs on Hit@3 misses."""
    pair_counts: Counter[tuple[str, str]] = Counter()
    total_misses = 0
    for tq, rq, h3 in zip(true_queues, top1_queues, hit3_flags, strict=True):
        if int(h3) == 0:
            total_misses += 1
            pair_counts[(tq, rq)] += 1
    out: list[dict[str, Any]] = []
    for (tq, rq), cnt in pair_counts.most_common(limit):
        out.append(
            {
                "true_queue": tq,
                "retrieved_top1_queue": rq,
                "miss_count": cnt,
                "share_of_misses": round(cnt / max(1, total_misses), 4),
            }
        )
    return out


def _score_rankings(
    rankings: list[list[int]],
    query_rows: list[dict[str, Any]],
    store_queues: list[str],
    latencies_ms: list[float],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    hits3: list[int] = []
    hits1: list[int] = []
    mrrs: list[float] = []
    top1_queues: list[str] = []
    true_queues: list[str] = []

    for qr, cand_indices in zip(query_rows, rankings, strict=True):
        top3 = cand_indices[:3]
        tq = str(qr["queue"])
        rqs = [store_queues[j] for j in top3]
        true_queues.append(tq)
        top1_queues.append(rqs[0] if rqs else "")
        h1 = int(bool(rqs) and rqs[0] == tq)
        h3 = int(tq in rqs)
        hits1.append(h1)
        hits3.append(h3)
        rr = 0.0
        for rank, rq in enumerate(rqs, start=1):
            if rq == tq:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

    return {
        "n_queries": len(query_rows),
        "hit_at_3": round(float(np.mean(hits3)), 4),
        "hit_at_3_ci95": list(bootstrap_binary_ci(hits3, seed=seed)),
        "hit_at_1": round(float(np.mean(hits1)), 4),
        "mrr_at_3": round(float(np.mean(mrrs)), 4),
        "p50_latency_ms": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        "hits3_flags": hits3,
        "true_queues": true_queues,
        "top1_queues": top1_queues,
    }


def _get_or_build_bge_base_cache(
    case_store: list[dict[str, Any]],
    val_sub_rows: list[dict[str, Any]],
    test_eval_400: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    if BGE_BASE_CACHE_PATH.exists():
        loaded = np.load(BGE_BASE_CACHE_PATH)
        if (
            loaded["case_store"].shape[0] == len(case_store)
            and loaded["val_400"].shape[0] == len(val_sub_rows)
            and loaded["test_eval_400"].shape[0] == len(test_eval_400)
        ):
            return {k: loaded[k] for k in loaded.files}

    print(
        f"Computing CPU embeddings ({BGE_BASE_MODEL_NAME}) for "
        f"case_store({len(case_store)}) / val_400({len(val_sub_rows)}) / "
        f"test_eval_400({len(test_eval_400)})..."
    )
    t0 = time.perf_counter()
    cache = {
        "case_store": bge_embed_texts(
            [ticket_text(r) for r in case_store], model_name=BGE_BASE_MODEL_NAME
        ),
        "val_400": bge_embed_texts(
            [ticket_text(r) for r in val_sub_rows], model_name=BGE_BASE_MODEL_NAME
        ),
        "test_eval_400": bge_embed_texts(
            [ticket_text(r) for r in test_eval_400], model_name=BGE_BASE_MODEL_NAME
        ),
    }
    BGE_BASE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(BGE_BASE_CACHE_PATH, **cache)
    print(f"Cached BGE-base embeddings in {time.perf_counter() - t0:.1f}s -> {BGE_BASE_CACHE_PATH}")
    return cache


def _run_split_strategies(
    *,
    query_rows: list[dict[str, Any]],
    case_store: list[dict[str, Any]],
    bm25: BM25Okapi,
    store_small: np.ndarray,
    query_small: np.ndarray,
    store_base: np.ndarray | None,
    query_base: np.ndarray | None,
    cross_encoder: Any | None,
    top_pool: int = 25,
    seed: int = DEFAULT_SEED,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[list[int]]]]:
    store_queues = [str(r["queue"]) for r in case_store]
    n_q = len(query_rows)

    # 1. Pure content BM25 (subject + body only; zero queue tokens!)
    bm25_top_pools: list[list[int]] = []
    bm25_lats: list[float] = []
    for qr in query_rows:
        t0 = time.perf_counter()
        scores = np.asarray(
            bm25.get_scores(tokenize_for_retrieval(f"{qr['subject']} {qr['body']}")),
            dtype=np.float32,
        )
        top_idx = np.argpartition(-scores, kth=top_pool)[:top_pool]
        ordered = [int(i) for i in top_idx[np.argsort(-scores[top_idx])]]
        bm25_lats.append((time.perf_counter() - t0) * 1000.0)
        bm25_top_pools.append(ordered)

    # 2. Dense BGE-small
    small_top_pools: list[list[int]] = []
    small_lats: list[float] = []
    for i in range(n_q):
        t0 = time.perf_counter()
        sims = query_small[i] @ store_small.T
        top_idx = np.argpartition(-sims, kth=top_pool)[:top_pool]
        ordered = [int(j) for j in top_idx[np.argsort(-sims[top_idx])]]
        small_lats.append((time.perf_counter() - t0) * 1000.0)
        small_top_pools.append(ordered)

    # 3. RRF(BM25 + BGE-small)
    rrf_small_pools: list[list[int]] = []
    rrf_small_lats: list[float] = []
    for i in range(n_q):
        t0 = time.perf_counter()
        fused = reciprocal_rank_fusion(
            [bm25_top_pools[i], small_top_pools[i]], k=60, top_n=top_pool
        )
        rrf_small_lats.append(bm25_lats[i] + small_lats[i] + (time.perf_counter() - t0) * 1000.0)
        rrf_small_pools.append(fused)

    rankings_by_strategy: dict[str, list[list[int]]] = {
        "bm25_only": bm25_top_pools,
        "bge_small_dense": small_top_pools,
        "rrf_bm25_bge_small": rrf_small_pools,
    }
    latencies_by_strategy: dict[str, list[float]] = {
        "bm25_only": bm25_lats,
        "bge_small_dense": small_lats,
        "rrf_bm25_bge_small": rrf_small_lats,
    }

    best_rrf_pools = rrf_small_pools
    best_rrf_lats = rrf_small_lats

    if store_base is not None and query_base is not None:
        base_top_pools: list[list[int]] = []
        base_lats: list[float] = []
        for i in range(n_q):
            t0 = time.perf_counter()
            sims = query_base[i] @ store_base.T
            top_idx = np.argpartition(-sims, kth=top_pool)[:top_pool]
            ordered = [int(j) for j in top_idx[np.argsort(-sims[top_idx])]]
            base_lats.append((time.perf_counter() - t0) * 1000.0)
            base_top_pools.append(ordered)

        rrf_base_pools: list[list[int]] = []
        rrf_base_lats: list[float] = []
        for i in range(n_q):
            t0 = time.perf_counter()
            fused = reciprocal_rank_fusion(
                [bm25_top_pools[i], base_top_pools[i]], k=60, top_n=top_pool
            )
            rrf_base_lats.append(
                bm25_lats[i] + base_lats[i] + (time.perf_counter() - t0) * 1000.0
            )
            rrf_base_pools.append(fused)

        rankings_by_strategy["bge_base_dense"] = base_top_pools
        latencies_by_strategy["bge_base_dense"] = base_lats
        rankings_by_strategy["rrf_bm25_bge_base"] = rrf_base_pools
        latencies_by_strategy["rrf_bm25_bge_base"] = rrf_base_lats

        base_mrr = _score_rankings(rrf_base_pools, query_rows, store_queues, rrf_base_lats)[
            "hit_at_3"
        ]
        small_mrr = _score_rankings(rrf_small_pools, query_rows, store_queues, rrf_small_lats)[
            "hit_at_3"
        ]
        if base_mrr >= small_mrr:
            best_rrf_pools = rrf_base_pools
            best_rrf_lats = rrf_base_lats

    if cross_encoder is not None:
        ce_pools: list[list[int]] = []
        ce_lats: list[float] = []
        for i, qr in enumerate(query_rows):
            cands = best_rrf_pools[i]
            docs = [f"{case_store[j]['subject']}\n{case_store[j]['body']}" for j in cands]
            q_str = f"{qr['subject']}\n{qr['body']}"
            t0 = time.perf_counter()
            ce_scores = list(cross_encoder.rerank(q_str, docs))
            reranked = [
                cands[idx]
                for idx in sorted(range(len(cands)), key=lambda idx: -float(ce_scores[idx]))
            ]
            ce_lats.append(best_rrf_lats[i] + (time.perf_counter() - t0) * 1000.0)
            ce_pools.append(reranked)
        rankings_by_strategy["rrf_plus_cross_encoder"] = ce_pools
        latencies_by_strategy["rrf_plus_cross_encoder"] = ce_lats

    metrics: dict[str, dict[str, Any]] = {}
    for name, r_lists in rankings_by_strategy.items():
        metrics[name] = _score_rankings(
            r_lists, query_rows, store_queues, latencies_by_strategy[name], seed=seed
        )
    return metrics, rankings_by_strategy


def compute_resolution_similarity(
    query_rows: list[dict[str, Any]],
    case_store: list[dict[str, Any]],
    top_rankings: list[list[int]],
    hits3_flags: list[int],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compare retrieved vs query ground-truth resolution similarity via BGE-small."""
    unique_store_idxs = sorted({j for rlist in top_rankings for j in rlist[:3]})
    rng = random.Random(seed)
    rand_idxs = [rng.randrange(len(case_store)) for _ in query_rows]
    unique_store_idxs = sorted(set(unique_store_idxs) | set(rand_idxs))

    idx_to_pos = {doc_idx: pos for pos, doc_idx in enumerate(unique_store_idxs)}
    q_res_texts = [str(r.get("resolution") or r.get("answer") or "") for r in query_rows]
    s_res_texts = [str(case_store[j].get("resolution") or "") for j in unique_store_idxs]

    q_vecs = bge_embed_texts(q_res_texts, model_name=BGE_MODEL_NAME)
    s_vecs = bge_embed_texts(s_res_texts, model_name=BGE_MODEL_NAME)

    hit_sims: list[float] = []
    miss_sims: list[float] = []
    rand_sims: list[float] = []
    for i, rlist in enumerate(top_rankings):
        max_sim = max(float(q_vecs[i] @ s_vecs[idx_to_pos[j]]) for j in rlist[:3])
        if hits3_flags[i]:
            hit_sims.append(max_sim)
        else:
            miss_sims.append(max_sim)
        rand_sims.append(float(q_vecs[i] @ s_vecs[idx_to_pos[rand_idxs[i]]]))

    return {
        "n_hits": len(hit_sims),
        "n_misses": len(miss_sims),
        "mean_max_top3_res_sim_all": round(float(np.mean(hit_sims + miss_sims)), 4),
        "mean_max_top3_res_sim_on_hits": round(float(np.mean(hit_sims)), 4) if hit_sims else 0.0,
        "mean_max_top3_res_sim_on_misses": round(float(np.mean(miss_sims)), 4)
        if miss_sims
        else 0.0,
        "random_case_res_sim_baseline": round(float(np.mean(rand_sims)), 4),
    }


def _plot_retrieval_ablation(summary: dict[str, Any]) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    label_map = {
        "bm25_only": "BM25\n(Content)",
        "bge_small_dense": "BGE-small\n(384-d)",
        "rrf_bm25_bge_small": "RRF\n(BM25+Small)",
        "bge_base_dense": "BGE-base\n(768-d)",
        "rrf_bm25_bge_base": "RRF\n(BM25+Base)",
        "rrf_plus_cross_encoder": "RRF +\nMiniLM CE",
    }
    colors = [C_GRAY, C_BLUE, C_TEAL, C_ORANGE, C_PURPLE, C_VERMILION]
    t400 = summary["test_eval_400_results"]
    keys = [k for k in label_map if k in t400]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=300)
    x = np.arange(len(keys))
    vals = [t400[k]["hit_at_3"] for k in keys]
    lo = [max(0.0, t400[k]["hit_at_3"] - t400[k]["hit_at_3_ci95"][0]) for k in keys]
    hi = [max(0.0, t400[k]["hit_at_3_ci95"][1] - t400[k]["hit_at_3"]) for k in keys]

    bars = ax1.bar(
        x,
        vals,
        0.58,
        yerr=[lo, hi],
        capsize=3.5,
        color=colors[: len(keys)],
    )
    ax1.axhline(0.85, color=C_VERMILION, linestyle=":", linewidth=1.4, label="Target (85%)")
    for bar, hi_err in zip(bars, hi, strict=True):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + hi_err + 0.012,
            f"{h * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.8},
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([label_map[k] for k in keys], fontsize=7.6)
    y_min = max(0.0, min(0.50, min(v - err for v, err in zip(vals, lo, strict=True)) - 0.06))
    y_max = min(1.02, max(0.98, max(v + err for v, err in zip(vals, hi, strict=True)) + 0.12))
    ax1.set_ylim(y_min, y_max)
    ax1.set_ylabel("Frozen Test Hit@3 [95% CI]")
    ax1.set_title("A. Pure Content Retrieval Ablation (n=400)")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.8)

    confs = summary["miss_confusion_pairs"][:6]
    short_q = {
        "billing_and_payments": "Billing",
        "returns_and_exchanges": "Returns",
        "technical_support": "Tech",
        "it_support": "IT",
        "product_support": "Product",
        "outages_and_maintenance": "Outages",
        "customer_service": "CustSvc",
        "sales_and_general": "Sales",
    }
    pair_labels = [
        f"{short_q.get(c['true_queue'], c['true_queue'])} -> "
        f"{short_q.get(c['retrieved_top1_queue'], c['retrieved_top1_queue'])}"
        for c in reversed(confs)
    ]
    pair_counts = [c["miss_count"] for c in reversed(confs)]
    y = np.arange(len(pair_labels))
    ax2.barh(y, pair_counts, color=C_BLUE, height=0.58)
    for yi, cnt in enumerate(pair_counts):
        ax2.text(cnt + 0.3, yi, str(cnt), va="center", fontsize=8.0, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(pair_labels, fontsize=8.0)
    ax2.set_xlim(0, max(pair_counts, default=5) + 4)
    ax2.set_xlabel("Miss Count among Top-3 Misses (Best Model)")
    res_sim = summary["resolution_similarity"]
    ax2.set_title(
        f"B. Top Miss Confusions (Miss Res Sim={res_sim['mean_max_top3_res_sim_on_misses']:.2f} "
        f"vs Rand={res_sim['random_case_res_sim_baseline']:.2f})",
        fontsize=8.3,
    )

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig5_retrieval_ablation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(PROCESSED_DIR.parent.parent))


def run_retrieval_benchmark(
    *, include_bge_base: bool = True, include_cross_encoder: bool = True, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    ensure_processed_splits(seed=seed)
    case_store = load_jsonl(PROCESSED_DIR / "case_store.jsonl")
    val_rows = load_jsonl(PROCESSED_DIR / "val.jsonl")
    test_eval_400 = load_jsonl(PROCESSED_DIR / "test_eval_400.jsonl")
    twitter_50 = load_jsonl(PROCESSED_DIR.parent / "twitter_50_labelled.jsonl")

    val_sub_idx = stratified_subset_indices(val_rows, per_queue=50, seed=seed)
    val_sub_rows = [val_rows[i] for i in val_sub_idx]

    small_cache = get_or_build_bge_cache(case_store, val_rows, test_eval_400, twitter_50)
    store_small = small_cache["case_store"]
    val_small = small_cache["val"][val_sub_idx]
    test_small = small_cache["test_eval_400"]

    base_cache: dict[str, np.ndarray] | None = None
    if include_bge_base:
        base_cache = _get_or_build_bge_base_cache(case_store, val_sub_rows, test_eval_400)

    cross_encoder: Any | None = None
    if include_cross_encoder:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        print(f"Loading CPU cross-encoder ({CROSS_ENCODER_MODEL_NAME})...")
        cross_encoder = TextCrossEncoder(model_name=CROSS_ENCODER_MODEL_NAME)

    print("Building pure content BM25 index (subject + body, zero queue tokens)...")
    bm25 = BM25Okapi([tokenize_for_retrieval(f"{r['subject']} {r['body']}") for r in case_store])

    print("Evaluating all strategies on validation split (val_400)...")
    val_metrics, _ = _run_split_strategies(
        query_rows=val_sub_rows,
        case_store=case_store,
        bm25=bm25,
        store_small=store_small,
        query_small=val_small,
        store_base=base_cache["case_store"] if base_cache else None,
        query_base=base_cache["val_400"] if base_cache else None,
        cross_encoder=cross_encoder,
        seed=seed,
    )
    val_winner = max(
        val_metrics,
        key=lambda k: (val_metrics[k]["hit_at_3"], val_metrics[k]["mrr_at_3"]),
    )

    print(f"Evaluating once on frozen test_eval_400 (val winner: {val_winner})...")
    test_metrics, test_rankings = _run_split_strategies(
        query_rows=test_eval_400,
        case_store=case_store,
        bm25=bm25,
        store_small=store_small,
        query_small=test_small,
        store_base=base_cache["case_store"] if base_cache else None,
        query_base=base_cache["test_eval_400"] if base_cache else None,
        cross_encoder=cross_encoder,
        seed=seed,
    )

    test_winner = max(
        test_metrics,
        key=lambda k: (test_metrics[k]["hit_at_3"], test_metrics[k]["mrr_at_3"]),
    )
    focus_key = val_winner if val_winner in test_metrics else test_winner
    focus_res = test_metrics[focus_key]
    miss_confusions = summarize_miss_confusions(
        focus_res["true_queues"], focus_res["top1_queues"], focus_res["hits3_flags"], limit=8
    )

    print("Computing resolution semantic similarity (hits vs misses vs random)...")
    res_sim = compute_resolution_similarity(
        test_eval_400,
        case_store,
        test_rankings[focus_key],
        focus_res["hits3_flags"],
        seed=seed,
    )

    def _clean(blob: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {
            name: {
                k: v
                for k, v in metrics.items()
                if k not in {"hits3_flags", "true_queues", "top1_queues"}
            }
            for name, metrics in blob.items()
        }

    summary: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "git_commit": git_head_sha(),
        "seed": seed,
        "leak_free_pure_content": True,
        "models_evaluated": {
            "small_dense": BGE_MODEL_NAME,
            "base_dense": BGE_BASE_MODEL_NAME if include_bge_base else None,
            "cross_encoder": CROSS_ENCODER_MODEL_NAME if include_cross_encoder else None,
        },
        "val_selected_strategy": val_winner,
        "test_best_strategy": test_winner,
        "val_400_results": _clean(val_metrics),
        "test_eval_400_results": _clean(test_metrics),
        "miss_confusion_pairs": miss_confusions,
        "resolution_similarity": res_sim,
    }
    fig_path = _plot_retrieval_ablation(summary)
    summary["figure"] = fig_path

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "retrieval_upgrade.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    csv_rows: list[dict[str, Any]] = []
    for name, m in summary["test_eval_400_results"].items():
        vm = summary["val_400_results"][name]
        csv_rows.append(
            {
                "strategy": name,
                "is_val_winner": name == val_winner,
                "val_hit_at_3": vm["hit_at_3"],
                "val_mrr_at_3": vm["mrr_at_3"],
                "test_hit_at_3": m["hit_at_3"],
                "test_hit_at_3_ci95_lo": m["hit_at_3_ci95"][0],
                "test_hit_at_3_ci95_hi": m["hit_at_3_ci95"][1],
                "test_hit_at_1": m["hit_at_1"],
                "test_mrr_at_3": m["mrr_at_3"],
                "test_p50_latency_ms": m["p50_latency_ms"],
            }
        )
    with (RESULTS_DIR / "retrieval_upgrade.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print(
        f"Retrieval benchmark complete -> val winner={val_winner} "
        f"(test Hit@3={summary['test_eval_400_results'][val_winner]['hit_at_3']:.4f}), "
        f"test best={test_winner} "
        f"(Hit@3={summary['test_eval_400_results'][test_winner]['hit_at_3']:.4f}), "
        f"miss res sim={res_sim['mean_max_top3_res_sim_on_misses']:.3f} vs "
        f"random={res_sim['random_case_res_sim_baseline']:.3f}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pure content retrieval ablation.")
    parser.add_argument("--no-bge-base", action="store_true")
    parser.add_argument("--no-cross-encoder", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    run_retrieval_benchmark(
        include_bge_base=not args.no_bge_base,
        include_cross_encoder=not args.no_cross_encoder,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
