"""Blinded counterbalanced user-study scoring harness.

Reads participant handling-time logs and two-grader blinded rubric CSVs exported
from the `/study` UI, computes paired handling-time reduction (with bootstrap
95% CI and Wilcoxon signed-rank p-value), blinded reply-quality deltas, and
inter-rater reliability (quadratic-weighted Cohen's kappa).

NOTE: Never run on fabricated data for reporting; unit tests in
tests/test_eval_scripts.py validate the math on synthetic fixtures only.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score

RUBRIC_DIMS = ("resolves_issue", "follows_policy", "tone")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def bootstrap_ci(
    values: list[float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    stat: str = "mean",
) -> tuple[float, float]:
    """Compute percentile bootstrap 95% CI."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    samples: list[float] = []
    for _ in range(n_resamples):
        draw = [values[rng.randrange(n)] for _ in range(n)]
        if stat == "median":
            samples.append(float(np.median(draw)))
        else:
            samples.append(float(np.mean(draw)))
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def score_timing_rows(
    timing_rows: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired within-participant handling-time reduction (copilot vs manual)."""
    by_participant: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"manual": [], "copilot": []}
    )
    for row in timing_rows:
        pid = str(row["participant_id"]).strip()
        cond = str(row["condition"]).strip().lower()
        if cond not in {"manual", "copilot"}:
            raise ValueError(f"Unexpected study condition '{cond}' for participant '{pid}'")
        ms = float(row["handling_time_ms"])
        by_participant[pid][cond].append(ms / 1000.0)

    per_participant: list[dict[str, Any]] = []
    manual_medians: list[float] = []
    copilot_medians: list[float] = []
    reductions_pct: list[float] = []

    for pid in sorted(by_participant):
        man = by_participant[pid]["manual"]
        cop = by_participant[pid]["copilot"]
        if not man or not cop:
            continue
        m_med = float(np.median(man))
        c_med = float(np.median(cop))
        red = (1.0 - c_med / m_med) * 100.0 if m_med > 0 else 0.0
        manual_medians.append(m_med)
        copilot_medians.append(c_med)
        reductions_pct.append(red)
        per_participant.append(
            {
                "participant_id": pid,
                "n_manual": len(man),
                "n_copilot": len(cop),
                "manual_median_s": round(m_med, 2),
                "copilot_median_s": round(c_med, 2),
                "time_reduction_pct": round(red, 2),
            }
        )

    if not per_participant:
        raise ValueError("No participants have paired manual + copilot observations")

    diffs = [m - c for m, c in zip(manual_medians, copilot_medians, strict=True)]
    if len(diffs) >= 2 and any(abs(d) > 1e-9 for d in diffs):
        stat_w, p_val = wilcoxon(diffs, alternative="greater")
        wilcoxon_stat = round(float(stat_w), 4)
        wilcoxon_p = round(float(p_val), 6)
    else:
        wilcoxon_stat = 0.0
        wilcoxon_p = 1.0

    ci_lo, ci_hi = bootstrap_ci(reductions_pct, seed=seed, stat="mean")
    mean_red = round(float(np.mean(reductions_pct)), 2)
    median_red = round(float(np.median(reductions_pct)), 2)

    return {
        "n_participants": len(per_participant),
        "total_tickets": len(timing_rows),
        "manual_mean_of_medians_s": round(float(np.mean(manual_medians)), 2),
        "copilot_mean_of_medians_s": round(float(np.mean(copilot_medians)), 2),
        "mean_time_reduction_pct": mean_red,
        "median_time_reduction_pct": median_red,
        "time_reduction_ci95_pct": [round(ci_lo, 2), round(ci_hi, 2)],
        "wilcoxon_stat": wilcoxon_stat,
        "wilcoxon_p_value": wilcoxon_p,
        "meets_40pct_target": mean_red >= 40.0,
        "per_participant": per_participant,
    }


def score_blinded_rubric(
    grader1_rows: list[dict[str, Any]],
    grader2_rows: list[dict[str, Any]],
    unblinding_key: dict[str, str],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Score two-grader blinded replies and compute inter-rater agreement."""
    g1 = {str(r["blind_id"]).strip(): r for r in grader1_rows}
    g2 = {str(r["blind_id"]).strip(): r for r in grader2_rows}
    shared_ids = sorted(set(g1) & set(g2) & set(unblinding_key))
    if not shared_ids:
        raise ValueError("No overlapping blind_ids across grader1, grader2, and key")

    by_cond_scores: dict[str, list[float]] = {"manual": [], "copilot": []}
    by_dim_cond: dict[str, dict[str, list[float]]] = {
        dim: {"manual": [], "copilot": []} for dim in RUBRIC_DIMS
    }
    kappa_by_dim: dict[str, float] = {}

    for dim in RUBRIC_DIMS:
        col = f"rubric_{dim}"
        y1 = [int(round(float(g1[bid][col]))) for bid in shared_ids]
        y2 = [int(round(float(g2[bid][col]))) for bid in shared_ids]
        if len(set(y1)) <= 1 and len(set(y2)) <= 1:
            kappa_by_dim[dim] = 1.0 if y1 == y2 else 0.0
        else:
            kappa_by_dim[dim] = round(float(cohen_kappa_score(y1, y2, weights="quadratic")), 4)

    for bid in shared_ids:
        cond = unblinding_key[bid].strip().lower()
        if cond not in {"manual", "copilot"}:
            continue
        item_dim_means = []
        for dim in RUBRIC_DIMS:
            col = f"rubric_{dim}"
            avg = 0.5 * (float(g1[bid][col]) + float(g2[bid][col]))
            by_dim_cond[dim][cond].append(avg)
            item_dim_means.append(avg)
        by_cond_scores[cond].append(float(np.mean(item_dim_means)))

    man_mean = round(float(np.mean(by_cond_scores["manual"])), 4)
    cop_mean = round(float(np.mean(by_cond_scores["copilot"])), 4)
    man_ci = bootstrap_ci(by_cond_scores["manual"], seed=seed)
    cop_ci = bootstrap_ci(by_cond_scores["copilot"], seed=seed)

    dim_summary = {
        dim: {
            "manual_mean": round(float(np.mean(vals["manual"])), 4),
            "copilot_mean": round(float(np.mean(vals["copilot"])), 4),
            "delta": round(float(np.mean(vals["copilot"]) - np.mean(vals["manual"])), 4),
            "quadratic_kappa": kappa_by_dim[dim],
        }
        for dim, vals in by_dim_cond.items()
    }

    return {
        "n_scored_replies": len(shared_ids),
        "manual_composite_mean": man_mean,
        "manual_composite_ci95": list(man_ci),
        "copilot_composite_mean": cop_mean,
        "copilot_composite_ci95": list(cop_ci),
        "quality_delta_copilot_minus_manual": round(cop_mean - man_mean, 4),
        "quality_non_inferior": cop_mean >= man_mean - 0.05,
        "by_dimension": dim_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score blinded counterbalanced user study CSVs.")
    parser.add_argument("--timing-csv", type=Path, required=True)
    parser.add_argument("--grader1-csv", type=Path, default=None)
    parser.add_argument("--grader2-csv", type=Path, default=None)
    parser.add_argument("--key-csv", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result: dict[str, Any] = {
        "timing": score_timing_rows(_read_csv(args.timing_csv), seed=args.seed)
    }
    if args.grader1_csv and args.grader2_csv and args.key_csv:
        key_map = {
            str(r["blind_id"]).strip(): str(r["condition"]).strip().lower()
            for r in _read_csv(args.key_csv)
        }
        result["quality"] = score_blinded_rubric(
            _read_csv(args.grader1_csv),
            _read_csv(args.grader2_csv),
            key_map,
            seed=args.seed,
        )

    rendered = json.dumps(result, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
