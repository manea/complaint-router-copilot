"""Enrich human_study_summary.json and plot Fig 6 (user study timing & quality)."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import cohen_kappa_score

from eval.run_eval import C_GRAY, C_ORANGE, C_TEAL, FIGURES_DIR
from eval.score_user_study import RUBRIC_DIMS, bootstrap_ci, score_timing_rows


def _per_grader_breakdown(
    grader_rows: list[dict[str, Any]],
    key_map: dict[str, str],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    by_cond_comp: dict[str, list[float]] = {"manual": [], "copilot": []}
    by_dim: dict[str, dict[str, list[float]]] = {
        d: {"manual": [], "copilot": []} for d in RUBRIC_DIMS
    }
    for row in grader_rows:
        bid = str(row["blind_id"]).strip()
        cond = key_map.get(bid)
        if cond not in {"manual", "copilot"}:
            continue
        vals = [float(row[f"rubric_{d}"]) for d in RUBRIC_DIMS]
        for d, v in zip(RUBRIC_DIMS, vals, strict=True):
            by_dim[d][cond].append(v)
        by_cond_comp[cond].append(float(np.mean(vals)))

    return {
        "n_manual": len(by_cond_comp["manual"]),
        "n_copilot": len(by_cond_comp["copilot"]),
        "manual_composite_mean": round(float(np.mean(by_cond_comp["manual"])), 4),
        "manual_composite_ci95": list(bootstrap_ci(by_cond_comp["manual"], seed=seed)),
        "copilot_composite_mean": round(float(np.mean(by_cond_comp["copilot"])), 4),
        "copilot_composite_ci95": list(bootstrap_ci(by_cond_comp["copilot"], seed=seed)),
        "delta": round(
            float(np.mean(by_cond_comp["copilot"]) - np.mean(by_cond_comp["manual"])), 4
        ),
        "by_dimension": {
            d: {
                "manual_mean": round(float(np.mean(vals["manual"])), 4),
                "copilot_mean": round(float(np.mean(vals["copilot"])), 4),
            }
            for d, vals in by_dim.items()
        },
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _compute_itt_sensitivity(raw_sqlite_path: Path) -> dict[str, Any] | None:
    if not raw_sqlite_path.exists():
        return None
    conn = sqlite3.connect(str(raw_sqlite_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT participant_id, condition, handling_time_ms, reply_text "
                "FROM user_study_events WHERE submitted_at IS NOT NULL"
            ).fetchall()
        ]
    finally:
        conn.close()

    by_p: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_p[str(r["participant_id"])].append(r)

    paired: list[dict[str, Any]] = []
    for pid, p_rows in by_p.items():
        if {r["condition"] for r in p_rows} == {"manual", "copilot"}:
            for r in p_rows:
                paired.append(
                    {
                        "participant_id": pid,
                        "condition": r["condition"],
                        "handling_time_ms": r["handling_time_ms"],
                    }
                )
    if not paired:
        return None
    stats = score_timing_rows(paired, seed=42)
    return {
        "n_participants": stats["n_participants"],
        "total_tickets": stats["total_tickets"],
        "manual_mean_of_medians_s": stats["manual_mean_of_medians_s"],
        "copilot_mean_of_medians_s": stats["copilot_mean_of_medians_s"],
        "median_time_reduction_pct": stats["median_time_reduction_pct"],
        "mean_time_reduction_pct": stats["mean_time_reduction_pct"],
        "wilcoxon_stat": stats["wilcoxon_stat"],
        "wilcoxon_p_value": stats["wilcoxon_p_value"],
        "excluded_paste_protocol_violators": {
            "criterion": "manual_writing_speed > 150 WPM (external LLM paste)",
            "P-FE3L": "784.1-798.8 WPM manual (965-1,015 chars in 14.5-15.5s)",
            "P-NKXF": "158.6-169.1 WPM manual (437-488 chars in 33.1-34.6s)",
        },
    }


def _plot_fig6(
    summary: dict[str, Any],
    human_bd: dict[str, Any],
    judge_bd: dict[str, Any],
    out_fig: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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

    timing = summary["timing"]
    per_p = sorted(timing["per_participant"], key=lambda r: -r["time_reduction_pct"])
    labels = [r["participant_id"] for r in per_p]
    man_s = [r["manual_median_s"] for r in per_p]
    cop_s = [r["copilot_median_s"] for r in per_p]
    reds = [r["time_reduction_pct"] for r in per_p]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=300)

    # Panel A: Per-participant median handling time
    x = np.arange(len(labels))
    w = 0.36
    b_man = ax1.bar(x - w / 2, man_s, w, label="Manual Control", color=C_GRAY)
    b_cop = ax1.bar(x + w / 2, cop_s, w, label="AI Copilot", color=C_TEAL)

    for bar, val in zip(b_man, man_s, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 4,
            f"{val:.0f}s",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#333333",
        )
    for bar, val, red in zip(b_cop, cop_s, reds, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2 + 0.03,
            val + 4,
            f"{val:.0f}s\n(-{red:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=6.6,
            fontweight="bold",
            color="#006b4f",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylim(0, max(man_s) + 52)
    ax1.set_ylabel("Median Handling Time per Ticket (s)")
    n_paired_tkts = sum(r["n_manual"] + r["n_copilot"] for r in per_p)
    ax1.set_title(
        f"A. Live Study Speed (n={timing['n_participants']}, {n_paired_tkts} paired tkts | "
        f"Mean -{timing['mean_time_reduction_pct']:.1f}%, "
        f"Wilcoxon p={timing['wilcoxon_p_value']:.4f})",
        fontsize=8.2,
    )
    ax1.legend(loc="upper right", frameon=True, fontsize=7.4)

    # Panel B: Blinded Rubric Quality (1-5): 2 Humans Pooled & Blind LLM Judge
    dims = ["resolves_issue", "follows_policy", "tone", "composite"]
    dim_names = ["Resolves\nIssue", "Follows\nPolicy", "Tone", "Composite"]
    x2 = np.arange(len(dims))
    w2 = 0.19

    def _vals(bd: dict[str, Any], side: str) -> list[float]:
        out = [bd["by_dimension"][d][f"{side}_mean"] for d in RUBRIC_DIMS]
        out.append(bd[f"{side}_composite_mean"])
        return out

    qual = summary["quality"]
    hm_vals = _vals(qual, "manual")
    hc_vals = _vals(qual, "copilot")
    jm_vals = _vals(judge_bd, "manual")
    jc_vals = _vals(judge_bd, "copilot")

    bars = [
        (
            ax2.bar(x2 - 1.5 * w2, hm_vals, w2, label="Manual (2 Humans)", color=C_GRAY),
            hm_vals,
        ),
        (
            ax2.bar(x2 - 0.5 * w2, hc_vals, w2, label="Copilot (2 Humans)", color=C_TEAL),
            hc_vals,
        ),
        (
            ax2.bar(
                x2 + 0.5 * w2, jm_vals, w2, label="Manual (Blind Haiku 4.5)", color="#c7d5e8"
            ),
            jm_vals,
        ),
        (
            ax2.bar(
                x2 + 1.5 * w2, jc_vals, w2, label="Copilot (Blind Haiku 4.5)", color=C_ORANGE
            ),
            jc_vals,
        ),
    ]
    for grp, vals in bars:
        for bar, v in zip(grp, vals, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.06,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=0,
            )

    min_bar = min(hm_vals + hc_vals + jm_vals + jc_vals)
    hum_delta = float(qual["quality_delta_copilot_minus_manual"])
    ax2.set_xticks(x2)
    ax2.set_xticklabels(dim_names, fontsize=8.0)
    ax2.set_ylim(max(0.0, min(2.0, min_bar - 0.35)), 5.85)
    ax2.set_ylabel("Blinded Rubric Score (1-5 scale)")
    n_j = int(judge_bd["n_manual"] + judge_bd["n_copilot"])
    ax2.set_title(
        f"B. Blinded Quality (2 Humans n={qual['n_scored_replies']}: {hum_delta:+.2f} | "
        f"Haiku 4.5 n={n_j}: {judge_bd['delta']:+.2f})",
        fontsize=8.0,
    )
    ax2.legend(loc="upper center", frameon=True, fontsize=6.9, ncol=2)

    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _pairwise_quad_kappa(
    rows1: list[dict[str, Any]], rows2: list[dict[str, Any]]
) -> dict[str, float]:
    m1 = {str(r["blind_id"]).strip(): r for r in rows1}
    m2 = {str(r["blind_id"]).strip(): r for r in rows2}
    shared = sorted(set(m1) & set(m2))
    out: dict[str, float] = {}
    for dim in RUBRIC_DIMS:
        y1 = [int(round(float(m1[b][f"rubric_{dim}"]))) for b in shared]
        y2 = [int(round(float(m2[b][f"rubric_{dim}"]))) for b in shared]
        out[dim] = round(float(cohen_kappa_score(y1, y2, weights="quadratic")), 4)
    out["mean"] = round(float(np.mean(list(out.values()))), 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich human_study_summary.json and plot Fig 6.")
    parser.add_argument("--human-dir", type=Path, default=Path("eval/results/human_study"))
    parser.add_argument(
        "--raw-backup", type=Path, default=Path("data/study_live_raw_backup_n9.sqlite3")
    )
    parser.add_argument("--human-grader", type=str, default="G-6CGA")
    parser.add_argument("--human-grader2", type=str, default="G-5W96")
    parser.add_argument("--judge-grader", type=str, default="LLM_JUDGE_CLAUDE_HAIKU_4_5")
    parser.add_argument(
        "--out-fig", type=Path, default=FIGURES_DIR / "fig6_user_study.png"
    )
    args = parser.parse_args()

    summary_path = args.human_dir / "human_study_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    key_map = {
        r["blind_id"].strip(): r["condition"].strip().lower()
        for r in _read_csv(args.human_dir / "unblinding_key.csv")
    }
    human_rows = _read_csv(args.human_dir / f"grader_{args.human_grader}.csv")
    human2_rows = _read_csv(args.human_dir / f"grader_{args.human_grader2}.csv")
    judge_rows = _read_csv(args.human_dir / f"grader_{args.judge_grader}.csv")

    human_bd = _per_grader_breakdown(human_rows, key_map)
    human2_bd = _per_grader_breakdown(human2_rows, key_map)
    judge_bd = _per_grader_breakdown(judge_rows, key_map)

    summary["human_grader_only"] = {"grader_id": args.human_grader, **human_bd}
    summary["human_grader_2_only"] = {"grader_id": args.human_grader2, **human2_bd}
    summary["human1_vs_llm_judge_kappa"] = _pairwise_quad_kappa(human_rows, judge_rows)
    judge_meta_path = args.human_dir / "llm_judge_metadata.json"
    judge_meta = (
        json.loads(judge_meta_path.read_text(encoding="utf-8"))
        if judge_meta_path.exists()
        else {}
    )
    summary["llm_judge_only"] = {
        "grader_id": args.judge_grader,
        "model_id": judge_meta.get("model_id", "unknown"),
        "total_cost_usd": judge_meta.get("total_cost_usd", 0.0),
        **judge_bd,
    }
    itt = _compute_itt_sensitivity(args.raw_backup)
    if itt is not None:
        summary["intent_to_treat_sensitivity_n9"] = itt

    _plot_fig6(summary, human_bd, judge_bd, args.out_fig)
    summary["figure"] = str(args.out_fig)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
