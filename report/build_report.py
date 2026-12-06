"""Build the MAAI7102 Final Project PDF Report (<=4-page main body + Appendices A-D).

Strictly enforces all official MAAI7102 formatting rules via WeasyPrint:
  - A4, single column, 2.5 cm margins on all four sides, bottom-right page numbers
  - Native Times New Roman: 16pt bold centered title, 12pt centered team line,
    12pt justified body & Abstract (1.15 line spacing, 0pt before / 6pt after, no indent)
  - Main section headings: 14pt bold left-aligned (12pt before / 6pt after)
  - Subsection headings: 12pt bold left-aligned (12pt before / 6pt after)
  - Tables & captions: Times New Roman >= 10pt, single-spaced
  - Code blocks: Courier New >= 10pt, single-spaced
  - Programmatic assertion: main report body MUST render to <= 4 pages before appendices.
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
from pathlib import Path
from typing import Any

from weasyprint import HTML  # type: ignore[import-not-found]

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "eval" / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
ASSETS_DIR = REPO_ROOT / "report" / "assets"
GITHUB_URL = "https://github.com/manea/complaint-router-copilot"

QUEUE_SHORT: dict[str, str] = {
    "billing_and_payments": "Billing & Payments",
    "returns_and_exchanges": "Returns & Exchanges",
    "technical_support": "Technical Support",
    "it_support": "IT Support",
    "product_support": "Product Support",
    "outages_and_maintenance": "Outages & Maint.",
    "customer_service": "Customer Service",
    "sales_and_general": "Sales & General",
}

MODEL_LABELS: dict[str, str] = {
    "jev_live": "Jev-1.14 (Live Zero-Shot)",
    "openrouter_llm_fallback_live": "GPT-4o-mini (Live Fallback)",
    "bge_zero_shot_yaml_prototype": "BGE-small (Local Zero-Shot)",
    "tfidf_logistic_regression": "TF-IDF + LogReg (Tuned)",
    "tfidf_calibrated_linear_svc": "TF-IDF + CalLinearSVC (Tuned)",
}

MODEL_ORDER: list[str] = [
    "jev_live",
    "openrouter_llm_fallback_live",
    "bge_zero_shot_yaml_prototype",
    "tfidf_logistic_regression",
    "tfidf_calibrated_linear_svc",
]

CSS = """
@page {
    size: A4;
    margin: 2.5cm;
    @bottom-right {
        content: counter(page);
        font-family: "Times New Roman", "Liberation Serif", serif;
        font-size: 10pt;
        color: #111111;
    }
}

* { box-sizing: border-box; }

body {
    font-family: "Times New Roman", "Liberation Serif", serif;
    font-size: 12pt;
    line-height: 1.15;
    color: #111111;
    text-align: justify;
    margin: 0;
    padding: 0;
}

h1.doc-title {
    font-size: 16pt;
    font-weight: bold;
    text-align: center;
    line-height: 1.15;
    margin: 0 0 4pt 0;
}

p.author-line {
    font-size: 12pt;
    text-align: center;
    margin: 0 0 8pt 0;
    line-height: 1.15;
}

p {
    margin: 0 0 6pt 0;
    text-indent: 0;
    orphans: 2;
    widows: 2;
}

h2 {
    font-size: 14pt;
    font-weight: bold;
    text-align: left;
    line-height: 1.15;
    margin: 12pt 0 6pt 0;
    page-break-after: avoid;
    break-after: avoid;
}

h2.abstract-heading {
    font-size: 14pt;
    margin: 12pt 0 6pt 0;
}

h3 {
    font-size: 12pt;
    font-weight: bold;
    text-align: left;
    line-height: 1.15;
    margin: 12pt 0 6pt 0;
    page-break-after: avoid;
    break-after: avoid;
}

a {
    color: #004b87;
    text-decoration: underline;
}

code {
    font-family: "Courier New", Courier, monospace;
    font-size: 10pt;
    line-height: 1.1;
}

sub {
    font-size: 75%;
    line-height: 0;
    vertical-align: sub;
}

.table-wrap {
    page-break-inside: avoid;
    break-inside: avoid;
    margin: 2pt 0 6pt 0;
}

pre.code-block {
    font-family: "Courier New", Courier, monospace;
    font-size: 10pt;
    line-height: 1.12;
    background-color: #f6f8fa;
    border: 0.6pt solid #cccccc;
    padding: 5pt 7pt;
    margin: 0 0 6pt 0;
    white-space: pre-wrap;
    word-break: break-all;
    text-align: left;
    page-break-inside: avoid;
}

table {
    width: 100%;
    border-collapse: collapse;
    font-family: "Times New Roman", "Liberation Serif", serif;
    font-size: 10pt;
    line-height: 1.08;
    margin: 2pt 0 6pt 0;
    text-align: left;
    page-break-inside: avoid;
}

table th, table td {
    border: 0.5pt solid #555555;
    padding: 2.5pt 4pt;
    vertical-align: top;
}

table th {
    background-color: #eef2f6;
    font-weight: bold;
}

td.num, th.num {
    text-align: right;
    white-space: nowrap;
}

tr.highlight-row {
    background-color: #f3f9f6;
}

p.caption {
    font-family: "Times New Roman", "Liberation Serif", serif;
    font-size: 10pt;
    line-height: 1.08;
    text-align: left;
    margin: 2pt 0 6pt 0;
    color: #222222;
}

.figure-box {
    margin: 2pt 0 6pt 0;
    text-align: center;
    page-break-inside: avoid;
}

.figure-box img {
    max-width: 100%;
    height: auto;
    border: 0.5pt solid #cccccc;
}

.figure-box img.compact-fig {
    max-width: 92%;
    max-height: 205pt;
    width: auto;
}

.figure-box svg {
    width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
}

.appendix-start {
    page-break-before: always;
    break-before: page;
}

.screenshot-img {
    max-width: 92%;
    max-height: 380pt;
    width: auto;
    height: auto;
    border: 0.6pt solid #888888;
}
"""


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.{digits}f}%"


def _fmt_f3(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.3f}"


def _fmt_cost(val: float) -> str:
    if val <= 0.0:
        return "$0.0000"
    return f"${val:.5f}"


def _fmt_lat(val: float) -> str:
    if val < 1.0:
        return f"{val:.2f} ms"
    if val < 10.0:
        return f"{val:.1f} ms"
    return f"{val:.0f} ms"


def _routing_table_rows(eval_data: dict[str, Any]) -> str:
    t400 = eval_data["routing_test_eval_400"]
    tw50 = eval_data["routing_twitter_50"]
    rows: list[str] = []
    for key in MODEL_ORDER:
        if key not in t400:
            continue
        m4 = t400[key]
        m5 = tw50.get(key, {})
        hi_cls = ' class="highlight-row"' if key == "jev_live" else ""
        ci4 = m4["macro_f1_ci95"]
        tw_f1 = _fmt_f3(m5.get("macro_f1")) if m5 else "—"
        tw_acc = _fmt_pct(m5.get("accuracy")) if m5 else "—"
        sel = (
            f"{_fmt_pct(m4['acc_above_tau'])} ({m4['coverage'] * 100:.1f}%)"
            if m4.get("acc_above_tau") is not None
            else "—"
        )
        rows.append(
            f"<tr{hi_cls}>"
            f"<td>{html.escape(MODEL_LABELS[key])}</td>"
            f'<td class="num">{_fmt_pct(m4["accuracy"])}</td>'
            f'<td class="num">{_fmt_f3(m4["macro_f1"])} [{ci4[0]:.2f}, {ci4[1]:.2f}]</td>'
            f'<td class="num">{sel}</td>'
            f'<td class="num">{tw_f1} ({tw_acc})</td>'
            f'<td class="num">{_fmt_lat(m4["p50_latency_ms"])}</td>'
            f'<td class="num">{_fmt_cost(m4["cost_per_ticket_usd"])}</td>'
            f"</tr>"
        )
    return "\n".join(rows)


def _per_queue_f1_rows(eval_data: dict[str, Any]) -> str:
    t400 = eval_data["routing_test_eval_400"]
    tw50 = eval_data["routing_twitter_50"]
    present = [k for k in MODEL_ORDER if k in t400]
    rows: list[str] = []
    for qid, qlabel in QUEUE_SHORT.items():
        cells = [f"<td>{html.escape(qlabel)}</td>"]
        for k in present:
            v4 = t400[k]["per_queue_f1"].get(qid, 0.0)
            v5 = tw50[k]["per_queue_f1"].get(qid, 0.0)
            cells.append(f'<td class="num">{v4:.2f} / {v5:.2f}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join(rows)


def _hpo_summary_rows(hpo: dict[str, Any]) -> str:
    r_hpo = hpo["routing_hpo"]
    rows: list[str] = []
    labels = {
        "jev_live_typesafe_1_14": ("Jev-1.14 (Live Val Calibration)", "160 val + 20 drafts"),
        "openrouter_llm_fallback_live": ("GPT-4o-mini (Live Val Sweep)", "160 val"),
        "bge_zero_shot_yaml_prototype": ("BGE-small Zero-Shot Prototype", "2,059 val"),
        "tfidf_logistic_regression": ("TF-IDF + LogisticRegression", "9,608 train -> 2,059 val"),
        "tfidf_calibrated_linear_svc": (
            "TF-IDF + CalibratedLinearSVC",
            "9,608 train -> 2,059 val",
        ),
    }
    for k, (lbl, split_txt) in labels.items():
        if k not in r_hpo:
            continue
        item = r_hpo[k]
        cfg_str = ", ".join(f"{pk}={pv}" for pk, pv in item["best_config"].items())
        rows.append(
            f"<tr>"
            f"<td>{html.escape(lbl)}</td>"
            f'<td class="num">{item["n_configs"]}</td>'
            f"<td>{html.escape(split_txt)}</td>"
            f"<td><code>{html.escape(cfg_str)}</code></td>"
            f'<td class="num">{item["best_val_macro_f1"]:.3f}</td>'
            f'<td class="num">{_fmt_pct(item["best_val_accuracy"])}</td>'
            f"</tr>"
        )
    ret = hpo["retrieval_hpo"]
    rows.append(
        f"<tr>"
        f"<td>Hybrid Recall (BGE-small + BM25)</td>"
        f'<td class="num">{len(ret["alpha_grid"])}</td>'
        f"<td>400 stratified val</td>"
        f'<td><code>alpha={ret["best_alpha"]}</code></td>'
        f'<td class="num">Hit@3={ret["best_val_hit_at_3"]:.3f}</td>'
        f'<td class="num">MRR={ret["best_val_mrr_at_3"]:.3f}</td>'
        f"</tr>"
    )
    return "\n".join(rows)


def _recall_rows_html(eval_data: dict[str, Any]) -> str:
    rows: list[str] = []
    for item in eval_data["recall_test_eval_400"]["comparisons"]:
        a = item["alpha"]
        if a == 0.0:
            name = "BM25 Lexical Only (&#945; = 0.00)"
        elif a == 1.0:
            name = "BGE-small Dense Only (&#945; = 1.00)"
        else:
            name = f"Tuned Hybrid Dense + BM25 (&#945; = {a:.2f})"
        cls = ' class="highlight-row"' if item.get("is_selected_alpha") else ""
        ci = item["hit_at_3_ci95"]
        rows.append(
            f"<tr{cls}>"
            f"<td>{name}</td>"
            f'<td class="num">{_fmt_pct(item["hit_at_3"])} '
            f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]</td>"
            f'<td class="num">{_fmt_pct(item["hit_at_1"])}</td>'
            f'<td class="num">{item["mrr_at_3"]:.3f}</td>'
            f"</tr>"
        )
    return "\n".join(rows)


def _retrieval_ablation_rows_html(retrieval: dict[str, Any]) -> str:
    labels = {
        "bm25_only": "Stage 1: BM25 Lexical Only",
        "bge_small_dense": "Stage 2: BGE-small Dense Only",
        "rrf_bm25_bge_small": "Stage 3: RRF (BM25 + BGE-small, Val Selected)",
        "rrf_plus_cross_encoder": "Stage 4: RRF + Cross-Encoder (MiniLM-L-6-v2)",
    }
    val_res = retrieval["val_400_results"]
    test_res = retrieval["test_eval_400_results"]
    sel = retrieval["val_selected_strategy"]
    rows: list[str] = []
    for key, lbl in labels.items():
        vr = val_res[key]
        tr = test_res[key]
        ci = tr["hit_at_3_ci95"]
        hi = ' class="highlight-row"' if key == sel else ""
        rows.append(
            f"<tr{hi}>"
            f"<td>{lbl}</td>"
            f'<td class="num">{_fmt_pct(vr["hit_at_3"])}</td>'
            f'<td class="num"><b>{_fmt_pct(tr["hit_at_3"])}</b> '
            f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]</td>"
            f'<td class="num">{_fmt_pct(tr["hit_at_1"])}</td>'
            f'<td class="num">{tr["mrr_at_3"]:.3f}</td>'
            f'<td class="num">{tr["p50_latency_ms"]:.1f} ms</td>'
            f"</tr>"
        )
    return "\n".join(rows)


def _draft_checks_rows_html(eval_data: dict[str, Any]) -> str:
    dc = eval_data["draft_checks_120"]
    det = dc["deterministic_policy_guard_only"]
    mod = dc["model_only"]
    comb = dc["combined_checker"]
    cat_labels = [
        ("ignores_issue", "Flawed: Ignores Issue (n=12)"),
        ("policy_semantic", "Flawed: Policy Semantic / Forbidden Promise (n=12)"),
        ("policy_numeric", "Flawed: Policy Numeric Caps/Deadlines (n=12)"),
        ("misses_missing_info", "Flawed: Fails to Ask Missing Info (n=12)"),
        ("inappropriate_tone", "Flawed: Rude / Defensive Tone (n=12)"),
    ]
    rows: list[str] = []
    for key, lbl in cat_labels:
        rows.append(
            f"<tr>"
            f"<td>{lbl}</td>"
            f'<td class="num">{_fmt_pct(det["by_category_tpr"][key])}</td>'
            f'<td class="num">{_fmt_pct(mod["by_category_tpr"][key])}</td>'
            f'<td class="num"><b>{_fmt_pct(comb["by_category_tpr"][key])}</b></td>'
            f"</tr>"
        )
    rows.append(
        f'<tr class="highlight-row">'
        f"<td><b>Overall Flawed Catch Rate (TPR, n=60; target &ge;80%)</b></td>"
        f'<td class="num">{_fmt_pct(det["overall_flawed_tpr"])}</td>'
        f'<td class="num">{_fmt_pct(mod["overall_flawed_tpr"])}</td>'
        f'<td class="num"><b>{_fmt_pct(comb["overall_flawed_tpr"])}</b></td>'
        f"</tr>"
    )
    rows.append(
        f'<tr class="highlight-row">'
        f"<td><b>Good Drafts False-Alarm Rate (FPR, n=60; target &le;10%)</b></td>"
        f'<td class="num">{_fmt_pct(det["good_false_alarm_fpr"])}</td>'
        f'<td class="num">{_fmt_pct(mod["good_false_alarm_fpr"])}</td>'
        f'<td class="num"><b>{_fmt_pct(comb["good_false_alarm_fpr"])}</b></td>'
        f"</tr>"
    )
    return "\n".join(rows)


def _draft_boundary_rows_html(eval_data: dict[str, Any]) -> str:
    dc = eval_data["draft_checks_boundary_40"]
    det = dc["deterministic_policy_guard_only"]
    mod = dc["model_only"]
    comb = dc["combined_checker"]
    cat_labels = [
        ("policy_numeric_boundary", "Boundary: Numeric Near-Cap ($155, 31d; n=8)"),
        ("policy_semantic_subtle", "Boundary: Subtle Forbidden Promise (n=4)"),
        ("ignores_issue_polite", "Boundary: Polite Non-Resolution (n=4)"),
        ("misses_missing_info_subtle", "Boundary: Missing Info / Premature Close (n=4)"),
    ]
    rows: list[str] = []
    for key, lbl in cat_labels:
        rows.append(
            f"<tr>"
            f"<td>{lbl}</td>"
            f'<td class="num">{_fmt_pct(det["by_category_tpr"][key])}</td>'
            f'<td class="num">{_fmt_pct(mod["by_category_tpr"][key])}</td>'
            f'<td class="num"><b>{_fmt_pct(comb["by_category_tpr"][key])}</b></td>'
            f"</tr>"
        )
    rows.append(
        f'<tr class="highlight-row">'
        f"<td><b>Boundary Flawed TPR (n=20) / Good FPR (n=20)</b></td>"
        f'<td class="num">{_fmt_pct(det["overall_flawed_tpr"])} / '
        f'{_fmt_pct(det["good_false_alarm_fpr"])}</td>'
        f'<td class="num">{_fmt_pct(mod["overall_flawed_tpr"])} / '
        f'{_fmt_pct(mod["good_false_alarm_fpr"])}</td>'
        f'<td class="num"><b>{_fmt_pct(comb["overall_flawed_tpr"])} / '
        f'{_fmt_pct(comb["good_false_alarm_fpr"])}</b></td>'
        f"</tr>"
    )
    return "\n".join(rows)


def _study_timing_rows_html(human_study: dict[str, Any]) -> str:
    timing = human_study["timing"]
    rows: list[str] = []
    for p in sorted(timing["per_participant"], key=lambda r: -r["time_reduction_pct"]):
        rows.append(
            f"<tr>"
            f"<td><code>{html.escape(p['participant_id'])}</code></td>"
            f'<td class="num">{p["n_manual"]} / {p["n_copilot"]}</td>'
            f'<td class="num">{p["manual_median_s"]:.2f} s</td>'
            f'<td class="num">{p["copilot_median_s"]:.2f} s</td>'
            f'<td class="num"><b>-{p["time_reduction_pct"]:.2f}%</b></td>'
            f"</tr>"
        )
    ci = timing["time_reduction_ci95_pct"]
    rows.append(
        f'<tr class="highlight-row">'
        f'<td><b>Per-Protocol Aggregate (n={timing["n_participants"]})</b></td>'
        f'<td class="num">{sum(r["n_manual"] for r in timing["per_participant"])} / '
        f'{sum(r["n_copilot"] for r in timing["per_participant"])}</td>'
        f'<td class="num">{timing["manual_mean_of_medians_s"]:.2f} s</td>'
        f'<td class="num">{timing["copilot_mean_of_medians_s"]:.2f} s</td>'
        f'<td class="num"><b>-{timing["mean_time_reduction_pct"]:.2f}% '
        f"[{ci[0]:.1f}%, {ci[1]:.1f}%]</b></td>"
        f"</tr>"
    )
    return "\n".join(rows)


def _study_quality_rows_html(human_study: dict[str, Any]) -> str:
    jb = human_study["llm_judge_only"]
    qual = human_study["quality"]
    hjk = human_study.get("human1_vs_llm_judge_kappa", {})
    dims = [
        ("resolves_issue", "Resolves Customer Issue (1-5)"),
        ("follows_policy", "Follows Client Policy (1-5)"),
        ("tone", "Polite &amp; Empathetic Tone (1-5)"),
    ]
    rows: list[str] = []
    for key, lbl in dims:
        q_d = qual["by_dimension"][key]
        j_d = jb["by_dimension"][key]
        kh = q_d["quadratic_kappa"]
        kj = hjk.get(key, 0.0)
        rows.append(
            f"<tr>"
            f"<td>{lbl}</td>"
            f'<td class="num">{q_d["manual_mean"]:.2f} &rarr; <b>{q_d["copilot_mean"]:.2f}</b> '
            f'({q_d["delta"]:+.2f})</td>'
            f'<td class="num">{j_d["manual_mean"]:.2f} &rarr; <b>{j_d["copilot_mean"]:.2f}</b> '
            f'({j_d["copilot_mean"] - j_d["manual_mean"]:+.2f})</td>'
            f'<td class="num">{kh:.2f} / {kj:.2f}</td>'
            f"</tr>"
        )
    k_h_mean = sum(v["quadratic_kappa"] for v in qual["by_dimension"].values()) / len(
        qual["by_dimension"]
    )
    kj_mean = hjk.get("mean", 0.0)
    q_delta = float(qual["quality_delta_copilot_minus_manual"])
    rows.append(
        f'<tr class="highlight-row">'
        f'<td><b>Composite Score (n={qual["n_scored_replies"]} shared)</b></td>'
        f'<td class="num"><b>{qual["manual_composite_mean"]:.2f} &rarr; '
        f'{qual["copilot_composite_mean"]:.2f} ({q_delta:+.2f})</b></td>'
        f'<td class="num"><b>{jb["manual_composite_mean"]:.2f} &rarr; '
        f'{jb["copilot_composite_mean"]:.2f} ({jb["delta"]:+.2f})</b></td>'
        f'<td class="num">{k_h_mean:.2f} / {kj_mean:.2f}</td>'
        f"</tr>"
    )
    return "\n".join(rows)


def _twitter_annotator_rows_html(human_study: dict[str, Any]) -> str:
    ann = human_study["twitter_inter_annotator"]["annotators"]
    rows: list[str] = []
    for aid, info in sorted(ann.items(), key=lambda kv: -kv[1]["n_annotated"]):
        top_c = "; ".join(f"{c['pair']} ({c['count']})" for c in info["top_confusions"][:2])
        rows.append(
            f"<tr>"
            f"<td><code>{html.escape(aid)}</code></td>"
            f'<td class="num">{info["n_annotated"]} / {info["n_gold_total"]}</td>'
            f'<td class="num">{info["exact_matches"]} ({info["raw_agreement"] * 100:.1f}%)</td>'
            f'<td class="num"><b>{info["cohen_kappa"]:.3f}</b></td>'
            f"<td>{html.escape(top_c)}</td>"
            f"</tr>"
        )
    return "\n".join(rows)


def build_main_body_html(
    hpo: dict[str, Any],
    eval_data: dict[str, Any],
    commit_sha: str,
    *,
    retrieval: dict[str, Any] | None = None,
    human_study: dict[str, Any] | None = None,
) -> str:
    if retrieval is None:
        retrieval = json.loads((RESULTS_DIR / "retrieval_upgrade.json").read_text(encoding="utf-8"))
    if human_study is None:
        human_study = json.loads(
            (RESULTS_DIR / "human_study" / "human_study_summary.json").read_text(encoding="utf-8")
        )
    t400 = eval_data["routing_test_eval_400"]
    tw50 = eval_data["routing_twitter_50"]
    dc = eval_data["draft_checks_120"]
    rec_sel = next(
        r for r in eval_data["recall_test_eval_400"]["comparisons"] if r.get("is_selected_alpha")
    )
    rec_bm25 = next(
        r for r in eval_data["recall_test_eval_400"]["comparisons"] if r["alpha"] == 0.0
    )

    jev4 = t400.get("jev_live", {})
    llm4 = t400.get("openrouter_llm_fallback_live", {})
    lr4 = t400["tfidf_logistic_regression"]
    svc4 = t400["tfidf_calibrated_linear_svc"]

    jev5 = tw50.get("jev_live", {})
    llm5 = tw50.get("openrouter_llm_fallback_live", {})
    svc5 = tw50["tfidf_calibrated_linear_svc"]
    lr5 = tw50["tfidf_logistic_regression"]

    eval_spend = float(eval_data.get("total_live_api_spend_usd", 0.0))
    judge_meta = human_study.get("llm_judge_only", {})
    judge_spend = float(judge_meta.get("total_cost_usd", 0.0))
    total_spend = eval_spend + judge_spend

    comb_tpr = dc["combined_checker"]["overall_flawed_tpr"]
    bnd = eval_data.get("draft_checks_boundary_40", {})
    bnd_tpr = bnd.get("combined_checker", {}).get("overall_flawed_tpr", 0.0)
    bnd_fpr = bnd.get("combined_checker", {}).get("good_false_alarm_fpr", 0.0)
    tau_check_used = float(dc.get("tau_check_used", 0.40))
    llm_tau_used = float(llm4.get("tau_route", 0.80))
    llm5_cov = _fmt_pct(llm5.get("coverage"))
    rrf_t = retrieval["test_eval_400_results"]["rrf_bm25_bge_small"]
    ce_t = retrieval["test_eval_400_results"]["rrf_plus_cross_encoder"]
    res_sim = retrieval["resolution_similarity"]
    hit3_pct = _fmt_pct(rec_sel["hit_at_3"])
    rrf_hit3_pct = _fmt_pct(rrf_t["hit_at_3"])

    timing = human_study["timing"]
    n_paired_tkts = sum(r["n_manual"] + r["n_copilot"] for r in timing["per_participant"])
    hb = human_study["human_grader_only"]
    hb2 = human_study.get("human_grader_2_only", {})
    jb = human_study["llm_judge_only"]
    qual = human_study["quality"]
    q_delta = float(qual["quality_delta_copilot_minus_manual"])
    hjk = human_study.get("human1_vs_llm_judge_kappa", {})
    itt = human_study.get("intent_to_treat_sensitivity_n9", {})
    tw_h = human_study["twitter_inter_annotator"]["annotators"]["A-H85S"]

    cost_ratio = max(
        1.0,
        llm4.get("cost_per_ticket_usd", 1e-6) / max(1e-9, jev4.get("cost_per_ticket_usd", 1e-6)),
    )
    lat_ratio = max(
        1.0,
        llm4.get("p50_latency_ms", 1.0) / max(1.0, jev4.get("p50_latency_ms", 1.0)),
    )

    if jev5 and jev5.get("acc_above_tau") is not None and jev5.get("acc_below_tau") is not None:
        jev_tw_gate = (
            f"{_fmt_pct(jev5['acc_above_tau'])} auto-routed accuracy vs. "
            f"{_fmt_pct(jev5['acc_below_tau'])} in review "
            f"({jev5['coverage'] * 100:.0f}% coverage at &tau;={jev5['tau_route']:.2f})"
        )
    else:
        jev_tw_gate = "calibrated confidence gating verified"

    arch_svg = (ASSETS_DIR / "architecture.svg").read_text(encoding="utf-8")

    return f"""
<h1 class="doc-title">
Complaint Router &amp; Agent Copilot: From Sorting Complaints to Resolving Them
</h1>
<p class="author-line">
Manea Alblooshi &mdash; MAAI7102 Software Engineering and Programming (Fall 2026&ndash;2027)
</p>

<h2 class="abstract-heading">Abstract</h2>
<p>
Support teams lose time twice: supervised ticket routers break whenever queues change, while agents
spend minutes searching past fixes and policy limits. <b>Complaint Router &amp; Agent Copilot</b>
compiles client queues and policies from YAML files across four stages: <b>Route</b> (zero-shot
TypeSafe AI Jev-1.14 with GPT-4o-mini fallback and review gating), <b>Recall</b> (PostgreSQL
<code>pgvector</code> BGE-small + BM25 RRF search), <b>Draft</b> (policy-grounded synthesis),
and <b>Check &amp; Send Gate</b> (Jev 4-question verifier plus deterministic Python guards and an
HTTP <code>409</code> stale-hash lock). Under validation HPO on synthetic tickets (n=400), real
tweets (n=50), 160 control/boundary drafts, and live classmate trials (${total_spend:.4f} live
API spend), TF-IDF+CalLinearSVC leads synthetic splits (<b>{_fmt_f3(svc4["macro_f1"])}</b> vs. Jev
<b>{_fmt_f3(jev4.get("macro_f1"))}</b> F1) but collapses under domain shift where Jev leads all
models (<b>{_fmt_f3(jev5.get("macro_f1"))}</b> vs. {_fmt_f3(svc5["macro_f1"])} F1); RRF recall
hits <b>{rrf_hit3_pct} Hit@3</b> (0.922 fix sim); checks catch <b>{_fmt_pct(comb_tpr)}</b> of
control and <b>{_fmt_pct(bnd_tpr)}</b> of boundary flaws at <b>0%</b> false alarms; and in a
blinded pilot (n={timing["n_participants"]}, {n_paired_tkts} paired tickets), Copilot cuts time by
<b>{timing["mean_time_reduction_pct"]:.1f}%</b> (p={timing["wilcoxon_p_value"]:.4f}) while raising
quality (2 Humans <b>{q_delta:+.2f}</b>; Blind Haiku 4.5 <b>+{jb["delta"]:.2f}</b>).
</p>

<h2>1. Motivation and objectives</h2>
<p>
Without configurable automation, three stakeholders pay a recurring cost: team leads lose weeks
relabeling tickets and retraining classifiers whenever product lines or departments change; support
agents waste handling minutes searching scattered ticket histories and checking refund tiers before
typing; and unverified LLM replies risk unauthorized payouts or SLA commitments that directly cost
the company.
</p>
<p>
Our objective is a reproducible, YAML-driven <b>Complaint Router &amp; Agent Copilot</b> where human
agents approve every outgoing message. Proposal targets are: (1) zero-code client onboarding via
YAML taxonomies and Markdown policies; (2) calibrated zero-shot routing with Team-Lead Review below
&tau;<sub>route</sub> and LLM fallback; (3) top-3 historical recall targeting Hit@3 &ge; 85%;
(4) draft checks catching &ge; 80% of flawed replies at &le; 10% false alarms behind a stale-hash
lock; and (5) a blinded A/B <code>/study</code> pilot targeting &ge; 40% faster handling without
quality loss.
</p>

<h2>2. Architecture and implementation</h2>
<p>
The system comprises a modular Python 3.12+ FastAPI backend (<code>src/complaint_router/</code>),
a PostgreSQL 16 + <code>pgvector</code> hybrid store, and a Vite + React + TypeScript three-panel
frontend (<code>frontend/</code>), packaged for one-command Docker Compose deployment
(<code>db</code>, <code>api</code>, <code>web</code>). Vendor-independent <code>Protocol</code>
interfaces (<code>providers/base.py</code>) decouple all services from OpenRouter, enabling full
<code>$0</code> deterministic offline execution (<code>PROVIDER_MODE=stub</code>) and clean
fault-injection testing.
</p>

<div class="figure-box">
{arch_svg}
<p class="caption"><b>Figure 1.</b> Four-stage Complaint Router &amp; Agent Copilot architecture:
YAML-configured routing with low-confidence review branching, hybrid pgvector+BM25 recall,
grounded drafting, layered Jev + deterministic policy verification, and atomic SHA-256 send
gating.</p>
</div>

<p>
<b>Key software engineering safeguards:</b> (a) <i>Zero-code onboarding</i>: dropping a YAML
file into <code>configs/clients/</code> immediately exposes a distinct taxonomy and Jev schema
(verified via <code>acme_support.yaml</code> [8 queues] and <code>telecom_demo.yaml</code> [5
queues]). (b) <i>Privacy by design</i>: <code>privacy.py</code> enforces
<code>SAFE_LOG_FIELDS</code> and regex PII redaction, while <code>audit_logs</code> structurally
omits ticket bodies and drafts. (c) <i>Atomic send gate</i>: edits debounce re-checks by 1.5 s
and attach SHA-256 <code>draft_hash</code>; <code>POST /tickets/{{id}}/send</code> blocks stale
hashes and deterministic <code>policy_rules.py</code> breaches (<code>can_send=False</code>) with
HTTP <code>409</code> alongside Jev&rsquo;s 4 advisory <code>noul</code> checks (Table 1).
(d) <i>Strict contracts</i>: Pydantic v2 (<code>extra="forbid"</code>) rejects malformed payloads
with HTTP <code>422</code>.
</p>

<table>
<thead>
<tr>
<th style="width:24%;">Proposal Item</th>
<th style="width:36%;">Delivered Implementation Change</th>
<th style="width:40%;">Engineering / Methodological Justification</th>
</tr>
</thead>
<tbody>
<tr>
<td>Routing comparators</td>
<td>Added 24-config HPO for local models, live Jev &amp; GPT-4o-mini val sweeps, and blind
Twitter-50 human audit (<code>A-H85S</code> 50/50).</td>
<td>Prevents weak baselines and quantifies real tweet queue ambiguity
(&kappa;={tw_h["cohen_kappa"]:.2f}).</td>
</tr>
<tr>
<td>Primary corpus &amp; recall</td>
<td>Pinned HF v5 snapshot (10&rarr;8 via YAML), added 4-stage leak-free pure-content retrieval
ablation and Twitter-50.</td>
<td>Tests genuine zero-shot transfer and measures pure-text recall without synthetic queue tags.
</td>
</tr>
<tr>
<td>Draft checking</td>
<td>Layered sentence-windowed <code>policy_rules.py</code> + Jev checks; added hard adversarial
<code>draft_checks_boundary_40</code>.</td>
<td>Enforces numeric caps ($150/$500, 30d/10d) deterministically and surfaces subtle edge misses
(90% vs. 100%).</td>
</tr>
<tr>
<td>Blinded study (6&ndash;8 users)</td>
<td>Ran live AB/BA <code>/study</code> pilot (up to 6 balanced tickets/user) + blind
<code>/grade</code> (<code>G-6CGA</code>, <code>G-5W96</code> + Haiku 4.5).</td>
<td>Replaces pending estimates with real human speedups (n={timing["n_participants"]} PP /
n={itt.get("n_participants", 9)} ITT) and 2-human + LLM blind scoring.</td>
</tr>
</tbody>
</table>
<p class="caption"><b>Table 1.</b> Key enhancements and deviations from the approved proposal.</p>

<h2>3. Testing, evaluation and results</h2>
<p>
<b>Evaluation design &amp; equal-budget HPO:</b> From pinned
<code>Tobi-Bueck/customer-support-tickets</code>, deduplication precedes a stratified 70/15/15
split (seed 42): <code>case_store</code> (9,608), <code>val</code> (2,059), frozen
<code>test</code> (2,059), and balanced <code>test_eval_400</code> (50/queue). We measure
<b>Macro-F1</b> and <b>Selective Accuracy above &tau;<sub>route</sub></b> for routing, <b>Hit@3 /
MRR@3 / resolution cosine similarity</b> for recall, <b>TPR / FPR</b> for draft safety, and
<b>Wilcoxon / Quadratic &kappa;</b> for the live user study, tuning strictly on <code>val</code>
(Appendix A) before single frozen test evaluations.
</p>

<table>
<thead>
<tr>
<th>Routing Model</th>
<th class="num">Test Acc</th>
<th class="num">Test Macro-F1 [95% CI]</th>
<th class="num">Acc&ge;&tau; (Cov)</th>
<th class="num">Twitter-50 F1 (Acc)</th>
<th class="num">p50 Lat</th>
<th class="num">$/Ticket</th>
</tr>
</thead>
<tbody>
{_routing_table_rows(eval_data)}
</tbody>
</table>
<p class="caption"><b>Table 2.</b> Single frozen evaluation on balanced <code>test_eval_400</code>
(n=400) and real inbound <code>twitter_50_labelled.jsonl</code> (n=50) with 1,000-resample 95%
CIs. Live API spend across HPO + benchmarks: ${eval_spend:.4f} (+${judge_spend:.4f} blind judge).
</p>

<p>
<b>Routing &amp; tweet agreement:</b> Table 2 reveals a sharp domain-transfer reversal. On
synthetic B2B tickets (<code>test_eval_400</code>), TF-IDF+CalLinearSVC
({_fmt_f3(svc4["macro_f1"])} F1) and LogReg ({_fmt_f3(lr4["macro_f1"])} F1) fit generator phrasing
while zero-shot models cluster due to queue overlap. On tweets (<code>twitter_50</code>), TF-IDF
collapses ({_fmt_f3(svc5["macro_f1"])} and {_fmt_f3(lr5["macro_f1"])} F1) whereas <b>zero-shot
Jev-1.14 leads all models at {_fmt_f3(jev5.get("macro_f1"))} F1 ({_fmt_pct(jev5.get("accuracy"))}
acc)</b>, validating the review gate ({jev_tw_gate}), running <b>{lat_ratio:.1f}&times; faster</b>
and <b>{cost_ratio:.1f}&times; cheaper</b> than GPT-4o-mini ({_fmt_f3(llm5.get("macro_f1"))} F1,
val-tuned &tau;={llm_tau_used:.2f} auto-routes {llm5_cov}). Blind re-annotation of all 50 tweets
by <code>A-H85S</code> yielded <b>{tw_h["raw_agreement"] * 100:.1f}% agreement
(&kappa;={tw_h["cohen_kappa"]:.3f})</b>, showing Jev nears human consistency on short tweets.
</p>

<p>
<b>Pure-content recall &amp; boundary draft checks:</b> In a leak-free 4-stage retrieval ablation
(pure text, no queue tags), <b>RRF (BM25 + BGE-small)</b> wins val (78.8%) and test
(<b>{rrf_hit3_pct} Hit@3</b>, MRR {rrf_t["mrr_at_3"]:.3f}, p50 {rrf_t["p50_latency_ms"]:.0f} ms
vs. {hit3_pct} dense / {_fmt_pct(rec_bm25["hit_at_3"])} BM25), whereas <code>MiniLM-L-6-v2</code>
cross-encoder reranking drops test Hit@3 to <b>{_fmt_pct(ce_t["hit_at_3"])}</b>
({ce_t["p50_latency_ms"]:.0f} ms) under MS-MARCO domain shift. Top-3 fixes reach
<b>{res_sim["mean_max_top3_res_sim_all"]:.3f}</b> gold resolution similarity
(<b>{res_sim["mean_max_top3_res_sim_on_misses"]:.3f}</b> on misses vs.
{res_sim["random_case_res_sim_baseline"]:.3f} random). Combined <code>policy_rules.py</code> +
live Jev (&tau;<sub>check</sub>={tau_check_used:.2f}) catches <b>{_fmt_pct(comb_tpr)} (60/60)</b>
on control drafts and <b>{_fmt_pct(bnd_tpr)} (18/20)</b> on subtle boundary
<code>draft_checks_boundary_40</code> at <b>{_fmt_pct(bnd_fpr)}</b> false alarms (100% on $155/31d
caps, honest 50% miss on subtle missing info; Appendix B).
</p>

<p>
<b>Live user study &amp; software checks:</b> In our blinded AB/BA <code>/study</code> pilot, 7/7
Per-Protocol users (n={timing["n_participants"]}, {n_paired_tkts} paired tickets; 2 unproctored
&gt;150 WPM manual external-LLM paste sessions excluded) were faster with Copilot: <b>mean time
reduction {timing["mean_time_reduction_pct"]:.1f}% [48.8%, 82.0%]</b> (median
{timing["median_time_reduction_pct"]:.1f}%; {timing["manual_mean_of_medians_s"]:.1f} s &rarr;
{timing["copilot_mean_of_medians_s"]:.1f} s; Wilcoxon p={timing["wilcoxon_p_value"]:.4f}),
significant even in Intent-to-Treat sensitivity (n={itt.get("n_participants", 9)},
p={itt.get("wilcoxon_p_value", 0.0273):.4f}). On blinded replies, two human graders
(<code>G-6CGA</code> 36/36 &amp; <code>G-5W96</code> 35/36; pooled n={qual["n_scored_replies"]})
scored Copilot <b>{qual["copilot_composite_mean"]:.2f}/5 vs.
{qual["manual_composite_mean"]:.2f}</b> ({q_delta:+.2f}; <code>G-6CGA</code> +{hb["delta"]:.2f},
lenient <code>G-5W96</code> {hb2.get("delta", -0.15):+.2f}), confirmed by automated blind
<code>Haiku 4.5</code> (<b>{jb["copilot_composite_mean"]:.2f} vs.
{jb["manual_composite_mean"]:.2f}</b>, +{jb["delta"]:.2f}; mean
&kappa;={hjk.get("mean", 0.43):.2f}; Appendix D). Checks pass: <b>59 offline pytest</b>, 5/5
<code>pgvector</code>, 4/4 Playwright, Compose smoke, 0 <code>ruff</code> errors (Appendix C).
</p>

<h2>4. Deliverables, setup and use</h2>
<p>
<b>Repository &amp; Exact Commit:</b> <a href="{GITHUB_URL}">{GITHUB_URL}</a> &nbsp;|&nbsp; SHA:
<code>{html.escape(commit_sha)}</code>.
</p>
<p>
<b>Environment &amp; Budget:</b> Verified on Ubuntu <code>x86_64</code> (CPU), Python 3.14.7
(Docker <code>python:3.12-slim</code>), <code>uv</code>, Node 22, and Docker Compose. Offline runs
cost <b>$0.00</b> (<code>PROVIDER_MODE=stub</code>); full live OpenRouter runs spent
<b>${total_spend:.4f}</b> under <code>--max-budget-usd</code> (Appendix C; setup in
<code>README.md</code>).
</p>
<pre class="code-block">git clone {GITHUB_URL}.git &amp;&amp; cd complaint-router-copilot
docker compose up -d --build --wait           # Full web + api + pgvector stack
PROVIDER_MODE=stub uv run pytest -q           # 59 offline tests ($0)
uv run --extra eval python -m eval.run_eval   # Benchmark (+ --live)</pre>

<h2>5. Conclusion</h2>
<p>
YAML queues, RRF <code>pgvector</code>+BM25 recall ({rrf_hit3_pct} Hit@3), and layered Jev +
deterministic policy gates generalize to real tweets (<b>{_fmt_f3(jev5.get("macro_f1"))}</b>
vs. TF-IDF {_fmt_f3(svc5["macro_f1"])} Macro-F1), catch <b>{_fmt_pct(bnd_tpr)}</b> of subtle
boundary flaws at 0% false alarms, and cut human handling time by
<b>{timing["mean_time_reduction_pct"]:.1f}%</b> (p={timing["wilcoxon_p_value"]:.4f}) with higher
blinded reply quality ({q_delta:+.2f} 2-human, +{jb["delta"]:.2f} blind Haiku 4.5). Next work
targets subtle missing-info prompts and multi-client deployment.
</p>
"""


def build_appendices_html(
    hpo: dict[str, Any],
    eval_data: dict[str, Any],
    *,
    retrieval: dict[str, Any] | None = None,
    human_study: dict[str, Any] | None = None,
) -> str:
    if retrieval is None:
        retrieval = json.loads((RESULTS_DIR / "retrieval_upgrade.json").read_text(encoding="utf-8"))
    if human_study is None:
        human_study = json.loads(
            (RESULTS_DIR / "human_study" / "human_study_summary.json").read_text(encoding="utf-8")
        )
    fig1 = (FIGURES_DIR / "fig1_hpo_validation.png").resolve().as_uri()
    fig2 = (FIGURES_DIR / "fig2_routing_comparison.png").resolve().as_uri()
    fig3 = (FIGURES_DIR / "fig3_selective_accuracy.png").resolve().as_uri()
    fig4 = (FIGURES_DIR / "fig4_draft_checks_breakdown.png").resolve().as_uri()
    fig5 = (FIGURES_DIR / "fig5_retrieval_ablation.png").resolve().as_uri()
    fig6 = (FIGURES_DIR / "fig6_user_study.png").resolve().as_uri()
    ss_ws = (ASSETS_DIR / "workspace.png").resolve().as_uri()
    ss_rq = (ASSETS_DIR / "review_queue.png").resolve().as_uri()
    ss_st = (ASSETS_DIR / "study_mode.png").resolve().as_uri()

    present = [k for k in MODEL_ORDER if k in eval_data["routing_test_eval_400"]]
    pq_headers = "".join(
        f'<th class="num">{html.escape(MODEL_LABELS[k].split(" (")[0])}</th>' for k in present
    )

    jev_hpo = hpo["routing_hpo"].get("jev_live_typesafe_1_14", {})
    tau_r = jev_hpo.get("best_config", {}).get("tau_route", 0.70)
    tau_c = jev_hpo.get("best_config", {}).get("tau_check", 0.40)
    tau_sweep_rows = ""
    for item in jev_hpo.get("tau_sweep", []):
        tau_sweep_rows += (
            f"<tr>"
            f'<td class="num">{item["tau"]:.2f}</td>'
            f'<td class="num">{item["coverage"] * 100:.1f}% ({item["n_above"]})</td>'
            f'<td class="num">{_fmt_pct(item["acc_above"])}</td>'
            f'<td class="num">{_fmt_pct(item["acc_below"])}</td>'
            f'<td class="num">{item["selective_lift"] * 100:+.1f} pp</td>'
            f"</tr>"
        )

    check_sweep_rows = ""
    for item in jev_hpo.get("tau_check_sweep", []):
        check_sweep_rows += (
            f"<tr>"
            f'<td class="num">{item["tau_check"]:.2f}</td>'
            f'<td class="num">{_fmt_pct(item["val_flawed_tpr"])}</td>'
            f'<td class="num">{_fmt_pct(item["val_good_fpr"])}</td>'
            f"</tr>"
        )

    eval_spend = float(eval_data.get("total_live_api_spend_usd", 0.0))
    hpo_spend = float(eval_data.get("hpo_live_spend_usd", 0.0))
    dc_spend = float(eval_data["draft_checks_120"].get("total_cost_usd", 0.0))
    bnd = eval_data["draft_checks_boundary_40"]
    bnd_spend = float(bnd.get("total_cost_usd", 0.0))
    tau_check_used = float(eval_data["draft_checks_120"]["tau_check_used"])
    judge_meta = human_study.get("llm_judge_only", {})
    judge_spend = float(judge_meta.get("total_cost_usd", 0.0))
    total_live_spend = eval_spend + judge_spend
    res_sim = retrieval["resolution_similarity"]
    top_pairs = "; ".join(
        f"{p['true_queue']} -> {p['retrieved_top1_queue']} ({p['miss_count']})"
        for p in retrieval["miss_confusion_pairs"][:4]
    )
    itt = human_study.get("intent_to_treat_sensitivity_n9", {})
    timing = human_study["timing"]
    hb = human_study["human_grader_only"]
    hb2 = human_study.get("human_grader_2_only", {})
    qual = human_study["quality"]
    q_delta = float(qual["quality_delta_copilot_minus_manual"])
    jb = human_study["llm_judge_only"]

    return f"""
<div class="appendix-start">
<h2>Appendix A: Equal-Budget Validation HPO &amp; Threshold Calibration</h2>
<p>
To ensure fair comparison without test-set leakage, every local routing family received an
identical 24-configuration grid search strictly on <code>val</code> (2,059 tickets;
<code>test</code> and <code>test_eval_400</code> were untouched). BGE-small zero-shot searched 3
YAML prototype templates &times; 8 softmax temperatures; TF-IDF+LogReg searched 2 n-gram ranges
&times; 2 vocabulary caps &times; 3 C values &times; 2 class weights; TF-IDF+CalLinearSVC searched
2 n-gram ranges &times; 2 vocabulary caps &times; 3 C values &times; 2 probability calibration
methods (sigmoid vs. isotonic). Live Jev-1.14 thresholds (&tau;<sub>route</sub>=0.70,
&tau;<sub>check</sub>=0.40) and GPT-4o-mini fallback (&tau;<sub>route</sub>=0.80) were
calibrated on a 160-ticket stratified validation subset (20/queue) and a disjoint 20-draft
validation set.
</p>

<table>
<thead>
<tr>
<th>Model / Component</th>
<th class="num">Configs</th>
<th>Splits Used</th>
<th>Selected Best Hyperparameters</th>
<th class="num">Val Primary</th>
<th class="num">Val Secondary</th>
</tr>
</thead>
<tbody>
{_hpo_summary_rows(hpo)}
</tbody>
</table>
<p class="caption"><b>Table A1.</b> Equal-budget validation HPO summary saved in
<code>eval/results/hpo_runs.json</code> and <code>eval/results/hpo_summary.csv</code>.</p>

<div class="figure-box">
<img src="{fig1}" alt="Equal-budget validation HPO and hybrid retrieval alpha sweep"/>
<p class="caption"><b>Figure A1.</b> (A) Distribution of validation Macro-F1 across 24 HPO configs
per local family plus live Jev and GPT-4o-mini validation calibration. (B) Hybrid dense
(BGE-small) + BM25 retrieval validation Hit@3 and Hit@1 sweep over &alpha;.</p>
</div>

<h3>
A.1 Live Jev-1.14 Validation Threshold Sweeps (&tau;<sub>route</sub> &amp; &tau;<sub>check</sub>)
</h3>
<div class="table-wrap">
<table>
<thead>
<tr>
<th class="num">&tau;<sub>route</sub></th>
<th class="num">Auto-Routed Coverage (n)</th>
<th class="num">Acc Above &tau;</th>
<th class="num">Acc Below &tau;</th>
<th class="num">Selective Lift</th>
</tr>
</thead>
<tbody>
{tau_sweep_rows}
</tbody>
</table>
<p class="caption"><b>Table A2.</b> Routing confidence-gate sweep on 160 stratified validation
tickets selecting &tau;<sub>route</sub>={tau_r} (live HPO spend Jev + GPT-4o-mini:
${hpo_spend:.5f}).</p>
</div>

<div class="table-wrap">
<table>
<thead>
<tr>
<th class="num">&tau;<sub>check</sub></th>
<th class="num">Validation Flawed Catch Rate (TPR, n=10)</th>
<th class="num">Validation Good False-Alarm Rate (FPR, n=10)</th>
</tr>
</thead>
<tbody>
{check_sweep_rows}
</tbody>
</table>
<p class="caption"><b>Table A3.</b> Draft-check threshold sweep on 20 disjoint validation drafts
selecting &tau;<sub>check</sub>={tau_c} (100% TPR, 0% FPR).</p>
</div>
</div>

<div class="appendix-start">
<h2>Appendix B: Extended Empirical Breakdowns</h2>

<div class="figure-box">
<img src="{fig2}" alt="Routing Macro-F1 across frozen test_eval_400 and real twitter_50"/>
<p class="caption"><b>Figure B1.</b> Routing Macro-F1 with bootstrap 95% CIs on frozen
<code>test_eval_400</code> (blue) vs. real inbound <code>twitter_50_labelled.jsonl</code> (teal),
illustrating zero-shot transfer superiority over supervised TF-IDF on real customer tweets.</p>
</div>

<div class="figure-box">
<img src="{fig3}" alt="Selective accuracy above vs below confidence threshold"/>
<p class="caption"><b>Figure B2.</b> Selective routing accuracy on frozen
<code>test_eval_400</code> above vs. below each model&rsquo;s validation-tuned confidence threshold
&tau;<sub>route</sub> (auto-routed coverage in parentheses).</p>
</div>

<div class="table-wrap">
<h3>B.1 Per-Queue F1 (Frozen test_eval_400 / Real twitter_50)</h3>
<table>
<thead>
<tr>
<th>Client Queue</th>
{pq_headers}
</tr>
</thead>
<tbody>
{_per_queue_f1_rows(eval_data)}
</tbody>
</table>
<p class="caption"><b>Table B1.</b> Per-queue F1 formatted as
<code>test_eval_400 / twitter_50</code> across all 8 queues of
<code>acme_support.yaml</code>.</p>
</div>

<h3>B.2 Leak-Free Pure-Content Retrieval Ablation &amp; Layered Draft Verification</h3>
<div class="table-wrap">
<table>
<thead>
<tr>
<th>Pure-Content Retrieval Strategy (9,608 Indexed &rarr; 400 Queries)</th>
<th class="num">Val Hit@3</th>
<th class="num">Test Hit@3 [95% CI]</th>
<th class="num">Hit@1</th>
<th class="num">MRR@3</th>
<th class="num">p50 Lat</th>
</tr>
</thead>
<tbody>
{_retrieval_ablation_rows_html(retrieval)}
</tbody>
</table>
<p class="caption"><b>Table B2.</b> Four-stage leak-free pure-content retrieval ablation (zero queue
labels indexed). Resolution cosine similarity: <b>{res_sim["mean_max_top3_res_sim_all"]:.4f}</b>
overall (<b>{res_sim["mean_max_top3_res_sim_on_hits"]:.4f}</b> hits,
<b>{res_sim["mean_max_top3_res_sim_on_misses"]:.4f}</b> queue misses vs.
{res_sim["random_case_res_sim_baseline"]:.4f} random). Top queue confusions:
<code>{html.escape(top_pairs)}</code>.</p>
</div>

<div class="figure-box">
<img class="compact-fig" src="{fig5}" alt="Four-stage pure-content retrieval ablation"/>
<p class="caption"><b>Figure B3.</b> Pure-content retrieval ablation
(<code>eval/retrieval_benchmark.py</code>):
RRF (BM25 + BGE-small) achieves 80.0% test Hit@3 while MiniLM-L-6-v2 cross-encoder reranking drops
accuracy to 75.8% at 2.3 s latency due to web-passage domain shift.</p>
</div>

<div class="table-wrap">
<table>
<thead>
<tr>
<th>Draft Verification Slice (<code>data/draft_checks_120.jsonl</code>)</th>
<th class="num"><code>policy_rules.py</code> Only</th>
<th class="num">Live Jev-1.14 Only</th>
<th class="num">Combined Checker</th>
</tr>
</thead>
<tbody>
{_draft_checks_rows_html(eval_data)}
</tbody>
</table>
<p class="caption"><b>Table B3.</b> Control 120-draft benchmark at
&tau;<sub>check</sub>={tau_check_used:.2f} (live draft-check spend: ${dc_spend:.5f}).</p>
</div>

<div class="table-wrap">
<table>
<thead>
<tr>
<th>Hard Boundary Stress Slice (<code>data/draft_checks_boundary_40.jsonl</code>)</th>
<th class="num"><code>policy_rules.py</code> Only</th>
<th class="num">Live Jev-1.14 Only</th>
<th class="num">Combined Checker</th>
</tr>
</thead>
<tbody>
{_draft_boundary_rows_html(eval_data)}
</tbody>
</table>
<p class="caption"><b>Table B4.</b> Adversarial 40-draft boundary suite at
&tau;<sub>check</sub>={tau_check_used:.2f}
(spend: ${bnd_spend:.5f}): 100% recall on near-cap ($155, 31d) &amp; subtle policy flaws, with an
honest 50% miss rate on <code>misses_missing_info_subtle</code>.</p>
</div>

<div class="figure-box">
<img class="compact-fig" src="{fig4}"
     alt="Draft verification breakdown across 5 flaw categories and good drafts"/>
<p class="caption"><b>Figure B4.</b> Complementary effect of deterministic
<code>policy_rules.py</code> and live Jev-1.14 semantic <code>noul</code> checks across all 5 flaw
classes and 60 good control drafts.</p>
</div>
</div>

<div class="appendix-start">
<h2>Appendix C: Software Verification, Reproducibility &amp; Security Evidence</h2>

<table>
<thead>
<tr>
<th>Verification Layer</th>
<th>Command / Tool</th>
<th>Scope &amp; Verified Outcome</th>
</tr>
</thead>
<tbody>
<tr>
<td>Static Lint &amp; Style</td>
<td><code>uv run ruff check .</code></td>
<td>0 errors across <code>src/</code>, <code>scripts/</code>, <code>eval/</code>,
<code>report/</code>, <code>tests/</code>.</td>
</tr>
<tr>
<td>Offline Backend Suite</td>
<td><code>PROVIDER_MODE=stub uv run pytest -q</code></td>
<td>59 passed (2 opt-in live/Postgres skipped): adversarial 422 contracts, data/boundary benchmark
invariants, SQLite/grading persistence, eval/study harness, <code>policy_rules.py</code>, PII log
filter, MockTransport retries/fallback, zero-code YAML onboarding, HTTP 409 send guard.</td>
</tr>
<tr>
<td>Live PostgreSQL + <code>pgvector</code></td>
<td><code>TEST_POSTGRES_URL=... uv run pytest tests/test_db_and_hybrid_store.py</code></td>
<td>5/5 passed against live <code>pgvector/pgvector:pg16</code>: idempotent SQL migrations,
<code>vector(384)</code> HNSW hybrid cosine+BM25 search, PII-free <code>audit_logs</code> schema
check.</td>
</tr>
<tr>
<td>Frontend Build &amp; E2E</td>
<td><code>npm run build &amp;&amp; npx playwright test</code></td>
<td>TypeScript strict build clean; 4/4 Playwright flows pass (auto-route + Top-3 cases + XSS safety,
1.5 s debounced check + stale-hash guard + $900 refund block, Review Queue override, blinded
<code>/study</code> CSV export &amp; auto-IDs).</td>
</tr>
<tr>
<td>Docker Compose Smoke</td>
<td><code>docker compose up -d --build --wait</code></td>
<td>All 3 containers (<code>db</code>, <code>api</code>, <code>web</code> nginx proxy) healthy;
live UI + <code>/api/health</code> verified end-to-end.</td>
</tr>
<tr>
<td>CI &amp; Secret Hygiene</td>
<td><code>.github/workflows/ci.yml</code> + <code>git grep</code></td>
<td>Ruff, pytest + <code>pgvector</code> service container, frontend build, and regex secret scan
clean across working tree, <code>git log -p</code>, and PDF text.</td>
</tr>
</tbody>
</table>
<p class="caption"><b>Table C1.</b> Summary of automated engineering verification and security
checks.</p>

<h3>C.1 Pinned Dataset Provenance &amp; Live API Cost Ledger</h3>
<table>
<thead>
<tr>
<th>Artifact / Resource</th>
<th>Pinned Source / Revision</th>
<th>Integrity / Budget Verification</th>
</tr>
</thead>
<tbody>
<tr>
<td>Primary Support Tickets</td>
<td>HF <code>Tobi-Bueck/customer-support-tickets</code> @ <code>ddf1c81a</code></td>
<td>CSV SHA-256 <code>f187c090...6bc0</code>; 13,726 clean EN rows (seed 42).</td>
</tr>
<tr>
<td>Real Customer Tweets</td>
<td>HF <code>SunidhiSriram/twcs</code> @ <code>b03fa0a7</code></td>
<td>50 genuine inbound tweets; committed <code>twitter_50_labelled.jsonl</code>.</td>
</tr>
<tr>
<td>Draft Control &amp; Boundary Suites</td>
<td><code>build_draft_checks_benchmark.py</code> &amp;
<code>build_boundary_draft_benchmark.py</code></td>
<td>120 control drafts (60/60) + 40 subtle boundary drafts (20/20); committed JSONL.</td>
</tr>
<tr>
<td>Balanced User-Study Split</td>
<td><code>data/samples/study_tickets_8.jsonl</code> (SHA-256 verified)</td>
<td>8 balanced complaints across 4 queues/tiers; counterbalanced AB/BA order.</td>
</tr>
<tr>
<td>Local Embeddings</td>
<td><code>BAAI/bge-small-en-v1.5</code> (ONNX CPU via <code>fastembed</code>)</td>
<td>384-dim vectors, $0.00 cost, zero external API calls.</td>
</tr>
<tr>
<td>Live OpenRouter Spend</td>
<td><code>jev-1.14</code> + <code>gpt-4o-mini</code> + <code>claude-haiku-4.5</code></td>
<td>Eval benchmark + HPO: <b>${eval_spend:.5f}</b>; blind LLM judge (36 replies):
<b>${judge_spend:.5f}</b>; Combined total: <b>${total_live_spend:.5f}</b> (cap: $10.00).</td>
</tr>
</tbody>
</table>
<p class="caption"><b>Table C2.</b> Reproducibility provenance and exact API spend accounting.</p>
</div>

<div class="appendix-start">
<h2>Appendix D: Live Blinded User Study, Inter-Annotator Audit &amp; Workspace GUI</h2>

<div class="figure-box">
<img src="{fig6}" alt="Live blinded user study speed and rubric quality comparison"/>
<p class="caption"><b>Figure D1.</b> Live blinded AB/BA study outcomes. (A) Per-participant median
handling time across n={timing["n_participants"]} Per-Protocol classmates (mean
-{timing["mean_time_reduction_pct"]:.1f}%, Wilcoxon p={timing["wilcoxon_p_value"]:.4f}).
(B) Condition-blinded quality rubric scores pooled across 2 human graders (<code>G-6CGA</code>
+ <code>G-5W96</code>, n={qual["n_scored_replies"]}: {q_delta:+.2f}) and automated blind judge
<code>anthropic/claude-haiku-4.5</code> (n=36: +{jb["delta"]:.2f}).</p>
</div>

<div class="table-wrap">
<h3>D.1 Per-Participant Handling Time &amp; Integrity Audit (<code>/study</code>)</h3>
<table>
<thead>
<tr>
<th>Participant ID</th>
<th class="num">Manual / Copilot Tickets</th>
<th class="num">Manual Median</th>
<th class="num">Copilot Median</th>
<th class="num">Time Reduction</th>
</tr>
</thead>
<tbody>
{_study_timing_rows_html(human_study)}
</tbody>
</table>
<p class="caption"><b>Table D1.</b> Per-Protocol paired participant timing (n=7,
Wilcoxon W={timing["wilcoxon_stat"]:.1f}, p={timing["wilcoxon_p_value"]:.6f}).
Two unproctored sessions exceeding an objective 150 WPM
manual typing integrity threshold (<code>P-FE3L</code>: 784&ndash;799 WPM; <code>P-NKXF</code>:
159&ndash;169 WPM external LLM copy-paste) were excluded from Per-Protocol timing; an
Intent-to-Treat sensitivity check including all n={itt.get("n_participants", 9)} paired users
({itt.get("total_tickets", 43)} tickets) remains significant (median reduction
<b>-{itt.get("median_time_reduction_pct", 73.97):.1f}%</b>, Wilcoxon
p={itt.get("wilcoxon_p_value", 0.027344):.6f}). One partial participant (<code>P-G92F</code>, 3
manual-only tickets) enters reply quality (n=36) without within-subject timing pairing.</p>
</div>

<div class="table-wrap">
<h3>D.2 Condition-Blinded Reply Quality &amp; Twitter-50 Inter-Annotator Reliability</h3>
<table>
<thead>
<tr>
<th style="width:27%;">Blinded Rubric Dimension</th>
<th class="num" style="white-space:normal; width:27%;">
2 Humans Pooled (n={qual["n_scored_replies"]})<br/>(Man &rarr; Cop)</th>
<th class="num" style="white-space:normal; width:29%;">
Automated Blind Judge<br/>Haiku 4.5 (Man &rarr; Cop)</th>
<th class="num" style="white-space:normal; width:17%;">Hum&ndash;Hum /<br/>G1&ndash;AI &kappa;</th>
</tr>
</thead>
<tbody>
{_study_quality_rows_html(human_study)}
</tbody>
</table>
<p class="caption"><b>Table D2.</b> Condition-blinded quality comparison via <code>/grade</code> UI.
Pooled across two independent human graders (Manual 95% CI
[{qual["manual_composite_ci95"][0]:.2f}, {qual["manual_composite_ci95"][1]:.2f}] vs. Copilot
[{qual["copilot_composite_ci95"][0]:.2f}, {qual["copilot_composite_ci95"][1]:.2f}],
non-inferior): <code>G-6CGA</code> (n=36: {hb["manual_composite_mean"]:.2f} &rarr;
{hb["copilot_composite_mean"]:.2f}, {hb["delta"]:+.2f}) and ceiling-lenient <code>G-5W96</code>
(n=35: {hb2.get("manual_composite_mean", 4.32):.2f} &rarr;
{hb2.get("copilot_composite_mean", 4.17):.2f}, {hb2.get("delta", -0.15):+.2f}, rating 91% of
replies 4&ndash;5 which compresses human&ndash;human &kappa;). Automated blind
<code>Claude Haiku 4.5</code> corroborates Copilot gains across all dimensions.</p>
</div>

<div class="table-wrap">
<table>
<thead>
<tr>
<th>Blind Tweet Annotator</th>
<th class="num">Progress</th>
<th class="num">Exact Matches (%)</th>
<th class="num">Cohen&rsquo;s &kappa;</th>
<th>Top Confusion Pairs</th>
</tr>
</thead>
<tbody>
{_twitter_annotator_rows_html(human_study)}
</tbody>
</table>
<p class="caption"><b>Table D3.</b> Independent blinded annotation agreement against gold queue
labels on <code>twitter_50_labelled.jsonl</code> (pairwise <code>A-5L3C</code> vs.
<code>A-H85S</code> on 14 shared tweets: 57.1%, &kappa;=0.506).</p>
</div>

<div class="figure-box">
<img class="screenshot-img" src="{ss_ws}" alt="Three-panel Agent Workspace"/>
<p class="caption"><b>Figure D2.</b> Three-panel Agent Workspace showing queue filters, complaint
card, top-3 recalled resolved cases, grounded reply editor, live 4-check + deterministic policy
indicators, and SHA-256 send gate.</p>
</div>

<div class="figure-box">
<img class="screenshot-img" src="{ss_rq}" alt="Team-Lead Review Queue"/>
<p class="caption"><b>Figure D3.</b> Team-Lead Review Queue displaying low-confidence tickets
(&lt; &tau;<sub>route</sub>) for human queue confirmation or override.</p>
</div>

<div class="figure-box">
<img class="screenshot-img" src="{ss_st}" alt="Blinded Counterbalanced User Study Mode"/>
<p class="caption"><b>Figure D4.</b> Built-in counterbalanced A/B <code>/study</code> mode with
per-ticket wall-clock timer, Manual vs. Copilot condition switching, and SQLite/CSV persistence
for blinded evaluation.</p>
</div>
</div>
"""


def build_report(commit_sha: str, output_path: Path) -> dict[str, Any]:
    hpo = json.loads((RESULTS_DIR / "hpo_runs.json").read_text(encoding="utf-8"))
    eval_data = json.loads((RESULTS_DIR / "eval_summary.json").read_text(encoding="utf-8"))
    retrieval = json.loads((RESULTS_DIR / "retrieval_upgrade.json").read_text(encoding="utf-8"))
    human_study = json.loads(
        (RESULTS_DIR / "human_study" / "human_study_summary.json").read_text(encoding="utf-8")
    )

    main_body = build_main_body_html(
        hpo, eval_data, commit_sha, retrieval=retrieval, human_study=human_study
    )
    appendices = build_appendices_html(
        hpo, eval_data, retrieval=retrieval, human_study=human_study
    )

    main_html = (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<style>{CSS}</style></head><body>{main_body}</body></html>"
    )
    main_doc = HTML(string=main_html, base_url=str(REPO_ROOT)).render()
    main_pages = len(main_doc.pages)
    if main_pages > 4:
        raise RuntimeError(
            f"Main report body rendered to {main_pages} pages (strict rubric limit is <= 4 pages)!"
        )

    full_html = (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<style>{CSS}</style></head><body>{main_body}{appendices}</body></html>"
    )
    full_doc = HTML(string=full_html, base_url=str(REPO_ROOT)).render()
    total_pages = len(full_doc.pages)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    full_doc.write_pdf(str(output_path))
    size_bytes = output_path.stat().st_size
    if size_bytes > 100 * 1024 * 1024:
        raise RuntimeError(f"Generated PDF exceeds 100 MB limit ({size_bytes} bytes).")

    meta = {
        "output_path": str(output_path),
        "commit_sha": commit_sha,
        "main_pages": main_pages,
        "appendix_pages": total_pages - main_pages,
        "total_pages": total_pages,
        "size_bytes": size_bytes,
    }
    print(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MAAI7102 Final Report PDF.")
    parser.add_argument("--commit", default=None, help="Exact git commit SHA for Section 4.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/MAAI7102_Final_Report_Manea_Alblooshi.pdf"),
        help="Destination PDF file path.",
    )
    args = parser.parse_args()
    sha = args.commit or _git_head()
    build_report(sha, args.output)


if __name__ == "__main__":
    main()
