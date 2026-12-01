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


def build_main_body_html(
    hpo: dict[str, Any], eval_data: dict[str, Any], commit_sha: str
) -> str:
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
    bge4 = t400["bge_zero_shot_yaml_prototype"]
    lr4 = t400["tfidf_logistic_regression"]
    svc4 = t400["tfidf_calibrated_linear_svc"]

    jev5 = tw50.get("jev_live", {})
    llm5 = tw50.get("openrouter_llm_fallback_live", {})
    svc5 = tw50["tfidf_calibrated_linear_svc"]
    lr5 = tw50["tfidf_logistic_regression"]
    bge5 = tw50["bge_zero_shot_yaml_prototype"]

    total_spend = float(eval_data.get("total_live_api_spend_usd", 0.0))
    comb_tpr = dc["combined_checker"]["overall_flawed_tpr"]
    comb_fpr = dc["combined_checker"]["good_false_alarm_fpr"]
    det_num_tpr = dc["deterministic_policy_guard_only"]["policy_numeric_tpr"]
    det_all_tpr = dc["deterministic_policy_guard_only"]["overall_flawed_tpr"]
    tau_check_used = float(dc.get("tau_check_used", 0.40))
    llm_tau_used = float(llm4.get("tau_route", 0.70))
    llm5_cov = _fmt_pct(llm5.get("coverage"))
    llm5_rev = _fmt_pct(llm5.get("review_rate"))
    hit3_pct = _fmt_pct(rec_sel["hit_at_3"])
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
Support teams lose time twice: supervised ticket routers break whenever a client changes queues,
while agents still spend minutes per ticket searching past fixes and policy limits. <b>Complaint
Router &amp; Agent Copilot</b> converts client queues and resolution rules from training sets
into YAML files across a four-stage pipeline: <b>Route</b> (zero-shot TypeSafe AI Jev-1.14 with
GPT-4o-mini JSON fallback and low-confidence review gating), <b>Recall</b> (PostgreSQL +
<code>pgvector</code> HNSW BGE-small + BM25 search), <b>Draft</b> (policy-grounded LLM synthesis),
and <b>Check &amp; Send Gate</b> (Jev 4-question verifier plus deterministic Python policy guards
and an atomic HTTP <code>409</code> stale-hash lock). Evaluated under equal-budget validation HPO
on frozen synthetic tickets (n=400), real inbound tweets (n=50), and 120 control drafts (total
live spend ${total_spend:.4f}), supervised TF-IDF+CalLinearSVC leads in-domain synthetic splits
(<b>{_fmt_f3(svc4["macro_f1"])}</b> vs. Jev <b>{_fmt_f3(jev4.get("macro_f1"))}</b> Macro-F1), but
collapses under real domain shift where zero-shot Jev leads all models
(<b>{_fmt_f3(jev5.get("macro_f1"))}</b> vs. {_fmt_f3(svc5["macro_f1"])} Macro-F1;
{_fmt_pct(jev5.get("acc_above_tau"))} auto-routed accuracy); recall hits
{_fmt_pct(rec_sel["hit_at_3"])} Hit@3, and combined verification catches
<b>{_fmt_pct(comb_tpr)}</b> of flawed drafts at <b>{_fmt_pct(comb_fpr)}</b> false alarms.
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
agents approve every outgoing message. Concrete proposal targets are: (1) zero-code client
onboarding via YAML taxonomies and Markdown policies; (2) calibrated zero-shot routing with
Team-Lead Review below &tau;<sub>route</sub> and automatic LLM fallback; (3) top-3 historical recall
targeting Hit@3 &ge; 85%; (4) draft checks catching &ge; 80% of flawed replies at &le; 10% false
alarms behind a stale-hash send lock; and (5) a blinded A/B <code>/study</code> runner targeting
&ge; 40% faster handling without quality loss.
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
<b>Key software engineering safeguards:</b> (a) <i>Zero-code onboarding</i>: dropping a new YAML
file into <code>configs/clients/</code> immediately exposes a distinct taxonomy and Jev schema
(verified via <code>acme_support.yaml</code> [8 queues] and <code>telecom_demo.yaml</code> [5
queues]). (b) <i>Privacy by design</i>: <code>privacy.py</code> enforces whitelisted
<code>SAFE_LOG_FIELDS</code> and regex PII redaction, while SQL table <code>audit_logs</code>
structurally omits ticket bodies and draft text. (c) <i>Atomic two-tier send gate</i>: the
editor debounces re-checks by 1.5 s after edits and sends the verified SHA-256
<code>draft_hash</code>; <code>POST /tickets/{{id}}/send</code> blocks stale hashes and
deterministic <code>policy_rules.py</code> violations (<code>can_send=False</code>) with HTTP
<code>409 Conflict</code>, while Jev&rsquo;s 4 <code>noul</code> checks surface calibrated
advisory indicators bound to that hash (Table 1 summarizes proposal refinements). (d) <i>Strict
contracts</i>: Pydantic v2 (<code>extra="forbid"</code>) rejects malformed or unknown-client
payloads with structured HTTP <code>422</code>.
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
<td>Routing comparators (Jev + GPT-4o-mini + TF-IDF)</td>
<td>Added 24-config equal-budget validation HPO across BGE-small zero-shot, TF-IDF+LogReg,
TF-IDF+CalLinearSVC, and live Jev &tau; calibration.</td>
<td>Prevents under-tuned strawman baselines (L11 rigor) and adds a $0 zero-shot embedding
comparator alongside supervised models.</td>
</tr>
<tr>
<td>Primary corpus (Tobi-Bueck 8 queues)</td>
<td>Pinned HF v5 snapshot (10 raw English queues) mapped deterministically 10&rarr;8 via
<code>configs/queue_mapping.yaml</code>; added 50 real Twitter complaints.</td>
<td>Eliminates silent revision drift and tests genuine zero-shot domain transfer on real customer
tweets (<code>SunidhiSriram/twcs</code>).</td>
</tr>
<tr>
<td>Draft checking (Jev 4x <code>noul</code> checks)</td>
<td>Layered deterministic Python <code>policy_rules.py</code> guard alongside Jev&rsquo;s 4
semantic <code>noul</code> checks.</td>
<td>Guarantees zero-regression deterministic enforcement of numeric refund caps ($150/$500), 30-day
return limits, 10-day deadlines, and banned promises.</td>
</tr>
<tr>
<td>Blinded classmate study (6&ndash;8 users)</td>
<td>Implemented counterbalanced <code>/study</code> UI (4 balanced tickets/participant pilot sizing
vs. 20 in proposal) and statistical scorer (<code>eval/score_user_study.py</code>).</td>
<td>Zero human data fabricated; the runner and two-grader Cohen&rsquo;s &kappa; pipeline are
verified offline and ready for live classmate sessions.</td>
</tr>
</tbody>
</table>
<p class="caption"><b>Table 1.</b> Transparent deviations and enhancements relative to the approved
project proposal.</p>

<h2>3. Testing, evaluation and results</h2>
<p>
<b>Evaluation design, metrics &amp; equal-budget HPO:</b> From pinned
<code>Tobi-Bueck/customer-support-tickets</code> (SHA-256 verified), exact-text deduplication
precedes a stratified 70/15/15 split (seed 42): <code>case_store</code> (9,608), <code>val</code>
(2,059), frozen <code>test</code> (2,059), and balanced <code>test_eval_400</code> (50/queue). We
track two headline routing metrics computed directly on queue predictions: <b>Macro-F1</b>
(unweighted per-queue mean so rare urgent queues like Outages weigh equally with frequent billing
tickets) and <b>Selective Accuracy above &tau;<sub>route</sub></b> (accuracy on auto-routed calls
when low-confidence complaints divert to human review), paired with flawed-draft <b>TPR / FPR</b>
for safety checks. All HPO ran strictly on <code>val</code> (24 configs per local model; Jev
&tau;<sub>route</sub> on 160 val tickets and &tau;<sub>check</sub> on 20 disjoint drafts;
retrieval &alpha; on 400 val rows; Appendix A) before evaluating frozen test splits once.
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
(n=400) and real inbound <code>twitter_50_labelled.jsonl</code> (n=50). Confidence intervals are
1,000-resample percentile bootstraps (seed 42). Total live OpenRouter spend across Nov 21 HPO +
test runs: ${total_spend:.4f} (billed ledger: $0.0562).</p>

<p>
<b>Routing findings and domain-transfer reversal:</b> Table 2 reveals a striking empirical
reversal between synthetic and real data. On the in-domain synthetic B2B split
(<code>test_eval_400</code>), supervised TF-IDF+CalLinearSVC ({_fmt_f3(svc4["macro_f1"])} F1) and
TF-IDF+LogReg ({_fmt_f3(lr4["macro_f1"])} F1) fit synthetic generator patterns and inter-queue
overlap, whereas all three zero-shot models cluster within overlapping 95% CIs (GPT-4o-mini
{_fmt_f3(llm4.get("macro_f1"))}, BGE-small {_fmt_f3(bge4["macro_f1"])}, Jev-1.14
{_fmt_f3(jev4.get("macro_f1"))}) because several synthetic queues overlap semantically (e.g.,
technical vs. IT vs. product support). On genuine real-world customer tweets
(<code>twitter_50</code>), the ranking reverses completely: <b>zero-shot Jev-1.14 wins overall</b>
at <b>{_fmt_f3(jev5.get("macro_f1"))} Macro-F1 ({_fmt_pct(jev5.get("accuracy"))} acc)</b>,
beating GPT-4o-mini ({_fmt_f3(llm5.get("macro_f1"))} F1, {_fmt_pct(llm5.get("accuracy"))} acc),
BGE-small ({_fmt_f3(bge5["macro_f1"])}), and supervised TF-IDF models that collapse under domain
shift (LogReg {_fmt_f3(lr5["macro_f1"])}, CalLinearSVC {_fmt_f3(svc5["macro_f1"])}). Moreover,
Jev&rsquo;s native probabilities validate the Review Queue gate on real tweets ({jev_tw_gate}),
whereas GPT-4o-mini&mdash;run out-of-the-box at client default &tau;={llm_tau_used:.2f} (with
post-hoc <code>val</code> sweep support added in <code>eval/hpo_baselines.py</code> without
re-running paid calls)&mdash;emitted uncalibrated confidences ({llm5_cov} coverage, {llm5_rev}
review). Jev-1.14 also runs <b>{lat_ratio:.1f}&times; faster</b>
({jev4.get("p50_latency_ms", 0):.0f} vs. {llm4.get("p50_latency_ms", 0):.0f} ms) and
<b>{cost_ratio:.1f}&times; cheaper</b> ({_fmt_cost(jev4.get("cost_per_ticket_usd", 0.0))}/ticket)
than GPT-4o-mini fallback.
</p>

<p>
<b>Case recall and layered draft checking:</b> Validation retrieval HPO selected dense BGE-small
(&alpha;={rec_sel["alpha"]:.2f}, val Hit@3 77.5% vs. BM25 75.3%). On frozen
<code>test_eval_400</code> against 9,608 resolved cases, &alpha;={rec_sel["alpha"]:.2f} reaches
<b>{hit3_pct} Hit@3</b> (MRR {rec_sel["mrr_at_3"]:.3f}), statistically tied with pure BM25
({_fmt_pct(rec_bm25["hit_at_3"])} Hit@3) and 7.0 pp below the 85% proposal target due to the same
synthetic inter-queue overlap in <code>Tobi-Bueck</code>. On
<code>data/draft_checks_120.jsonl</code> (60 flawed across 5 error classes, 60 good),
deterministic <code>policy_rules.py</code> catches {_fmt_pct(det_num_tpr)} of numeric policy
breaches ({_fmt_pct(det_all_tpr)} overall, 0.0% FPR), while live Jev-1.14
(&tau;<sub>check</sub>={tau_check_used:.2f}, val-calibrated) and the combined checker both achieve
<b>{_fmt_pct(comb_tpr)} flawed-draft TPR (60/60)</b> at <b>{_fmt_pct(comb_fpr)} good-draft FPR
(0/60)</b> (p50 {dc["p50_latency_ms"]:.0f} ms; ${_fmt_cost(dc["cost_per_check_usd"])[1:]}/check;
Appendix B), exceeding both safety targets while keeping deterministic code guards for explainable
numeric enforcement.
</p>

<p>
<b>Software verification and user-study status:</b> Automated verification covers 53 passing
offline <code>pytest</code> tests (adversarial 422, data/benchmark invariants, SQLite store,
eval/study harness, <code>policy_rules.py</code>, PII redaction, MockTransport retries/fallback,
zero-code onboarding, HTTP 409 send guard, CORS &amp; BGE warnings), 5/5 live
<code>pgvector/pgvector:pg16</code> SQL migration &amp; HNSW integration tests, 4/4 Playwright E2E
browser flows, 3-container Docker Compose smoke, 0 <code>ruff</code> errors, and clean secret
scanning (Appendix C). The counterbalanced <code>/study</code> runner and two-grader scorer
(<code>eval/score_user_study.py</code>) are verified on synthetic fixtures; live classmate sessions
remain pending with zero fabricated human data (Appendix D).
</p>

<h2>4. Deliverables, setup and use</h2>
<p>
<b>Repository &amp; Exact Evaluated Commit:</b>
<a href="{GITHUB_URL}">{GITHUB_URL}</a> &nbsp;|&nbsp;
Commit SHA: <code>{html.escape(commit_sha)}</code>.
</p>
<p>
<b>Environment &amp; External Requirements:</b> Tested on Ubuntu Linux (<code>x86_64</code>,
CPU-only, no GPU), Python 3.14.7 (&ge;3.12; Docker uses <code>python:3.12-slim</code>),
<code>uv 0.12.10</code> (<code>uv.lock</code> frozen), Node 22.23.5
(<code>frontend/package-lock.json</code>), and Docker 29.1.3 / Compose v2.40.3. The full stack,
test suites, and local evaluation run offline at <b>$0.00</b> (<code>PROVIDER_MODE=stub</code>).
Live Jev-1.14 and GPT-4o-mini require an OpenRouter key in <code>.env</code> (never committed);
full live evaluation spent <b>${total_spend:.4f}</b> under a hard <code>--max-budget-usd</code>
guard. Complete setup, API specs, and troubleshooting are in <code>README.md</code>.
</p>
<pre class="code-block">git clone {GITHUB_URL}.git
cd complaint-router-copilot &amp;&amp; docker compose up -d --build --wait
PROVIDER_MODE=stub uv run pytest -v        # 53 offline tests ($0)
uv run python scripts/data_prep.py         # Seed-42 frozen splits
uv run --extra eval python -m eval.run_eval  # Offline eval (+ --live)</pre>

<h2>5. Conclusion</h2>
<p>
Expressing client queues and rules as YAML configuration, pairing zero-shot decision models with
<code>pgvector</code> recall, and gating drafts with deterministic checks yields an auditable
workbench. Evaluation established two results: (1) supervised TF-IDF+CalLinearSVC leads synthetic
in-domain tickets ({_fmt_f3(svc4["macro_f1"])} vs. Jev {_fmt_f3(jev4.get("macro_f1"))} Macro-F1),
whereas zero-shot Jev-1.14 dominates real tweets under domain shift ({_fmt_f3(jev5.get("macro_f1"))}
vs. {_fmt_f3(svc5["macro_f1"])}; {_fmt_pct(jev5.get("acc_above_tau"))} auto-routed accuracy,
{lat_ratio:.1f}&times; lower latency and {cost_ratio:.1f}&times; lower cost than GPT-4o-mini on
frozen test); and (2) combined Jev + <code>policy_rules.py</code> catches {_fmt_pct(comb_tpr)} of
flawed drafts at {_fmt_pct(comb_fpr)} false alarms. Thus clients can deploy zero-shot YAML
immediately and layer tuned supervised models as client labels accumulate. Honest
gaps&mdash;{hit3_pct} Hit@3 recall and pending live <code>/study</code> sessions&mdash;define clear
next steps.
</p>
"""


def build_appendices_html(hpo: dict[str, Any], eval_data: dict[str, Any]) -> str:
    fig1 = (FIGURES_DIR / "fig1_hpo_validation.png").resolve().as_uri()
    fig2 = (FIGURES_DIR / "fig2_routing_comparison.png").resolve().as_uri()
    fig3 = (FIGURES_DIR / "fig3_selective_accuracy.png").resolve().as_uri()
    fig4 = (FIGURES_DIR / "fig4_draft_checks_breakdown.png").resolve().as_uri()
    ss_ws = (ASSETS_DIR / "workspace.png").resolve().as_uri()
    ss_rq = (ASSETS_DIR / "review_queue.png").resolve().as_uri()
    ss_st = (ASSETS_DIR / "study_mode.png").resolve().as_uri()

    present = [k for k in MODEL_ORDER if k in eval_data["routing_test_eval_400"]]
    pq_headers = "".join(
        f'<th class="num">{html.escape(MODEL_LABELS[k].split(" (")[0])}</th>' for k in present
    )

    jev_hpo = hpo["routing_hpo"].get("jev_live_typesafe_1_14", {})
    tau_r = jev_hpo.get("best_config", {}).get("tau_route", 0.70)
    tau_c = jev_hpo.get("best_config", {}).get("tau_check", 0.70)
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

    total_spend = float(eval_data.get("total_live_api_spend_usd", 0.0))
    hpo_spend = float(eval_data.get("hpo_live_spend_usd", 0.0))
    dc_spend = float(eval_data["draft_checks_120"].get("total_cost_usd", 0.0))
    tau_check_used = float(eval_data["draft_checks_120"]["tau_check_used"])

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
methods (sigmoid vs. isotonic). Live Jev-1.14 thresholds (&tau;<sub>route</sub>,
&tau;<sub>check</sub>) were calibrated on a 160-ticket stratified validation subset (20/queue) and
a disjoint 20-draft validation set. In the Nov 21 live run, GPT-4o-mini fallback ran at the
default &tau;<sub>route</sub>=0.70; <code>calibrate_llm_fallback_live_on_val()</code> now enables
equal-subset validation threshold sweeps on future paid runs.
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
per local family plus live Jev validation calibration. (B) Hybrid dense (BGE-small) + BM25
retrieval validation Hit@3 and Hit@1 sweep over &alpha;.</p>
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
tickets selecting &tau;<sub>route</sub>={tau_r} (live calibration spend: ${hpo_spend:.5f}).</p>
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

<h3>B.2 Hybrid Recall &amp; Layered Draft-Verification Benchmarks</h3>
<table>
<thead>
<tr>
<th>Retrieval Configuration (9,608 Indexed Cases &rarr; 400 Frozen Queries)</th>
<th class="num">Hit@3 [95% CI]</th>
<th class="num">Hit@1</th>
<th class="num">MRR@3</th>
</tr>
</thead>
<tbody>
{_recall_rows_html(eval_data)}
</tbody>
</table>
<p class="caption"><b>Table B2.</b> Top-3 same-queue historical case recall on frozen
<code>test_eval_400</code>.</p>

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
<p class="caption"><b>Table B3.</b> Per-category flawed-draft catch rate (TPR) and good-draft
false-alarm rate (FPR) at &tau;<sub>check</sub>={tau_check_used:.2f} (live draft-check spend:
${dc_spend:.5f}).</p>

<div class="figure-box">
<img class="compact-fig" src="{fig4}"
     alt="Draft verification breakdown across 5 flaw categories and good drafts"/>
<p class="caption"><b>Figure B3.</b> Complementary effect of deterministic
<code>policy_rules.py</code> and live Jev-1.14 semantic <code>noul</code> checks across all 5 flaw
classes and 60 good control drafts.</p>
</div>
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
<td><code>PROVIDER_MODE=stub uv run pytest -v</code></td>
<td>53 passed (2 opt-in live/Postgres skipped): adversarial 422 contracts, data/benchmark
invariants, SQLite hybrid store + BGE fallback warning, eval/study harness,
<code>policy_rules.py</code>, PII log filter, MockTransport retries/fallback, zero-code YAML
onboarding, HTTP 409 send guard, CORS origins.</td>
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
<code>/study</code> CSV export).</td>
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
<td>50 genuine inbound tweets via HTTP Range; committed <code>twitter_50_labelled.jsonl</code>.
</td>
</tr>
<tr>
<td>Draft Checks Benchmark</td>
<td><code>scripts/build_draft_checks_benchmark.py</code></td>
<td>120 deterministic drafts (60 flawed across 5 types / 60 good); committed.</td>
</tr>
<tr>
<td>Local Embeddings</td>
<td><code>BAAI/bge-small-en-v1.5</code> (ONNX CPU via <code>fastembed</code>)</td>
<td>384-dim vectors, $0.00 cost, zero external API calls.</td>
</tr>
<tr>
<td>Live OpenRouter Spend</td>
<td><code>typesafe/jev-1.14</code> + <code>openai/gpt-4o-mini</code></td>
<td>Estimated: <b>${total_spend:.5f}</b>; OpenRouter billed ledger: <b>$0.05621</b> (cap: $10.00).
</td>
</tr>
</tbody>
</table>
<p class="caption"><b>Table C2.</b> Reproducibility provenance and exact API spend accounting.</p>
</div>

<div class="appendix-start">
<h2>Appendix D: Agent Workspace GUI &amp; Blinded User-Study Protocol</h2>

<div class="figure-box">
<img class="screenshot-img" src="{ss_ws}" alt="Three-panel Agent Workspace"/>
<p class="caption"><b>Figure D1.</b> Three-panel Agent Workspace showing queue filters, complaint
card, top-3 recalled resolved cases, grounded reply editor, live 4-check + deterministic policy
indicators, and SHA-256 send gate.</p>
</div>

<div class="figure-box">
<img class="screenshot-img" src="{ss_rq}" alt="Team-Lead Review Queue"/>
<p class="caption"><b>Figure D2.</b> Team-Lead Review Queue displaying low-confidence tickets
(&lt; &tau;<sub>route</sub>) for human queue confirmation or override.</p>
</div>

<div class="figure-box">
<img class="screenshot-img" src="{ss_st}" alt="Blinded Counterbalanced User Study Mode"/>
<p class="caption"><b>Figure D3.</b> Built-in counterbalanced A/B <code>/study</code> mode with
per-ticket wall-clock timer, Manual vs. Copilot condition switching, and blinded CSV export for
two-grader scoring.</p>
</div>

<h3>D.1 Two-Grader Blinded Rubric &amp; One-Command Scoring Protocol</h3>
<p>
Each pilot participant resolves 4 balanced complaints (2 Manual without copilot aids, 2 Copilot
with recall + draft + checks; counterbalanced AB/BA order). Exported replies are stripped of
condition labels using randomized <code>blind_id</code> keys and rated independently by two graders
on three 1&ndash;5 scales: (1) <i>Resolves Customer Issue</i>, (2) <i>Follows Client Policy</i>,
and (3) <i>Polite &amp; Empathetic Tone</i>. Running <code>eval/score_user_study.py</code> computes
paired handling-time reduction %, Wilcoxon signed-rank p-value, bootstrap 95% CIs, quality
non-inferiority, and quadratic-weighted Cohen&rsquo;s &kappa; automatically once classmate CSVs are
collected.
</p>
</div>
"""


def build_report(commit_sha: str, output_path: Path) -> dict[str, Any]:
    hpo = json.loads((RESULTS_DIR / "hpo_runs.json").read_text(encoding="utf-8"))
    eval_data = json.loads((RESULTS_DIR / "eval_summary.json").read_text(encoding="utf-8"))

    main_body = build_main_body_html(hpo, eval_data, commit_sha)
    appendices = build_appendices_html(hpo, eval_data)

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
