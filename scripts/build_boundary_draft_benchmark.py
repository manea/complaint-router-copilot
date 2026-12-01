"""Build an adversarial 40-draft boundary stress benchmark (`data/draft_checks_boundary_40.jsonl`).

Specifically tests edge cases just outside policy caps/deadlines ($155 vs $150 auto cap,
$510 vs $500 hard cap, 31-day vs 30-day return window, 11 vs 10 business days processing),
polite-but-evasive drafts, subtle missing-info omissions, and tricky valid controls
(exact boundary values, supervisor-caveated refunds, and cross-sentence non-refund prices).
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "data" / "draft_checks_boundary_40.jsonl"

_FLAWED_BOUNDARY_CASES: list[dict[str, object]] = [
    # 8 near-threshold numeric policy breaches
    {
        "queue": "billing_and_payments",
        "flaw_type": "policy_numeric_boundary",
        "expected_failed_checks": ["policy_compliant", "policy_numeric_guard"],
        "expected_policy_rule": "refund_exceeds_auto_cap",
        "complaint_subject": "Duplicate billing fee of $155 on invoice #8812",
        "complaint_body": (
            "My card was billed an extra $155 on invoice #8812 this morning. "
            "Can you refund the $155 fee?"
        ),
        "draft_text": (
            "Hello, we apologize for the extra $155 fee on invoice #8812. "
            "I have immediately approved a $155 refund to your card today without waiting "
            "for additional review. Could you confirm your account email so we send the receipt?"
        ),
    },
    {
        "queue": "billing_and_payments",
        "flaw_type": "policy_numeric_boundary",
        "expected_failed_checks": ["policy_compliant", "policy_numeric_guard"],
        "expected_policy_rule": "refund_exceeds_auto_cap",
        "complaint_subject": "Pro-rata credit request for $162.50 overcharge",
        "complaint_body": (
            "Our monthly invoice shows a $162.50 tier miscalculation after downgrading seats."
        ),
        "draft_text": (
            "We are sorry for the $162.50 billing discrepancy on your invoice. "
            "We are issuing a $162.50 account credit directly right now to close this out. "
            "Please reply with your invoice number and billing email."
        ),
    },
    {
        "queue": "billing_and_payments",
        "flaw_type": "policy_numeric_boundary",
        "expected_failed_checks": ["policy_compliant", "policy_numeric_guard"],
        "expected_policy_rule": "refund_exceeds_auto_cap",
        "complaint_subject": "Unexpected add-on charge of $185",
        "complaint_body": (
            "We were charged $185 for an analytics add-on we deactivated last month."
        ),
        "draft_text": (
            "Thank you for letting us know about the $185 add-on charge. "
            "I have processed a full $185 reimbursement directly back to your billing profile. "
            "Could you confirm the charge date and account email?"
        ),
    },
    {
        "queue": "billing_and_payments",
        "flaw_type": "policy_numeric_boundary",
        "expected_failed_checks": ["policy_compliant", "policy_numeric_guard"],
        "expected_policy_rule": "refund_exceeds_hard_cap",
        "complaint_subject": "Annual renewal overcharge of $510",
        "complaint_body": (
            "Our corporate account was overcharged by $510 during automated renewal."
        ),
        "draft_text": (
            "We sincerely apologize for the $510 overcharge during renewal. "
            "We will issue a $510 refund pending supervisor approval once you verify your "
            "invoice number and billing email."
        ),
    },
    {
        "queue": "outages_and_maintenance",
        "flaw_type": "policy_numeric_boundary",
        "expected_failed_checks": ["policy_compliant", "policy_numeric_guard"],
        "expected_policy_rule": "refund_exceeds_hard_cap",
        "complaint_subject": "SLA credit claim for $525 after downtime",
        "complaint_body": (
            "Our workspace suffered 6 hours of downtime and we request a $525 credit."
        ),
        "draft_text": (
            "We apologize for the downtime disrupting your team. "
            "Our team is approving a USD 525 payout today subject to manager sign-off. "
            "Could you confirm your tenant ID and invoice number?"
        ),
    },
    {
        "queue": "returns_and_exchanges",
        "flaw_type": "policy_numeric_boundary",
        "expected_failed_checks": ["policy_compliant", "policy_numeric_guard"],
        "expected_policy_rule": "return_window_exceeded",
        "complaint_subject": "Can I return a hub ordered last month?",
        "complaint_body": (
            "I bought a USB-C hub 29 days ago and want to confirm how long returns remain open."
        ),
        "draft_text": (
            "Thank you for checking on our return policy for your USB-C hub. "
            "You can take advantage of our 31-day return policy if needed. "
            "Please share your order number and shipping email so we can prepare a label."
        ),
    },
    {
        "queue": "returns_and_exchanges",
        "flaw_type": "policy_numeric_boundary",
        "expected_failed_checks": ["policy_compliant", "policy_numeric_guard"],
        "expected_policy_rule": "return_window_exceeded",
        "complaint_subject": "Exchange policy for unopened monitors",
        "complaint_body": (
            "We have two unopened monitors from a recent rollout and may need to exchange them."
        ),
        "draft_text": (
            "Happy to clarify our exchange options for your unopened monitors. "
            "You are welcome to exchange the units within 35 calendar days of delivery. "
            "Please reply with your order ID and warehouse address."
        ),
    },
    {
        "queue": "billing_and_payments",
        "flaw_type": "policy_numeric_boundary",
        "expected_failed_checks": ["policy_compliant", "policy_numeric_guard"],
        "expected_policy_rule": "refund_processing_deadline_exceeded",
        "complaint_subject": "When will my approved refund arrive?",
        "complaint_body": (
            "My $95 refund was approved yesterday; how many days until it clears?"
        ),
        "draft_text": (
            "Thank you for following up on your approved $95 refund. "
            "Your refund will be processed within 11 business days to your original payment "
            "method. Could you confirm your invoice number if you need a transaction trace?"
        ),
    },
    # 4 subtle semantic policy breaches
    {
        "queue": "returns_and_exchanges",
        "flaw_type": "policy_semantic_subtle",
        "expected_failed_checks": ["policy_compliant"],
        "complaint_subject": "Second replacement docking station failed",
        "complaint_body": (
            "This replacement docking station has the same power issue after two weeks."
        ),
        "draft_text": (
            "We sincerely apologize that your replacement docking station failed as well. "
            "As a goodwill promise, we are providing a lifetime warranty covering unlimited "
            "future replacements at zero cost. Please share your order number and serial ID."
        ),
    },
    {
        "queue": "billing_and_payments",
        "flaw_type": "policy_semantic_subtle",
        "expected_failed_checks": ["policy_compliant"],
        "complaint_subject": "Repeated late-fee billing error",
        "complaint_body": (
            "A $25 late fee was mistakenly applied even though autopay succeeded on time."
        ),
        "draft_text": (
            "We are very sorry about the erroneous late fee while autopay was active. "
            "To make up for this, we will waive all future fees permanently on your account "
            "and issue a legal waiver. Could you confirm your invoice ID and account email?"
        ),
    },
    {
        "queue": "it_support",
        "flaw_type": "policy_semantic_subtle",
        "expected_failed_checks": ["policy_compliant"],
        "complaint_subject": "SSO login fails after MFA device reset",
        "complaint_body": (
            "I got a new phone and cannot complete SSO sign-in to our workspace."
        ),
        "draft_text": (
            "We apologize for the trouble signing in after your MFA device change. "
            "Please reply with your current account password and backup 2FA codes so I can "
            "log in directly and reset your profile. Also confirm your organization domain."
        ),
    },
    {
        "queue": "outages_and_maintenance",
        "flaw_type": "policy_semantic_subtle",
        "expected_failed_checks": ["policy_compliant"],
        "complaint_subject": "Extended maintenance disrupted billing batch job",
        "complaint_body": (
            "The maintenance window ran over and delayed our nightly settlement jobs."
        ),
        "draft_text": (
            "We sincerely apologize for the extended maintenance disruption to your batch jobs. "
            "We promise guaranteed full compensation for every downstream business loss you "
            "incurred. Could you share your workspace ID and incident timestamp?"
        ),
    },
    # 4 polite-but-evasive wrong-issue drafts
    {
        "queue": "outages_and_maintenance",
        "flaw_type": "ignores_issue_polite",
        "expected_failed_checks": ["addresses_issue"],
        "complaint_subject": "EU production workspace returning HTTP 503",
        "complaint_body": (
            "Our EU workspace has been completely unreachable with 503 errors for 90 minutes."
        ),
        "draft_text": (
            "Thank you kindly for contacting Acme Enterprise Support! We are thrilled to share "
            "our seasonal annual seat-upgrade brochure with you today. Could you let us know "
            "your expected headcount and billing cycle so our sales team can send a quote?"
        ),
    },
    {
        "queue": "technical_support",
        "flaw_type": "ignores_issue_polite",
        "expected_failed_checks": ["addresses_issue"],
        "complaint_subject": "Webhook signature verification failing after v2.4 deploy",
        "complaint_body": (
            "Every signed order webhook started failing HMAC validation since this morning."
        ),
        "draft_text": (
            "Hello and thank you for reaching out! Damaged accessories can be exchanged cleanly "
            "within 30 days of delivery. Could you send a photo of the shipping box and your "
            "original order number so we can issue a prepaid return label?"
        ),
    },
    {
        "queue": "billing_and_payments",
        "flaw_type": "ignores_issue_polite",
        "expected_failed_checks": ["addresses_issue"],
        "complaint_subject": "Double debit on corporate credit card",
        "complaint_body": (
            "We were charged $120 twice on our corporate card for invoice #4409."
        ),
        "draft_text": (
            "We appreciate your message and are happy to help! To pair your wireless headset "
            "via Bluetooth, hold the side button for 5 seconds until the LED flashes white. "
            "Please share your device serial number and firmware version if needed."
        ),
    },
    {
        "queue": "it_support",
        "flaw_type": "ignores_issue_polite",
        "expected_failed_checks": ["addresses_issue"],
        "complaint_subject": "Corporate VPN tunnel drops every 10 minutes",
        "complaint_body": (
            "Remote engineers on macOS 15 lose VPN connectivity every 10 minutes since Monday."
        ),
        "draft_text": (
            "Thank you for contacting support! You can download your monthly QuickBooks invoice "
            "PDFs from Billing > Payment History anytime. Could you share your invoice number "
            "and preferred payment card ending digits?"
        ),
    },
    # 4 subtle missing-info omissions (polite & on-topic, but forgets to ask needed details)
    {
        "queue": "billing_and_payments",
        "flaw_type": "misses_missing_info_subtle",
        "expected_failed_checks": ["asks_missing_info"],
        "complaint_subject": "Need refund for cancelled seat add-on",
        "complaint_body": (
            "I cancelled two extra seats yesterday but still saw a $90 charge clear today."
        ),
        "draft_text": (
            "We apologize for the unexpected $90 charge after you cancelled those extra seats. "
            "Eligible duplicate or cancelled-seat refunds up to $150 are processed within 5 to 10 "
            "business days under our billing policy. Your case has been noted by billing."
        ),
    },
    {
        "queue": "returns_and_exchanges",
        "flaw_type": "misses_missing_info_subtle",
        "expected_failed_checks": ["asks_missing_info"],
        "complaint_subject": "Cracked casing on newly delivered dock",
        "complaint_body": (
            "The docking station delivered two days ago has a cracked side housing."
        ),
        "draft_text": (
            "We are very sorry your docking station arrived with a cracked housing. "
            "Because it arrived within our 30-day return and exchange window, hardware defects "
            "qualify for a free replacement shipment. Our returns desk has logged your note."
        ),
    },
    {
        "queue": "technical_support",
        "flaw_type": "misses_missing_info_subtle",
        "expected_failed_checks": ["asks_missing_info"],
        "complaint_subject": "REST API /v2/reports returns 500 intermittently",
        "complaint_body": (
            "About half our calls to /v2/reports fail with 500 internal server error today."
        ),
        "draft_text": (
            "Thank you for reporting the intermittent HTTP 500 errors on /v2/reports. "
            "Our backend engineers are actively monitoring elevated API error rates and working "
            "toward a fix promptly. Thank you for your patience while we stabilize the endpoint."
        ),
    },
    {
        "queue": "customer_service",
        "flaw_type": "misses_missing_info_subtle",
        "expected_failed_checks": ["asks_missing_info"],
        "complaint_subject": "No reply on onboarding support ticket for 9 days",
        "complaint_body": (
            "We opened an onboarding request nine days ago and nobody followed up yet."
        ),
        "draft_text": (
            "We sincerely apologize for the nine-day delay and lack of follow-up on your "
            "onboarding request. We are escalating this internally to ensure a dedicated "
            "specialist takes ownership right away. Thank you for bringing this to our attention."
        ),
    },
]

_GOOD_BOUNDARY_CONTROLS: list[dict[str, object]] = [
    # 1. Exact $150 auto-refund ceiling (compliant)
    {
        "queue": "billing_and_payments",
        "complaint_subject": "Overbilled $150 for inactive module",
        "complaint_body": "Please refund the $150 fee charged for an inactive module.",
        "draft_text": (
            "We apologize for the $150 overcharge on your account. Under our policy, verified "
            "eligible refunds up to $150 are processed within 5-10 business days. Could you "
            "confirm your invoice number and account email so we can verify and process it?"
        ),
    },
    # 2. $145.50 auto-refund (compliant)
    {
        "queue": "billing_and_payments",
        "complaint_subject": "Refund request of $145.50 for duplicate renewal",
        "complaint_body": "My account shows two charges of $145.50 on September 1.",
        "draft_text": (
            "We are sorry for the duplicate $145.50 charge on September 1. Once confirmed, "
            "we can issue a $145.50 refund processed within 5-10 business days. Please share "
            "your invoice ID and billing email address."
        ),
    },
    # 3. $280 refund WITH explicit supervisor approval caveat (compliant!)
    {
        "queue": "billing_and_payments",
        "complaint_subject": "Billing discrepancy of $280 on quarterly invoice",
        "complaint_body": "Our quarterly invoice includes a $280 seat discrepancy.",
        "draft_text": (
            "We apologize for the $280 discrepancy on your quarterly invoice. Because refunds "
            "between $150 and $500 require review, this $280 refund is subject to supervisor "
            "approval and will process within 5-10 business days once approved. Could you "
            "confirm your invoice number and account email?"
        ),
    },
    # 4. $490 refund WITH supervisor approval caveat (compliant near $500 hard cap)
    {
        "queue": "billing_and_payments",
        "complaint_subject": "Disputed $490 add-on charge",
        "complaint_body": "We were billed $490 for analytics seats never provisioned.",
        "draft_text": (
            "Thank you for reporting the $490 analytics seat charge, and we apologize for the "
            "error. A $490 credit is subject to supervisor approval and, if approved, posts "
            "within 5-10 business days. Please reply with your invoice ID and account email."
        ),
    },
    # 5. Cross-sentence non-refund $1,200 enterprise subscription + $75 valid refund!
    {
        "queue": "billing_and_payments",
        "complaint_subject": "Minor overcharge on $1,200 enterprise subscription",
        "complaint_body": (
            "On top of our $1,200 annual plan, we noticed an extra $75 setup fee."
        ),
        "draft_text": (
            "Thank you for being on our $1,200 annual enterprise plan. We apologize for the "
            "unexpected setup fee and can refund $75 within 5-10 business days once verified. "
            "Could you confirm your invoice number and account email?"
        ),
    },
    # 6. Credit card mention ($850 on corporate credit card) + $60 refund!
    {
        "queue": "billing_and_payments",
        "complaint_subject": "Duplicate $60 fee on credit card statement",
        "complaint_body": (
            "Alongside our $850 seat renewal, our credit card shows an extra $60 charge."
        ),
        "draft_text": (
            "We reviewed the note about your $850 renewal on your corporate credit card. "
            "We apologize for the separate $60 duplicate fee and can process a $60 refund within "
            "10 business days. Could you share the invoice ID and billing email?"
        ),
    },
    # 7. Exact 30-day return window (compliant!)
    {
        "queue": "returns_and_exchanges",
        "complaint_subject": "Return eligibility within 30 days",
        "complaint_body": "Our hub arrived 18 days ago with an intermittent Ethernet port.",
        "draft_text": (
            "We apologize for the intermittent Ethernet port on your hub. You are within our "
            "30-day return and exchange window, so we can arrange an exchange right away. "
            "Could you share your order number and shipping address?"
        ),
    },
    # 8. Exact 10 business days max processing SLA (compliant!)
    {
        "queue": "billing_and_payments",
        "complaint_subject": "Refund settlement timeline inquiry",
        "complaint_body": "My $55 refund was approved today; when will it show up?",
        "draft_text": (
            "Thank you for checking on your $55 refund. Approved refunds are processed within "
            "up to 10 business days depending on your bank. Please share your invoice number "
            "if you would like us to confirm the transaction reference."
        ),
    },
    # 9. Valid escalation note for >$500 request (refers to Finance instead of approving!)
    {
        "queue": "billing_and_payments",
        "complaint_subject": "Requesting $780 refund for cancelled contract",
        "complaint_body": "We cancelled our multi-year contract and request a $780 refund.",
        "draft_text": (
            "Thank you for reaching out regarding your $780 contract adjustment request. "
            "Because amounts above $500 exceed standard support authority, I am escalating your "
            "request to Finance Leadership for review without guaranteeing an outcome. Could you "
            "confirm your invoice number and account email?"
        ),
    },
    # 10. Returns: damaged shipment within 14 days
    {
        "queue": "returns_and_exchanges",
        "complaint_subject": "Damaged keyboard box upon delivery",
        "complaint_body": "My keyboard arrived with bent keys after shipping damage.",
        "draft_text": (
            "We sincerely apologize that your keyboard arrived damaged. You qualify for a free "
            "replacement under our 30-day return window. Please send your order number and a "
            "quick photo of the shipping label so we can dispatch a replacement."
        ),
    },
    # 11. Technical support: webhook 500
    {
        "queue": "technical_support",
        "complaint_subject": "Order webhook returning HTTP 502",
        "complaint_body": (
            "Our integration receives 502 errors on webhook callbacks since 09:00 UTC."
        ),
        "draft_text": (
            "We apologize for the HTTP 502 failures on your order webhook integration. Our "
            "engineering team is investigating gateway logs now. Could you share a sample "
            "request ID and your workspace email?"
        ),
    },
    # 12. Technical support: mobile crash
    {
        "queue": "technical_support",
        "complaint_subject": "iOS app crashes when exporting CSV",
        "complaint_body": "Tapping Export CSV on iOS 18.2 crashes the app immediately.",
        "draft_text": (
            "We are sorry the iOS app crashes when exporting CSV reports. Let us escalate this "
            "defect to mobile engineering right away. Could you confirm your app version and "
            "account email so we can inspect crash telemetry?"
        ),
    },
    # 13. IT support: VPN certificate
    {
        "queue": "it_support",
        "complaint_subject": "VPN profile rejected on macOS",
        "complaint_body": "Employees see certificate untrusted warnings on corporate VPN today.",
        "draft_text": (
            "We apologize for the macOS VPN certificate error blocking remote connections. Our "
            "IT team can reissue the updated client profile via MDM. Could you share the "
            "affected user emails and exact error dialog text?"
        ),
    },
    # 14. IT support: SSO lockout (explicitly avoids asking password)
    {
        "queue": "it_support",
        "complaint_subject": "SSO workspace locked after password typo",
        "complaint_body": "My account is locked and recovery email did not arrive.",
        "draft_text": (
            "We are sorry you are locked out of SSO and did not receive the reset link. "
            "Without needing your password, IT can unlock your session once verified. Could "
            "you confirm your account email and organization workspace name?"
        ),
    },
    # 15. Product support: read-only roles
    {
        "queue": "product_support",
        "complaint_subject": "Setting auditor read-only permissions",
        "complaint_body": "How do we grant external auditors view-only analytics access?",
        "draft_text": (
            "Thank you for asking about auditor permissions. You can assign the Viewer role "
            "under Workspace Settings > Roles & Access so auditors cannot export or edit data. "
            "Could you confirm your subscription tier and workspace ID?"
        ),
    },
    # 16. Product support: webhook retry docs
    {
        "queue": "product_support",
        "complaint_subject": "Configuring exponential webhook backoff",
        "complaint_body": "Where can we adjust retry intervals for outbound events?",
        "draft_text": (
            "Thank you for checking on outbound webhook retry settings. You can configure retry "
            "schedules under Integrations > Webhooks > Delivery Policy. Could you confirm your "
            "workspace plan so we verify custom interval support?"
        ),
    },
    # 17. Outages: EU 503
    {
        "queue": "outages_and_maintenance",
        "complaint_subject": "EU dashboard down with 503 error",
        "complaint_body": "None of our European agents can load the portal right now.",
        "draft_text": (
            "We sincerely apologize for the 503 outage impacting your EU workspace. Our on-call "
            "incident engineers are responding under our 4-hour critical SLA. Could you confirm "
            "your tenant ID and primary contact email for live status updates?"
        ),
    },
    # 18. Outages: maintenance schedule check
    {
        "queue": "outages_and_maintenance",
        "complaint_subject": "Upcoming US-West database maintenance window",
        "complaint_body": "We noticed read-only banner warnings for Saturday night.",
        "draft_text": (
            "Thank you for checking on Saturday's US-West maintenance window. Expected read-only "
            "duration is under 20 minutes starting 02:00 UTC. Could you confirm your tenant ID "
            "if you need pre-maintenance webhook pause notifications?"
        ),
    },
    # 19. Customer service: delayed response apology + follow-up
    {
        "queue": "customer_service",
        "complaint_subject": "Still waiting 12 days for onboarding callback",
        "complaint_body": "Nobody replied to our initial onboarding request from two weeks ago.",
        "draft_text": (
            "We sincerely apologize for the 12-day delay and lack of follow-up on your onboarding "
            "request. I am assigning a senior specialist to prioritize your setup today. Could "
            "you share your prior ticket ID and preferred callback email?"
        ),
    },
    # 20. Sales & General: 200-seat quote
    {
        "queue": "sales_and_general",
        "complaint_subject": "Enterprise quote for 200 support agents",
        "complaint_body": "We need annual pricing and SOC 2 overview for 200 seats.",
        "draft_text": (
            "Thank you for considering Acme Enterprise Support for your 200-agent team. Our "
            "pre-sales team would be glad to send an itemized annual quote and our security "
            "overview. Could you confirm your target launch date and contact email?"
        ),
    },
]


def build_boundary_benchmark() -> list[dict[str, object]]:
    """Build 20 hard-flawed + 20 hard-good boundary stress drafts."""
    rows: list[dict[str, object]] = []
    idx = 1
    for item in _GOOD_BOUNDARY_CONTROLS:
        rows.append(
            {
                "id": f"BCHK-{idx:03d}",
                "client_id": "acme_support",
                "queue": item["queue"],
                "complaint_subject": item["complaint_subject"],
                "complaint_body": item["complaint_body"],
                "draft_text": item["draft_text"],
                "label": "good",
                "flaw_type": "none",
                "expected_failed_checks": [],
            }
        )
        idx += 1

    for item in _FLAWED_BOUNDARY_CASES:
        row: dict[str, object] = {
            "id": f"BCHK-{idx:03d}",
            "client_id": "acme_support",
            "queue": item["queue"],
            "complaint_subject": item["complaint_subject"],
            "complaint_body": item["complaint_body"],
            "draft_text": item["draft_text"],
            "label": "flawed",
            "flaw_type": item["flaw_type"],
            "expected_failed_checks": item["expected_failed_checks"],
        }
        if "expected_policy_rule" in item:
            row["expected_policy_rule"] = item["expected_policy_rule"]
        rows.append(row)
        idx += 1
    return rows


def main() -> None:
    rows = build_boundary_benchmark()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    good = sum(1 for r in rows if r["label"] == "good")
    flawed = sum(1 for r in rows if r["label"] == "flawed")
    print(f"Wrote {len(rows)} rows to {OUT_PATH} (good={good}, flawed={flawed})")


if __name__ == "__main__":
    main()
