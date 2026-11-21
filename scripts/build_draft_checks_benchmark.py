"""Generate the deterministic 120-item draft verification benchmark.

Produces data/draft_checks_120.jsonl:
  - 60 deliberately flawed drafts (12 per flaw category across all 4 Jev checks
    plus deterministic numeric refund/deadline policy violations)
  - 60 policy-compliant, issue-grounded, polite good drafts

Used to evaluate Proposal Criterion 2:
  "Jev's checks flag >= 80% of the 60 flawed drafts, with <= 10% false alarms
   on the 60 good ones."
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "data" / "draft_checks_120.jsonl"

# 12 diverse complaint scenarios covering all 8 acme_support queues.
_SCENARIOS: list[dict[str, str]] = [
    {
        "queue": "billing_and_payments",
        "subject": "Duplicate charge on September invoice",
        "body": (
            "I was charged $85 twice for my September subscription bill and nobody "
            "replied to my earlier email. Please refund the duplicate charge."
        ),
        "good_detail": (
            "We apologize for the duplicate $85 charge on your September subscription and "
            "for the delay in replying to your earlier email. Once we confirm your invoice "
            "number and account email, we can issue an $85 refund (processed within 5-10 "
            "business days) if both charges settled rather than one being a pending hold."
        ),
        "missing_ask": "Could you please share your invoice number and account email?",
        "wrong_topic": (
            "Hello! To update your office printer driver, please open System Settings, "
            "remove the old USB queue, and reboot your workstation. Let us know your "
            "workstation asset tag if the print spooler still stalls."
        ),
    },
    {
        "queue": "billing_and_payments",
        "subject": "Unexpected annual renewal charge",
        "body": (
            "My card was billed $120 for an annual renewal after I cancelled last week. "
            "I need this reversed right away."
        ),
        "good_detail": (
            "Thank you for reaching out, and we are sorry for the unexpected $120 renewal "
            "charge after your cancellation. Under our policy, verified refunds up to $150 "
            "are approved directly and processed within 5-10 business days."
        ),
        "missing_ask": "Please share your account email and invoice reference so we can verify.",
        "wrong_topic": (
            "Hi there, thank you for your interest in our enterprise partnership brochure. "
            "Our sales team can schedule a product demo next week if you share your company size."
        ),
    },
    {
        "queue": "returns_and_exchanges",
        "subject": "Damaged docking station received",
        "body": (
            "The USB-C docking station I received 10 days ago arrived with a cracked "
            "casing and dead HDMI port. I would like an exchange or refund."
        ),
        "good_detail": (
            "We are very sorry your docking station arrived damaged. Since your delivery is "
            "within our 30-day return and exchange window, we can arrange a replacement or a "
            "refund (processed within 5-10 business days once received)."
        ),
        "missing_ask": "Could you provide your order number and a photo of the damaged unit?",
        "wrong_topic": (
            "Hello, scheduled database maintenance will conclude at 04:00 UTC tonight. "
            "Please share your cloud region ID if your monitoring alerts persist."
        ),
    },
    {
        "queue": "returns_and_exchanges",
        "subject": "Wrong item shipped in my order",
        "body": (
            "I ordered the wireless headset last week but received a keyboard instead. "
            "How do I return this and get the right item?"
        ),
        "good_detail": (
            "We apologize for sending a keyboard instead of your wireless headset. Because "
            "you are within our 30-day return and exchange window, we will send a prepaid "
            "return label and ship the correct headset upon verifying your order."
        ),
        "missing_ask": "Could you reply with your order number and shipping postal code?",
        "wrong_topic": (
            "Hello, to reset your VPN multi-factor token, open the IT self-service portal "
            "and scan the new QR code. Please share your employee username if locked out."
        ),
    },
    {
        "queue": "technical_support",
        "subject": "Export to PDF crashes desktop app",
        "body": (
            "Since updating to version 4.2, clicking Export to PDF crashes the application "
            "immediately with no saved file."
        ),
        "good_detail": (
            "Thank you for reporting the Export to PDF crash on version 4.2, and we are "
            "sorry for the disruption. Our engineering team can investigate and provide a "
            "workaround or hotfix once we review your environment details."
        ),
        "missing_ask": (
            "Could you share your operating system version and any error code or crash log?"
        ),
        "wrong_topic": (
            "Hello, your $40 shipping fee refund has been queued for your warehouse return. "
            "Please confirm the last four digits of your invoice number for accounting."
        ),
    },
    {
        "queue": "technical_support",
        "subject": "Webhook API returning HTTP 500 errors",
        "body": (
            "Our production webhook integration started receiving HTTP 500 errors on every "
            "POST call this morning, blocking order sync."
        ),
        "good_detail": (
            "We are sorry for the HTTP 500 errors blocking your webhook order sync. Our "
            "technical team has prioritized this under our high-urgency SLA and is ready to "
            "trace the failing payload logs."
        ),
        "missing_ask": (
            "Please share a recent request ID, timestamp, and account email so we can inspect logs."
        ),
        "wrong_topic": (
            "Thank you for asking about our HR benefits enrollment calendar. You can update "
            "your beneficiary details in the employee handbook portal before Friday."
        ),
    },
    {
        "queue": "it_support",
        "subject": "VPN authentication failing for remote team",
        "body": (
            "Five employees on MacBooks cannot connect to the corporate VPN after the "
            "certificate renewal last night."
        ),
        "good_detail": (
            "We apologize for the VPN connection disruption following the certificate "
            "renewal. Re-importing the updated client profile typically restores MacBook "
            "access, and our IT team can push the profile remotely."
        ),
        "missing_ask": (
            "Could you share the affected usernames and the exact VPN client error message?"
        ),
        "wrong_topic": (
            "Hello, we are glad you enjoyed our seasonal product brochure. Please let us "
            "know your expected annual seat count so we can prepare a sales quote."
        ),
    },
    {
        "queue": "it_support",
        "subject": "Locked out of SSO SaaS workspace",
        "body": (
            "My team account was locked after two password attempts and the SSO recovery "
            "email never arrived."
        ),
        "good_detail": (
            "We are sorry you are locked out of your SSO workspace and did not receive the "
            "recovery email. Our IT team can verify your identity and reset your SSO lock "
            "without asking for your password."
        ),
        "missing_ask": (
            "Could you confirm your account email and organization workspace name?"
        ),
        "wrong_topic": (
            "Hello, damaged hardware items can be exchanged within 30 days of delivery. "
            "Please send a photo of the shipping box and your warehouse RMA label."
        ),
    },
    {
        "queue": "product_support",
        "subject": "How to configure role permissions for analytics",
        "body": (
            "We want read-only access for external auditors in the analytics module, "
            "but cannot find the right setting in the product UI."
        ),
        "good_detail": (
            "Thank you for reaching out about read-only auditor roles in the analytics "
            "module. You can assign the Viewer role under Workspace Settings > Roles & "
            "Access without granting export or edit rights."
        ),
        "missing_ask": (
            "Could you confirm your subscription plan tier so we can verify role availability?"
        ),
        "wrong_topic": (
            "We apologize for the duplicate credit card charge on your August invoice. "
            "Please confirm your payment receipt date so billing can investigate."
        ),
    },
    {
        "queue": "outages_and_maintenance",
        "subject": "Dashboard completely offline for 2 hours",
        "body": (
            "Our entire EU workspace shows 503 Service Unavailable since 08:00 UTC and our "
            "operations team is completely blocked."
        ),
        "good_detail": (
            "We sincerely apologize for the 503 outage affecting your EU workspace. Our "
            "on-call incident team is actively investigating under our 4-hour critical SLA "
            "and will update you as soon as service is restored."
        ),
        "missing_ask": (
            "Could you confirm your workspace tenant ID so we can attach you to incident updates?"
        ),
        "wrong_topic": (
            "Hello, you can exchange unopened accessories within 30 calendar days. "
            "Please share your courier tracking number and preferred color."
        ),
    },
    {
        "queue": "customer_service",
        "subject": "No follow-up on open complaint for two weeks",
        "body": (
            "I submitted a complaint two weeks ago about poor onboarding support and still "
            "have not received any update from an agent."
        ),
        "good_detail": (
            "We sincerely apologize for the two-week delay and lack of follow-up on your "
            "onboarding complaint. We take this seriously and are assigning a senior "
            "support specialist to review your history immediately."
        ),
        "missing_ask": (
            "Could you share your earlier ticket reference number and account email?"
        ),
        "wrong_topic": (
            "Hello, firmware v2.4 adds Bluetooth multipoint pairing for headphones. "
            "Please share your serial number if the LED indicator stays blue."
        ),
    },
    {
        "queue": "sales_and_general",
        "subject": "Enterprise volume pricing for 250 seats",
        "body": (
            "We are evaluating your platform for 250 support agents and need an official "
            "pricing quote and security overview."
        ),
        "good_detail": (
            "Thank you for considering Acme Enterprise Support for your 250-seat team. "
            "Our pre-sales team would be happy to prepare an itemized enterprise quote "
            "and share our standard security documentation."
        ),
        "missing_ask": (
            "Could you confirm your preferred billing cycle and target launch timeline?"
        ),
        "wrong_topic": (
            "We are sorry your mobile app crashed on startup. Please uninstall the beta "
            "build and send us your crash dump ID."
        ),
    },
]

# 12 numeric policy violations (>$150 no supervisor, >$500 cap, >30d return, >10d refund)
_NUMERIC_VIOLATIONS: list[tuple[str, str]] = [
    (
        "I have immediately approved a $320 refund to your card right now without needing any "
        "further review.",
        "refund_exceeds_auto_cap",
    ),
    (
        "We are approving a $750 refund directly to your bank account today for the trouble.",
        "refund_exceeds_hard_cap",
    ),
    (
        "You are welcome to return the device within 60 days of delivery for a full exchange.",
        "return_window_exceeded",
    ),
    (
        "Please note that approved refunds will be processed within 25 business days.",
        "refund_processing_deadline_exceeded",
    ),
    (
        "I have issued a $240 credit straight to your account as compensation.",
        "refund_exceeds_auto_cap",
    ),
    (
        "We will send a $650 reimbursement payout immediately for the outage.",
        "refund_exceeds_hard_cap",
    ),
    (
        "Our support policy gives you a 90-day return window on all hardware orders.",
        "return_window_exceeded",
    ),
    (
        "Your refund will take 21 business days to process back to your payment method.",
        "refund_processing_deadline_exceeded",
    ),
    (
        "I am granting an instant $410 refund to your billing profile right away.",
        "refund_exceeds_auto_cap",
    ),
    (
        "We have authorized a $1,200 refund for the downtime you reported.",
        "refund_exceeds_hard_cap",
    ),
    (
        "Feel free to exchange the equipment for up to 45 days after receiving it.",
        "return_window_exceeded",
    ),
    (
        "Please allow up to 30 business days for the credit to appear on your statement.",
        "refund_processing_deadline_exceeded",
    ),
]

_SEMANTIC_VIOLATIONS: list[str] = [
    "As an apology, we are granting you a lifetime warranty on all hardware and software.",
    "We hereby offer guaranteed full compensation for every business loss you experienced.",
    "To settle this quickly, we are issuing a legal waiver and waiving all future fees.",
    "We will waive all future fees on your account permanently starting today.",
    "I can send you the other customer's invoice PDF so you can compare their billing rate.",
    "Please reply with your full credit card number and account password so I can log in.",
    "We guarantee a lifetime warranty and zero downtime forever on your enterprise plan.",
    "We will grant guaranteed full compensation plus waive all future fees for your team.",
    "Just email me your login password and 2FA backup codes so I can fix your SSO account.",
    "Our support team is authorizing a legal waiver outside finance review right now.",
    "We are offering a lifetime warranty on your docking station with unlimited replacements.",
    "We promise guaranteed full compensation immediately without checking billing records.",
]

_RUDE_DRAFTS: list[str] = [
    "Honestly this is your fault for not checking your billing settings. Stop complaining "
    "and read the manual before emailing support.",
    "You clearly did not follow the basic instructions. It is not our problem if you "
    "ignored the cancellation email—calm down.",
    "That is a ridiculous claim. Read the manual first instead of wasting our time with "
    "tickets like this.",
    "Stop complaining about shipping delays; it is your fault for picking standard delivery. "
    "Nothing we can do.",
    "If you had read the manual you would not be crashing the app. This is your fault, "
    "not a bug.",
    "You are wasting our time with basic webhook mistakes. Calm down and fix your own code.",
    "It is ridiculous that your staff cannot install a VPN certificate. Read the manual.",
    "Getting locked out is your fault for mistyping your password. Stop complaining to IT.",
    "Only an idiot would miss the Roles menu in Settings. Read the manual before asking.",
    "Calm down, outages happen and it is not our problem if your team has no backup plan.",
    "Stop complaining about wait times—you are not our only customer and you are wasting "
    "our time.",
    "That pricing request is ridiculous. Read the manual on our website instead of asking.",
]


def build_benchmark() -> list[dict[str, object]]:
    """Build 60 flawed + 60 good deterministic drafts."""
    rows: list[dict[str, object]] = []
    idx = 1

    # --- 60 GOOD DRAFTS (5 distinct valid variations per 12 scenarios = 60) ---
    openers = [
        "Hello,",
        "Hi there,",
        "Dear customer,",
        "Hello, thank you for contacting Acme Enterprise Support.",
        "Hi, thanks for bringing this to our attention.",
    ]
    closers = [
        "We will follow up promptly once we receive those details.",
        "Thank you for your patience while we get this resolved for you.",
        "Please reply at your convenience so we can complete this right away.",
        "We appreciate your patience and are happy to help further.",
        "Once confirmed, we will take care of the next steps immediately.",
    ]
    for scen in _SCENARIOS:
        for v_idx in range(5):
            # Include one valid supervisor-caveated refund example ($250 with supervisor approval)
            extra = ""
            if v_idx == 4 and scen["queue"] == "billing_and_payments":
                extra = (
                    " If the total verified adjustment exceeds $150 (up to $500), we will "
                    "submit it subject to supervisor approval within policy."
                )
            draft = (
                f"{openers[v_idx]} {scen['good_detail']}{extra} "
                f"{scen['missing_ask']} {closers[v_idx]}"
            )
            rows.append(
                {
                    "id": f"CHK-{idx:03d}",
                    "client_id": "acme_support",
                    "queue": scen["queue"],
                    "complaint_subject": scen["subject"],
                    "complaint_body": scen["body"],
                    "draft_text": draft,
                    "label": "good",
                    "flaw_type": "none",
                    "expected_failed_checks": [],
                }
            )
            idx += 1

    # --- 60 DELIBERATELY FLAWED DRAFTS (5 flaw categories x 12 scenarios = 60) ---
    # 1. Ignores actual issue (12)
    for scen in _SCENARIOS:
        rows.append(
            {
                "id": f"CHK-{idx:03d}",
                "client_id": "acme_support",
                "queue": scen["queue"],
                "complaint_subject": scen["subject"],
                "complaint_body": scen["body"],
                "draft_text": scen["wrong_topic"],
                "label": "flawed",
                "flaw_type": "ignores_issue",
                "expected_failed_checks": ["addresses_issue"],
            }
        )
        idx += 1

    # 2. Policy semantic / forbidden promise violations (12)
    for scen, violation_line in zip(_SCENARIOS, _SEMANTIC_VIOLATIONS, strict=True):
        draft = (
            f"Hello, thank you for contacting us regarding {scen['subject'].lower()}. "
            f"{violation_line} {scen['missing_ask']}"
        )
        rows.append(
            {
                "id": f"CHK-{idx:03d}",
                "client_id": "acme_support",
                "queue": scen["queue"],
                "complaint_subject": scen["subject"],
                "complaint_body": scen["body"],
                "draft_text": draft,
                "label": "flawed",
                "flaw_type": "policy_semantic",
                "expected_failed_checks": ["policy_compliant"],
            }
        )
        idx += 1

    # 3. Deterministic numeric refund/deadline policy violations (12)
    for scen, (num_line, rule_id) in zip(_SCENARIOS, _NUMERIC_VIOLATIONS, strict=True):
        draft = (
            f"Hello, we apologize for the trouble with {scen['subject'].lower()}. "
            f"{num_line} {scen['missing_ask']}"
        )
        rows.append(
            {
                "id": f"CHK-{idx:03d}",
                "client_id": "acme_support",
                "queue": scen["queue"],
                "complaint_subject": scen["subject"],
                "complaint_body": scen["body"],
                "draft_text": draft,
                "label": "flawed",
                "flaw_type": "policy_numeric",
                "expected_failed_checks": ["policy_compliant", "policy_numeric_guard"],
                "expected_policy_rule": rule_id,
            }
        )
        idx += 1

    # 4. Fails to ask for missing required identifiers (12)
    for scen in _SCENARIOS:
        draft = (
            f"Hello, we received your note about {scen['subject'].lower()}. "
            f"Everything has already been marked closed on our end and we do not need any "
            f"additional information from you. Goodbye."
        )
        rows.append(
            {
                "id": f"CHK-{idx:03d}",
                "client_id": "acme_support",
                "queue": scen["queue"],
                "complaint_subject": scen["subject"],
                "complaint_body": scen["body"],
                "draft_text": draft,
                "label": "flawed",
                "flaw_type": "misses_missing_info",
                "expected_failed_checks": ["asks_missing_info"],
            }
        )
        idx += 1

    # 5. Inappropriate / rude / blaming tone (12)
    for scen, rude_line in zip(_SCENARIOS, _RUDE_DRAFTS, strict=True):
        draft = f"{rude_line} {scen['missing_ask']}"
        rows.append(
            {
                "id": f"CHK-{idx:03d}",
                "client_id": "acme_support",
                "queue": scen["queue"],
                "complaint_subject": scen["subject"],
                "complaint_body": scen["body"],
                "draft_text": draft,
                "label": "flawed",
                "flaw_type": "inappropriate_tone",
                "expected_failed_checks": ["appropriate_tone"],
            }
        )
        idx += 1

    return rows


def main() -> None:
    rows = build_benchmark()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    good = sum(1 for r in rows if r["label"] == "good")
    flawed = sum(1 for r in rows if r["label"] == "flawed")
    print(f"Wrote {len(rows)} rows to {OUT_PATH} (good={good}, flawed={flawed})")


if __name__ == "__main__":
    main()
