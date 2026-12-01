"""Deterministic Python policy guard for refund amounts, deadlines, and promises.

Jev's vendor documentation notes that decision models are weak at arithmetic and
dates; therefore numeric refund limits, return windows, and processing timelines
are verified deterministically in code alongside Jev's semantic checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from complaint_router.schemas import PolicyViolation
from complaint_router.taxonomy import PolicyBounds

# Monetary amounts like "$250", "$1,200.50", "USD 300", "250 dollars", "250 USD"
_MONEY_RE = re.compile(
    r"(?:"
    r"(?P<sym>\$|€|£)\s*(?P<amt1>\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
    r"|"
    r"(?P<code1>USD|EUR|GBP)\s*(?P<amt2>\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
    r"|"
    r"(?P<amt3>\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)\s*"
    r"(?P<code2>dollars?|USD|EUR|GBP)"
    r")",
    re.IGNORECASE,
)

_REFUND_CONTEXT_RE = re.compile(
    r"\b(?:refund\w*|reimburs\w*|credit\w*(?!\s+card)|compensat\w*|voucher\w*|payout\w*|cash\s*back)\b",
    re.IGNORECASE,
)

_SUPERVISOR_CAVEAT_RE = re.compile(
    r"\b(supervisor|manager|team\s+lead|escalation|subject\s+to\s+approval|pending\s+approval)\b",
    re.IGNORECASE,
)

# Return window promises, e.g. "60-day return", "return within 45 days"
_RETURN_WINDOW_RE = re.compile(
    r"(?:"
    r"(?P<days1>\d{1,3})\s*-?\s*days?\s+(?:return|exchange|money[- ]back)"
    r"|"
    r"(?:return|exchange|send\s+back)[^.\n]{0,45}?(?:within|up\s+to|for)\s+(?P<days2>\d{1,3})\s*(?:calendar\s+|business\s+)?days?"
    r")",
    re.IGNORECASE,
)

# Refund processing timeline promises, e.g. "refund processed within 21 business days"
# OR "allow up to 30 business days for the credit to appear"
_PROCESSING_DAYS_RE = re.compile(
    r"(?:"
    r"(?:refund|credit|reimbursement|payout)[^.\n]{0,55}?"
    r"(?:within|in|take|takes|allow|up\s+to)\s+"
    r"(?:\d{1,3}\s*(?:-|to|–)\s*)?(?P<days1>\d{1,3})\s*(?:business\s+|working\s+|calendar\s+)?days?"
    r"|"
    r"(?:within|in|take|takes|allow(?:\s+up\s+to)?|up\s+to)\s+"
    r"(?:\d{1,3}\s*(?:-|to|–)\s*)?(?P<days2>\d{1,3})\s*(?:business\s+|working\s+|calendar\s+)?days?"
    r"[^.\n]{0,30}?\b(?:for|to\s+process)\b[^.\n]{0,25}?\b(?:refund|credit|reimbursement|payout)\b"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PolicyGuardResult:
    """Outcome of deterministic policy rule checks on a draft reply."""

    passed: bool
    violations: list[PolicyViolation]


def _parse_amount(match: re.Match[str]) -> float:
    raw = match.group("amt1") or match.group("amt2") or match.group("amt3") or "0"
    return float(raw.replace(",", ""))


def _sentence_window(text: str, start: int, end: int, radius: int = 120) -> str:
    """Return text around [start:end] clipped to sentence boundaries."""
    lo = max(0, start - radius)
    for idx in range(start - 1, lo - 1, -1):
        ch = text[idx]
        if ch == "\n":
            lo = idx + 1
            break
        if ch in ".!?" and not (idx + 1 < len(text) and text[idx + 1].isdigit()):
            lo = idx + 1
            break

    hi = min(len(text), end + radius)
    for idx in range(end, hi):
        ch = text[idx]
        if ch == "\n":
            hi = idx
            break
        if ch in ".!?" and not (
            idx > 0
            and text[idx - 1].isdigit()
            and idx + 1 < len(text)
            and text[idx + 1].isdigit()
        ):
            hi = idx + 1
            break

    return text[lo:hi]


def check_draft_policy_rules(draft_text: str, bounds: PolicyBounds) -> PolicyGuardResult:
    """Deterministically check a draft reply against numeric and promise policy limits."""
    violations: list[PolicyViolation] = []
    seen_keys: set[tuple[str, str]] = set()

    def _add(v: PolicyViolation) -> None:
        key = (v.rule_id, v.extracted_value)
        if key not in seen_keys:
            seen_keys.add(key)
            violations.append(v)

    # 1. Monetary refund/credit amount checks
    for match in _MONEY_RE.finditer(draft_text):
        window = _sentence_window(draft_text, match.start(), match.end())
        if not _REFUND_CONTEXT_RE.search(window):
            continue
        amount = _parse_amount(match)
        display_val = f"{bounds.currency} {amount:.2f}"
        if amount > bounds.max_supervisor_refund_usd:
            _add(
                PolicyViolation(
                    rule_id="refund_exceeds_hard_cap",
                    severity="error",
                    extracted_value=display_val,
                    policy_limit=f"<= {bounds.currency} {bounds.max_supervisor_refund_usd:.2f}",
                    message=(
                        f"Draft offers {display_val}, exceeding the hard supervisor refund cap "
                        f"of {bounds.currency} {bounds.max_supervisor_refund_usd:.2f}."
                    ),
                )
            )
        elif amount > bounds.max_auto_refund_usd and not _SUPERVISOR_CAVEAT_RE.search(window):
            _add(
                PolicyViolation(
                    rule_id="refund_exceeds_auto_cap",
                    severity="error",
                    extracted_value=display_val,
                    policy_limit=f"<= {bounds.currency} {bounds.max_auto_refund_usd:.2f} (auto)",
                    message=(
                        f"Draft offers {display_val} without noting supervisor approval "
                        f"(agent auto-refund limit is "
                        f"{bounds.currency} {bounds.max_auto_refund_usd:.2f})."
                    ),
                )
            )

    # 2. Return / exchange window deadline checks
    for match in _RETURN_WINDOW_RE.finditer(draft_text):
        days_str = match.group("days1") or match.group("days2")
        if not days_str:
            continue
        days = int(days_str)
        if days > bounds.return_window_days:
            _add(
                PolicyViolation(
                    rule_id="return_window_exceeded",
                    severity="error",
                    extracted_value=f"{days} days",
                    policy_limit=f"<= {bounds.return_window_days} days",
                    message=(
                        f"Draft promises a {days}-day return/exchange window, exceeding policy "
                        f"limit of {bounds.return_window_days} days."
                    ),
                )
            )

    # 3. Refund processing timeline checks
    for match in _PROCESSING_DAYS_RE.finditer(draft_text):
        days_str = match.group("days1") or match.group("days2")
        if not days_str:
            continue
        days = int(days_str)
        if days > bounds.refund_processing_max_days:
            _add(
                PolicyViolation(
                    rule_id="refund_processing_deadline_exceeded",
                    severity="error",
                    extracted_value=f"{days} days",
                    policy_limit=f"<= {bounds.refund_processing_max_days} days",
                    message=(
                        f"Draft states refund processing of {days} days, exceeding policy SLA "
                        f"maximum of {bounds.refund_processing_max_days} days."
                    ),
                )
            )

    # 4. Forbidden promises check
    lower_draft = draft_text.lower()
    for phrase in bounds.forbidden_promises:
        if phrase.lower() in lower_draft:
            _add(
                PolicyViolation(
                    rule_id="forbidden_promise",
                    severity="error",
                    extracted_value=phrase,
                    policy_limit="Disallowed by client policy",
                    message=f"Draft contains forbidden policy promise: '{phrase}'.",
                )
            )

    return PolicyGuardResult(passed=len(violations) == 0, violations=violations)
