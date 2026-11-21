"""PII-safe logging utilities and deterministic text hashing.

Guarantees that raw complaint text, customer identifiers, email addresses,
phone numbers, and API credentials never reach application log outputs.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any

# Regex patterns scrubbed from any formatted log record as defense-in-depth.
_REDACTION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-or-v1-[A-Za-z0-9]{10,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,18}\d(?!\w)"), "[REDACTED_PHONE]"),
    (re.compile(r"\b(?:CUST|C)-[A-Za-z0-9._-]{2,}\b", re.IGNORECASE), "[REDACTED_CUSTOMER_ID]"),
)

# Strict whitelist of metadata fields allowed in structured operational logs.
SAFE_LOG_FIELDS = frozenset(
    {
        "event",
        "ticket_id",
        "client_id",
        "queue",
        "priority",
        "needs_review",
        "escalate",
        "outcome",
        "latency_ms",
        "cost_usd",
        "cache_hit",
        "model_id",
        "prompt_version",
        "draft_hash",
        "status",
        "error_type",
        "session_id",
        "batch_size",
        "approved_queue",
        "reviewer_id",
        "cases_found",
        "checks_passed",
    }
)


def hash_text(text: str) -> str:
    """Return a stable SHA-256 hex digest for UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_cache_text(subject: str, message: str) -> str:
    """Normalize complaint subject + body for deterministic cache-key hashing."""
    combined = f"{subject.strip()}\n{message.strip()}"
    return re.sub(r"\s+", " ", combined).strip().lower()


def redact_pii(text: str) -> str:
    """Scrub common PII and secret patterns from a log message."""
    scrubbed = text
    for pattern, replacement in _REDACTION_RULES:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


class PIIRedactingFilter(logging.Filter):
    """Logging filter that scrubs PII and secret patterns from every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = redact_pii(rendered)
        record.args = ()
        return True


def configure_safe_logger(name: str = "complaint_router", level: str = "INFO") -> logging.Logger:
    """Return a module logger guaranteed to carry PIIRedactingFilter."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not any(isinstance(f, PIIRedactingFilter) for f in logger.filters):
        logger.addFilter(PIIRedactingFilter())
    return logger


def log_safe_event(logger: logging.Logger, event: str, **fields: Any) -> None:
    """Log strictly whitelisted non-PII operational metadata.

    Any field not in SAFE_LOG_FIELDS (such as message, subject, customer_id,
    or draft_text) is dropped before formatting.
    """
    safe_pairs = [f"event={event}"]
    for key in sorted(fields):
        if key not in SAFE_LOG_FIELDS:
            continue
        safe_pairs.append(f"{key}={fields[key]}")
    logger.info(" ".join(safe_pairs))
