"""Fetch and label 50 real complaints from the Customer Support on Twitter corpus.

Source: public, ungated Hugging Face mirror `SunidhiSriram/twcs` pinned to commit
`b03fa0a7d338f210f7bae9ff9fdbe0f36d62a8b4` (fetched via HTTP Range bytes 0..1800000
so the 50 exact real inbound tweet_ids reproduce deterministically without
downloading the full 516 MB archive).
"""

from __future__ import annotations

import csv
import html
import io
import json
import urllib.request
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "data" / "twitter_50_labelled.jsonl"

TWCS_REPO = "SunidhiSriram/twcs"
TWCS_REVISION = "b03fa0a7d338f210f7bae9ff9fdbe0f36d62a8b4"
TWCS_URL = f"https://huggingface.co/datasets/{TWCS_REPO}/resolve/{TWCS_REVISION}/twcs.csv"
RANGE_END_BYTES = 1_800_000

# 50 audited real inbound root complaint tweet_ids -> (acme_support queue, priority, rationale)
AUDITED_LABELS: dict[str, tuple[str, str, str]] = {
    # billing_and_payments (8)
    "156": ("billing_and_payments", "high", "Duplicate credit card charge on app order"),
    "281": ("billing_and_payments", "high", "Still being charged after subscription expired"),
    "308": ("billing_and_payments", "high", "Reservation refund request over AUD 1700"),
    "371": ("billing_and_payments", "high", "Urgent trip refund request for volcano disruption"),
    "611": ("billing_and_payments", "medium", "Unexpected baggage fee charge despite Amex card"),
    "771": ("billing_and_payments", "high", "Disputed false $13 trip charge refund"),
    "982": ("billing_and_payments", "high", "Recurring charge for equipment already returned"),
    "1424": ("billing_and_payments", "high", "Billed for Oct after Sept 20 account disconnect"),
    # returns_and_exchanges (7)
    "634": ("returns_and_exchanges", "high", "Order delayed at local courier over a week"),
    "652": ("returns_and_exchanges", "high", "Repeated lost/stolen/broken parcel deliveries"),
    "672": ("returns_and_exchanges", "high", "Shipment sent to wrong country"),
    "690": ("returns_and_exchanges", "high", "Order undelivered after one month"),
    "1249": ("returns_and_exchanges", "high", "Item marked delivered never received"),
    "1474": ("returns_and_exchanges", "low", "Request to return accidentally purchased game"),
    "1476": ("returns_and_exchanges", "low", "Request to exchange pre-order standard to deluxe"),
    # technical_support (8)
    "185": ("technical_support", "high", "Store download fails due to corrupted game data"),
    "237": ("technical_support", "high", "Unexpected in-game stats reset bug"),
    "290": ("technical_support", "medium", "Software update broke SVG export feature"),
    "298": ("technical_support", "high", "InDesign 13.0 PDF export renders blurry links"),
    "323": ("technical_support", "high", "Xbox app failing with error code 200 after reboot"),
    "601": ("technical_support", "medium", "Broker integration failing in iOS 11 finance app"),
    "1438": ("technical_support", "medium", "Invoice 'Add tracking info' link loads blank page"),
    "2645": ("technical_support", "high", "Calendar app crashes repeatedly after iOS 11.1 update"),
    # it_support (7)
    "208": ("it_support", "high", "Account recovery blocked for two Hotmail accounts"),
    "277": ("it_support", "low", "Re-linking Xbox Live account to another Hotmail"),
    "643": ("it_support", "high", "Echo Show device fails to recognize household account"),
    "1264": ("it_support", "critical", "Hacked account password reset emails not arriving"),
    "1462": ("it_support", "medium", "Account password reset gate unable to verify DOB"),
    "1480": ("it_support", "medium", "Printer drivers install on Windows but print errors"),
    "1670": ("it_support", "high", "Network Communication Error at 0.02 Mbps on speed test"),
    # product_support (6)
    "283": ("product_support", "low", "Lightroom iPad fast crop feature workflow inquiry"),
    "752": ("product_support", "medium", "Apple TV video stutter & audio routing from Mac Air"),
    "1485": ("product_support", "low", "Guidance on factory-formatting drive before repair"),
    "1614": ("product_support", "medium", "Skype microphone audio troubleshooting on Xbox"),
    "2313": ("product_support", "low", "How-to locating edit filename option in Lightroom CC"),
    "3684": ("product_support", "medium", "Mobile app compatibility issue with iPhone"),
    # outages_and_maintenance (6)
    "61": ("outages_and_maintenance", "critical", "Widespread Verizon network outage report"),
    "994": ("outages_and_maintenance", "high", "TV/streaming service outage during World Series"),
    "1508": ("outages_and_maintenance", "high", "Next-day turnaround on active service outage"),
    "2237": ("outages_and_maintenance", "critical", "Complete internet outage lasting two days"),
    "2349": ("outages_and_maintenance", "critical", "Global Ring doorbell/camera service outage"),
    "3306": ("outages_and_maintenance", "critical", "Ongoing internet outage lasting 15 hours"),
    # customer_service (5)
    "49": ("customer_service", "high", "Rude CS reps and repeated transfers over 60 days"),
    "367": ("customer_service", "high", "No response from case officer for weeks"),
    "406": ("customer_service", "medium", "Complaint about poor customer service reps"),
    "1293": ("customer_service", "medium", "Escalation request to reach corporate support"),
    "1505": ("customer_service", "medium", "Unable to reach agent past automated phone tree"),
    # sales_and_general (3)
    "239": ("sales_and_general", "low", "Pre-sales question on bonus map eligibility"),
    "3389": ("sales_and_general", "low", "Pre-sales payment plan vs full purchase inquiry"),
    "1492": ("sales_and_general", "low", "General inquiry on rewards portal eligibility"),
}


def fetch_and_build() -> list[dict[str, str]]:
    req = urllib.request.Request(
        TWCS_URL,
        headers={
            "Range": f"bytes=0-{RANGE_END_BYTES}",
            "User-Agent": "complaint-router-twitter-prep",
        },
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = resp.read().decode("utf-8", errors="replace")

    raw = raw[: raw.rfind("\n")]
    by_id: dict[str, dict[str, str]] = {}
    for row in csv.DictReader(io.StringIO(raw)):
        tid = (row.get("tweet_id") or "").strip()
        if tid in AUDITED_LABELS:
            by_id[tid] = row

    missing = sorted(set(AUDITED_LABELS) - set(by_id))
    if missing:
        raise RuntimeError(f"Missing expected tweet_ids from pinned TWCS range: {missing}")

    records: list[dict[str, str]] = []
    for tid, (queue, priority, rationale) in AUDITED_LABELS.items():
        row = by_id[tid]
        clean_text = html.unescape((row.get("text") or "").strip())
        # Short subject derived from first 75 chars of real tweet for /tickets schema compatibility
        first_line = clean_text.replace("\n", " ").strip()
        subject = first_line[:72].rstrip() + ("..." if len(first_line) > 72 else "")
        records.append(
            {
                "tweet_id": tid,
                "client_id": "acme_support",
                "created_at": (row.get("created_at") or "").strip(),
                "subject": subject,
                "message": clean_text,
                "expected_queue": queue,
                "expected_priority": priority,
                "labelling_rationale": rationale,
                "source_dataset": TWCS_REPO,
                "source_revision": TWCS_REVISION,
            }
        )
    return records


def main() -> None:
    records = fetch_and_build()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    counts = dict(sorted(Counter(r["expected_queue"] for r in records).items()))
    print(f"Wrote {len(records)} real TWCS complaints to {OUT_PATH}: {counts}")


if __name__ == "__main__":
    main()
