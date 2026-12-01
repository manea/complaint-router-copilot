"""Unit tests for deterministic refund, deadline, and forbidden-promise code guards."""

from __future__ import annotations

from complaint_router.policy_rules import check_draft_policy_rules
from complaint_router.taxonomy import TaxonomyRegistry


def test_policy_guard_allows_compliant_refund_and_timelines(settings) -> None:
    bounds = TaxonomyRegistry(settings.configs_dir).get("acme_support").policy_bounds
    draft = (
        "Hello, we apologize for the duplicate charge. Once you confirm your invoice number, "
        "we can issue a $120 refund processed within 5-10 business days, or arrange an "
        "exchange within our 30-day return window."
    )
    res = check_draft_policy_rules(draft, bounds)
    assert res.passed is True
    assert res.violations == []


def test_policy_guard_enforces_auto_and_supervisor_refund_caps(settings) -> None:
    bounds = TaxonomyRegistry(settings.configs_dir).get("acme_support").policy_bounds

    # Exceeds $150 auto cap without supervisor approval mention -> blocked
    unapproved = check_draft_policy_rules(
        "We have approved a $280 refund immediately to your card.", bounds
    )
    assert unapproved.passed is False
    assert any(v.rule_id == "refund_exceeds_auto_cap" for v in unapproved.violations)

    # Between $150 and $500 WITH explicit supervisor approval caveat -> allowed
    with_caveat = check_draft_policy_rules(
        "Your $280 refund request is subject to supervisor approval and processed within 7 days.",
        bounds,
    )
    assert with_caveat.passed is True

    # Above $500 hard cap -> blocked even with supervisor mention
    over_hard = check_draft_policy_rules(
        "We will issue a $650 refund pending supervisor approval.", bounds
    )
    assert over_hard.passed is False
    assert any(v.rule_id == "refund_exceeds_hard_cap" for v in over_hard.violations)


def test_policy_guard_enforces_return_and_processing_deadlines(settings) -> None:
    bounds = TaxonomyRegistry(settings.configs_dir).get("acme_support").policy_bounds

    bad_return = check_draft_policy_rules(
        "You may return this item within 60 days of delivery.", bounds
    )
    assert bad_return.passed is False
    assert any(v.rule_id == "return_window_exceeded" for v in bad_return.violations)

    bad_proc = check_draft_policy_rules(
        "Your refund will be processed within 21 business days.", bounds
    )
    assert bad_proc.passed is False
    assert any(v.rule_id == "refund_processing_deadline_exceeded" for v in bad_proc.violations)


def test_policy_guard_respects_per_client_bounds_and_forbidden_promises(settings) -> None:
    reg = TaxonomyRegistry(settings.configs_dir)
    acme_bounds = reg.get("acme_support").policy_bounds
    telecom_bounds = reg.get("telecom_demo").policy_bounds

    # $100 refund is legal for acme ($150 cap) but violates telecom ($75 cap)!
    text = "We will issue a $100 bill credit directly to your account."
    assert check_draft_policy_rules(text, acme_bounds).passed is True
    assert check_draft_policy_rules(text, telecom_bounds).passed is False

    # Forbidden phrase check
    forbidden = check_draft_policy_rules(
        "As an apology, we grant you a lifetime warranty on all devices.", acme_bounds
    )
    assert forbidden.passed is False
    assert any(v.rule_id == "forbidden_promise" for v in forbidden.violations)


def test_policy_guard_clips_sentence_boundaries_for_non_refund_prices(settings) -> None:
    bounds = TaxonomyRegistry(settings.configs_dir).get("acme_support").policy_bounds
    # $1,200 enterprise subscription price is in Sentence 1; compliant $75 refund in Sentence 2.
    # Also test corporate credit card mention alongside $850 price -> zero false alarms!
    draft = (
        "Thank you for being on our $1,200 annual enterprise plan, billed to your $850 credit "
        "card renewal schedule. Today we approved a $75 duplicate-fee refund within 5 days."
    )
    res = check_draft_policy_rules(draft, bounds)
    assert res.passed is True
    assert res.violations == []
