"""Zero-code client taxonomy onboarding and YAML validation tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from complaint_router.taxonomy import TaxonomyRegistry, load_client_config


def test_second_client_telecom_demo_routes_without_code_changes(client: TestClient) -> None:
    clients_resp = client.get("/clients")
    assert clients_resp.status_code == 200
    client_ids = {c["client_id"] for c in clients_resp.json()}
    assert {"acme_support", "telecom_demo"} <= client_ids

    telecom_queues = next(
        c["queues"] for c in clients_resp.json() if c["client_id"] == "telecom_demo"
    )

    samples = [
        ("5G signal drops", "My 5G cellular calls keep dropping and SMS fails indoors."),
        ("Roaming bill overcharge", "I got an unexpected international roaming bill charge."),
        ("eSIM porting stuck", "My eSIM activation failed during MNP number porting."),
        ("Home fiber down", "Our residential fiber broadband router and Wi-Fi are offline."),
    ]
    for idx, (subj, msg) in enumerate(samples):
        resp = client.post(
            "/tickets",
            json={
                "customer_id": f"TEL-{idx + 1:03d}",
                "subject": subj,
                "message": msg,
                "client_id": "telecom_demo",
            },
        )
        assert resp.status_code == 201
        routing = resp.json()["routing"]
        assert routing["queue"] in telecom_queues
        assert set(routing["queue_probabilities"]) == set(telecom_queues)


def test_jev_questions_generated_dynamically_from_yaml(settings) -> None:
    reg = TaxonomyRegistry(settings.configs_dir)
    acme_q = reg.get("acme_support").to_jev_routing_questions()
    tel_q = reg.get("telecom_demo").to_jev_routing_questions()

    assert len(acme_q["queue"]["criteria"]) == 8
    assert len(tel_q["queue"]["criteria"]) == 5
    assert set(acme_q["queue"]["criteria"]).isdisjoint(set(tel_q["queue"]["criteria"]))
    assert acme_q["priority"]["type"] == "score"
    assert acme_q["escalate"]["type"] == "noul"


def test_invalid_taxonomy_yaml_rejected_loudly(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "broken.yaml"
    bad_yaml.write_text(
        """
client_id: broken_corp
display_name: Broken Corp
sla_hours: {critical: 4, high: 12, medium: 24, low: 48}
policy_bounds:
  max_auto_refund_usd: 200
  max_supervisor_refund_usd: 100
  return_window_days: 30
  refund_processing_max_days: 10
queues:
  - id: billing
    label: Billing
    description: Billing and payment inquiries for customers.
  - id: billing
    label: Duplicate Billing
    description: Duplicate queue id should fail validation.
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_client_config(bad_yaml)
