"""Client taxonomy and policy configuration loader.

Each client is onboarded purely via a YAML taxonomy file (and optional companion
Markdown policy file) under configs/clients/ with zero code changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class QueueDef(BaseModel):
    """Definition of one routing queue in a client's taxonomy."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=2, max_length=64)
    label: str = Field(..., min_length=2, max_length=120)
    description: str = Field(..., min_length=10, max_length=500)
    keywords: list[str] = Field(default_factory=list)


class SLARules(BaseModel):
    """Target first-response SLA hours by priority level."""

    model_config = ConfigDict(extra="forbid")

    critical: int = Field(..., ge=1, le=72)
    high: int = Field(..., ge=1, le=168)
    medium: int = Field(..., ge=1, le=336)
    low: int = Field(..., ge=1, le=720)


class PolicyBounds(BaseModel):
    """Deterministic numeric and promise boundaries checked in Python code."""

    model_config = ConfigDict(extra="forbid")

    currency: str = Field(default="USD", min_length=3, max_length=6)
    max_auto_refund_usd: float = Field(..., ge=0.0)
    max_supervisor_refund_usd: float = Field(..., ge=0.0)
    return_window_days: int = Field(..., ge=1, le=365)
    refund_processing_max_days: int = Field(..., ge=1, le=90)
    forbidden_promises: list[str] = Field(default_factory=list)

    @field_validator("max_supervisor_refund_usd")
    @classmethod
    def supervisor_cap_gte_auto_cap(cls, value: float, info: Any) -> float:
        auto_cap = info.data.get("max_auto_refund_usd")
        if auto_cap is not None and value < auto_cap:
            raise ValueError("max_supervisor_refund_usd must be >= max_auto_refund_usd")
        return value


class ClientConfig(BaseModel):
    """Validated per-client taxonomy, SLA, threshold, and policy configuration."""

    model_config = ConfigDict(extra="forbid")

    client_id: str = Field(..., min_length=2, max_length=64)
    display_name: str = Field(..., min_length=2, max_length=120)
    taxonomy_version: str = Field(default="v1")
    confidence_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    draft_check_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    policy_file: str | None = Field(default=None)
    policy_text: str = Field(default="")
    priority_levels: list[str] = Field(
        default_factory=lambda: ["low", "medium", "high", "critical"]
    )
    priority_instructions: str = Field(
        default=(
            "How urgent is this customer complaint? "
            "Critical = active outage, security breach, or major financial loss; "
            "High = billing error, broken core feature, or repeated unresolved failure; "
            "Medium = standard issue with workaround; Low = general question or minor request."
        )
    )
    escalation_instructions: str = Field(
        default=(
            "The customer is threatening legal action, regulatory escalation, "
            "account cancellation, or reporting a security breach."
        )
    )
    sla_hours: SLARules
    policy_bounds: PolicyBounds
    queues: list[QueueDef] = Field(..., min_length=2, max_length=50)

    @field_validator("queues")
    @classmethod
    def unique_queue_ids(cls, queues: list[QueueDef]) -> list[QueueDef]:
        seen: set[str] = set()
        for q in queues:
            if q.id in seen:
                raise ValueError(f"Duplicate queue id in taxonomy: {q.id}")
            seen.add(q.id)
        return queues

    @property
    def queue_ids(self) -> list[str]:
        return [q.id for q in self.queues]

    def to_jev_routing_questions(self) -> dict[str, dict[str, Any]]:
        """Build a batched Jev Decisions API question map directly from YAML config."""
        criteria = {q.id: q.description for q in self.queues}
        return {
            "queue": {
                "type": "choice",
                "instructions": (
                    f"Which support queue at {self.display_name} should handle this complaint?"
                ),
                "criteria": criteria,
            },
            "priority": {
                "type": "score",
                "instructions": self.priority_instructions,
                "criteria": [lvl.capitalize() for lvl in self.priority_levels],
            },
            "escalate": {
                "type": "noul",
                "instructions": self.escalation_instructions,
            },
        }

    def to_jev_draft_check_questions(self) -> dict[str, dict[str, Any]]:
        """Build the 4 batched Jev noul questions for independent draft verification."""
        return {
            "addresses_issue": {
                "type": "noul",
                "instructions": (
                    "The `draft_reply` directly addresses the customer's actual complaint "
                    "described in `complaint`."
                ),
            },
            "policy_compliant": {
                "type": "noul",
                "instructions": (
                    "The `draft_reply` offers only actions, refunds, and timelines permitted "
                    "by `policy`."
                ),
            },
            "asks_missing_info": {
                "type": "noul",
                "instructions": (
                    "Whenever key details (such as order/invoice ID, account email, or error "
                    "details) are missing from `complaint`, `draft_reply` asks for them clearly, "
                    "or no extra details are needed to proceed."
                ),
            },
            "appropriate_tone": {
                "type": "noul",
                "instructions": (
                    "The `draft_reply` uses a polite, empathetic, professional support tone "
                    "without blaming or dismissing the customer."
                ),
            },
        }


class TaxonomyRegistry:
    """Loads and caches validated ClientConfig instances from disk."""

    def __init__(self, configs_dir: Path) -> None:
        self.configs_dir = Path(configs_dir)
        self._clients: dict[str, ClientConfig] = {}
        self.reload()

    def reload(self) -> None:
        """Load every *.yaml client config in configs_dir."""
        self._clients.clear()
        if not self.configs_dir.exists():
            return
        for yaml_path in sorted(self.configs_dir.glob("*.yaml")):
            cfg = load_client_config(yaml_path)
            self._clients[cfg.client_id] = cfg

    def get(self, client_id: str) -> ClientConfig:
        if client_id not in self._clients:
            raise KeyError(f"Unknown client_id '{client_id}'. Loaded: {sorted(self._clients)}")
        return self._clients[client_id]

    def list_ids(self) -> list[str]:
        return sorted(self._clients)

    def all(self) -> list[ClientConfig]:
        return [self._clients[cid] for cid in self.list_ids()]


def load_client_config(yaml_path: Path) -> ClientConfig:
    """Parse and validate a single client YAML file and optional companion policy doc."""
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Client config {yaml_path} must be a YAML mapping")
    cfg = ClientConfig.model_validate(raw)
    if cfg.policy_file:
        policy_path = (yaml_path.parent / cfg.policy_file).resolve()
        if not policy_path.exists():
            raise FileNotFoundError(
                f"Policy file '{cfg.policy_file}' referenced by {yaml_path.name} not found"
            )
        cfg.policy_text = policy_path.read_text(encoding="utf-8").strip()
    return cfg
