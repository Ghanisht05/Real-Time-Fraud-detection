"""Canonical transaction / decision schema.

Every data source (synthetic simulator, IEEE-CIS adapter, replayed parquet) is
normalised into :class:`Transaction` before it touches feature code.  Having one
schema is what makes a single feature-definition code path possible.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Columns of the canonical transaction table, in on-disk (parquet) order.
TRANSACTION_COLUMNS: tuple[str, ...] = (
    "txn_id",
    "event_ts",
    "card_id",
    "card_bin",
    "device_id",
    "ip",
    "email_id",
    "email_domain",
    "merchant_id",
    "mcc",
    "amount",
    "currency",
    "billing_country",
    "shipping_country",
    "channel",
    "entry_mode",
    "lat",
    "lon",
    "is_fraud",
    "fraud_type",
    "label_available_ts",
)

# Entities that participate in the identity graph and in velocity features.
# Note `email_id` (the account) rather than `email_domain` (gmail.com would
# merge half the portfolio into a single component).
ENTITY_KEYS: tuple[str, ...] = ("card_id", "device_id", "ip", "email_id")


class Channel(str, Enum):
    ECOM = "ecom"
    POS = "pos"


class EntryMode(str, Enum):
    CHIP = "chip"
    SWIPE = "swipe"
    ECOM_KEYED = "ecom_keyed"
    TOKEN = "token"


class FraudType(str, Enum):
    """Typologies the simulator can inject.  ``None`` on legitimate traffic."""

    CARD_TESTING = "card_testing"
    ACCOUNT_TAKEOVER = "account_takeover"
    MERCHANT_COLLUSION = "merchant_collusion"
    SLOW_BLEED = "slow_bleed"
    # Not a typology: chargeback abuse by the genuine cardholder.  It carries a
    # fraud label but no transactional signature, so it is irreducible error --
    # which is exactly why it is here.  A model that never sees it looks
    # implausibly good.
    FRIENDLY_FRAUD = "friendly_fraud"


# The four typologies the generator actively injects.
INJECTED_TYPOLOGIES: tuple[FraudType, ...] = (
    FraudType.CARD_TESTING,
    FraudType.ACCOUNT_TAKEOVER,
    FraudType.MERCHANT_COLLUSION,
    FraudType.SLOW_BLEED,
)


class DecisionType(str, Enum):
    APPROVE = "APPROVE"
    REVIEW = "REVIEW"
    DECLINE = "DECLINE"


def _as_utc(value: Any) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime):  # pragma: no cover - pydantic coerces first
        raise TypeError(f"expected datetime, got {type(value)!r}")
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class Transaction(BaseModel):
    """One authorisation request, in canonical form."""

    model_config = ConfigDict(extra="forbid")

    txn_id: str
    event_ts: datetime
    card_id: str
    card_bin: str
    device_id: str
    ip: str
    email_id: str
    email_domain: str
    merchant_id: str
    mcc: str
    amount: float = Field(ge=0.0)
    currency: str = "INR"
    billing_country: str = "IN"
    shipping_country: str = "IN"
    channel: Channel = Channel.ECOM
    entry_mode: EntryMode = EntryMode.ECOM_KEYED
    lat: float = 0.0
    lon: float = 0.0

    # Label fields are absent at serving time.
    is_fraud: int | None = None
    fraud_type: FraudType | None = None
    # When the label actually becomes known to the business (chargeback lag).
    # Point-in-time feature code may only aggregate labels whose
    # ``label_available_ts`` is strictly before the scoring timestamp.
    label_available_ts: datetime | None = None

    @field_validator("event_ts", "label_available_ts", mode="before")
    @classmethod
    def _normalise_ts(cls, value: Any) -> Any:
        if value is None:
            return None
        return _as_utc(value)

    @property
    def event_ts_ms(self) -> int:
        return int(self.event_ts.timestamp() * 1000)

    def entity(self, key: str) -> str:
        """Return the entity id for one of :data:`ENTITY_KEYS`."""
        value = getattr(self, key)
        return str(value)

    def to_row(self) -> dict[str, Any]:
        row = self.model_dump(mode="python")
        row["channel"] = self.channel.value
        row["entry_mode"] = self.entry_mode.value
        row["fraud_type"] = self.fraud_type.value if self.fraud_type else None
        return {column: row[column] for column in TRANSACTION_COLUMNS}


class ReasonCode(BaseModel):
    """Adverse-action style reason attached to a non-approve decision."""

    code: str
    description: str
    feature: str
    contribution: float


class RuleHit(BaseModel):
    rule_id: str
    action: str
    description: str


class StageLatency(BaseModel):
    """Per-stage latency in milliseconds; the sum is `total_ms` minus overhead."""

    feature_fetch_ms: float = 0.0
    inference_ms: float = 0.0
    policy_ms: float = 0.0
    reason_codes_ms: float = 0.0
    logging_ms: float = 0.0
    total_ms: float = 0.0


class Decision(BaseModel):
    """What the service returns for one transaction."""

    txn_id: str
    decision: DecisionType
    risk_score: float
    threshold: float
    amount_band: str
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    rule_hits: list[RuleHit] = Field(default_factory=list)
    policy_version: str = "unknown"
    model_version: str = "unknown"
    # Champion/challenger: the challenger scores in shadow mode and never decides.
    shadow_model_version: str | None = None
    shadow_risk_score: float | None = None
    decided_by: str = "model"  # "model" | "rule:<id>" | "fallback"
    latency: StageLatency = Field(default_factory=StageLatency)

    def summary(self) -> str:
        rules = ",".join(hit.rule_id for hit in self.rule_hits) or "-"
        return (
            f"{self.txn_id} {self.decision.value} score={self.risk_score:.4f} "
            f"band={self.amount_band} rules={rules} by={self.decided_by}"
        )
