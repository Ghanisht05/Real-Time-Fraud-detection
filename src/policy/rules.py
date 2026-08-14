"""A small declarative rules engine.

Real risk engines are not pure ML.  Deterministic patterns (blocklisted BIN,
impossible travel, velocity ceilings) belong in rules: they are auditable,
instant to change, and do not need a retrain.  Rules here are YAML predicates
over the transaction fields and the *same* feature values the model sees, so a
rule and a model feature can never disagree about what "velocity" means.

Rules may override the model in **both** directions, and every hit is logged
with its rule id.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from core.config import get_settings, load_yaml
from core.schema import DecisionType, RuleHit, Transaction


class RuleAction(str, Enum):
    DECLINE = "DECLINE"
    REVIEW = "REVIEW"
    APPROVE = "APPROVE"  # trusted-path override
    FLAG = "FLAG"  # logged only, never changes the decision

    @property
    def is_decisive(self) -> bool:
        return self is not RuleAction.FLAG

    def to_decision(self) -> DecisionType | None:
        if self is RuleAction.FLAG:
            return None
        return DecisionType(self.value)


Comparator = Callable[[Any, Any], bool]


def _contains(left: Any, right: Any) -> bool:
    return right in left if left is not None else False


OPERATORS: dict[str, Comparator] = {
    "==": lambda left, right: left == right,
    "!=": lambda left, right: left != right,
    "<": lambda left, right: left < right,
    "<=": lambda left, right: left <= right,
    ">": lambda left, right: left > right,
    ">=": lambda left, right: left >= right,
    "in": lambda left, right: left in right,
    "not_in": lambda left, right: left not in right,
    "contains": _contains,
    "startswith": lambda left, right: str(left).startswith(str(right)),
}


def _vector_in(left: Any, right: Any) -> Any:
    return left.isin(list(right))


# Vectorised twins of OPERATORS, so a whole window can be evaluated at once for
# backtests and lift tables.  Same semantics, same YAML.
VECTOR_OPERATORS: dict[str, Comparator] = {
    "==": lambda left, right: left == right,
    "!=": lambda left, right: left != right,
    "<": lambda left, right: left < right,
    "<=": lambda left, right: left <= right,
    ">": lambda left, right: left > right,
    ">=": lambda left, right: left >= right,
    "in": _vector_in,
    "not_in": lambda left, right: ~_vector_in(left, right),
    "contains": lambda left, right: left.astype(str).str.contains(str(right), regex=False),
    "startswith": lambda left, right: left.astype(str).str.startswith(str(right)),
}


class RuleConfigError(ValueError):
    """Raised for a malformed rule; surfaced at load time, not at 500 TPS."""


@dataclass(frozen=True)
class Condition:
    """Either a leaf comparison or a boolean combination of conditions."""

    kind: str  # "leaf" | "all" | "any" | "not"
    source: str | None = None  # "field" | "feature"
    name: str | None = None
    operator: str | None = None
    value: Any = None
    children: tuple[Condition, ...] = ()

    def evaluate(self, context: Mapping[str, Any]) -> bool:
        if self.kind == "all":
            return all(child.evaluate(context) for child in self.children)
        if self.kind == "any":
            return any(child.evaluate(context) for child in self.children)
        if self.kind == "not":
            return not self.children[0].evaluate(context)

        assert self.name is not None and self.operator is not None
        if self.name not in context:
            # A rule that references an unknown field must not silently pass.
            raise RuleConfigError(f"rule references unknown {self.source}: {self.name!r}")
        left = context[self.name]
        if left is None:
            return False
        try:
            return OPERATORS[self.operator](left, self.value)
        except TypeError:
            return False

    def evaluate_frame(self, frame: Any) -> Any:
        """Boolean mask over a whole DataFrame; mirrors :meth:`evaluate`."""
        import numpy as np
        import pandas as pd

        if self.kind == "all":
            mask = pd.Series(True, index=frame.index)
            for child in self.children:
                mask &= child.evaluate_frame(frame)
            return mask
        if self.kind == "any":
            mask = pd.Series(False, index=frame.index)
            for child in self.children:
                mask |= child.evaluate_frame(frame)
            return mask
        if self.kind == "not":
            return ~self.children[0].evaluate_frame(frame)

        assert self.name is not None and self.operator is not None
        if self.name not in frame.columns:
            raise RuleConfigError(f"rule references unknown {self.source}: {self.name!r}")
        column = frame[self.name]
        result = VECTOR_OPERATORS[self.operator](column, self.value)
        return pd.Series(np.asarray(result, dtype=bool), index=frame.index).fillna(False)

    def referenced_names(self) -> set[str]:
        if self.kind == "leaf":
            return {self.name} if self.name else set()
        names: set[str] = set()
        for child in self.children:
            names |= child.referenced_names()
        return names


def parse_condition(node: Mapping[str, Any]) -> Condition:
    if not isinstance(node, Mapping):  # pragma: no cover
        raise RuleConfigError(f"condition must be a mapping, got {node!r}")
    for combinator in ("all", "any"):
        if combinator in node:
            children = tuple(parse_condition(child) for child in node[combinator])
            if not children:
                raise RuleConfigError(f"'{combinator}' needs at least one condition")
            return Condition(kind=combinator, children=children)
    if "not" in node:
        return Condition(kind="not", children=(parse_condition(node["not"]),))

    source = "field" if "field" in node else "feature" if "feature" in node else None
    if source is None:
        raise RuleConfigError(f"leaf condition needs 'field' or 'feature': {dict(node)!r}")
    operator = str(node.get("op", "=="))
    if operator not in OPERATORS:
        raise RuleConfigError(f"unknown operator {operator!r}; known: {sorted(OPERATORS)}")
    return Condition(
        kind="leaf",
        source=source,
        name=str(node[source]),
        operator=operator,
        value=node.get("value"),
    )


@dataclass(frozen=True)
class Rule:
    rule_id: str
    description: str
    action: RuleAction
    condition: Condition
    priority: int = 100
    enabled: bool = True
    tags: tuple[str, ...] = ()

    def matches(self, context: Mapping[str, Any]) -> bool:
        return self.enabled and self.condition.evaluate(context)


class RulesEngine:
    """Loads rules once, evaluates them in priority order."""

    def __init__(self, rules: Sequence[Rule], version: str = "rules_v0") -> None:
        self.rules = sorted(rules, key=lambda rule: (rule.priority, rule.rule_id))
        self.version = version
        duplicate = {rule.rule_id for rule in rules}
        if len(duplicate) != len(rules):
            raise RuleConfigError("duplicate rule ids")

    @classmethod
    def load(cls, path: str | None = None) -> RulesEngine:
        config = load_yaml(path or get_settings().rules_config)
        rules = [
            Rule(
                rule_id=str(entry["id"]),
                description=str(entry.get("description", "")),
                action=RuleAction(str(entry["action"]).upper()),
                condition=parse_condition(entry["when"]),
                priority=int(entry.get("priority", 100)),
                enabled=bool(entry.get("enabled", True)),
                tags=tuple(entry.get("tags", ())),
            )
            for entry in config.get("rules", [])
        ]
        return cls(rules, version=str(config.get("version", "rules_v0")))

    @staticmethod
    def context(txn: Transaction, features: Mapping[str, float]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "txn_id": txn.txn_id,
            "card_id": txn.card_id,
            "card_bin": txn.card_bin,
            "device_id": txn.device_id,
            "ip": txn.ip,
            "email_id": txn.email_id,
            "email_domain": txn.email_domain,
            "merchant_id": txn.merchant_id,
            "mcc": txn.mcc,
            "amount": float(txn.amount),
            "currency": txn.currency,
            "billing_country": txn.billing_country,
            "shipping_country": txn.shipping_country,
            "channel": txn.channel.value,
            "entry_mode": txn.entry_mode.value,
            "hour": txn.event_ts.hour,
        }
        payload.update(features)
        return payload

    def evaluate(self, txn: Transaction, features: Mapping[str, float]) -> list[RuleHit]:
        context = self.context(txn, features)
        return [
            RuleHit(rule_id=rule.rule_id, action=rule.action.value, description=rule.description)
            for rule in self.rules
            if rule.matches(context)
        ]

    def verdict(self, hits: Sequence[RuleHit]) -> tuple[DecisionType | None, str | None]:
        """The highest-priority decisive hit wins; FLAG hits never decide."""
        by_id = {rule.rule_id: rule for rule in self.rules}
        for hit in hits:  # hits arrive in priority order
            rule = by_id[hit.rule_id]
            if rule.action.is_decisive:
                return rule.action.to_decision(), rule.rule_id
        return None, None

    def evaluate_frame(self, frame: Any) -> Any:
        """Per-rule boolean columns plus the resulting rule verdict per row."""
        import pandas as pd

        hits = pd.DataFrame(index=frame.index)
        for rule in self.rules:
            if not rule.enabled:
                continue
            hits[rule.rule_id] = rule.condition.evaluate_frame(frame)

        verdict = pd.Series(None, index=frame.index, dtype=object)
        rule_id = pd.Series(None, index=frame.index, dtype=object)
        for rule in self.rules:  # already in priority order
            if not rule.enabled or not rule.action.is_decisive:
                continue
            target = rule.action.to_decision()
            assert target is not None
            unset = verdict.isna() & hits[rule.rule_id]
            verdict[unset] = target.value
            rule_id[unset] = rule.rule_id
        hits["rule_verdict"] = verdict
        hits["rule_id"] = rule_id
        return hits

    def validate(self, known_features: Sequence[str]) -> list[str]:
        """Referenced names that are neither a transaction field nor a feature."""
        allowed = set(known_features) | {
            "txn_id",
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
            "hour",
        }
        unknown: list[str] = []
        for rule in self.rules:
            unknown.extend(sorted(rule.condition.referenced_names() - allowed))
        return sorted(set(unknown))
