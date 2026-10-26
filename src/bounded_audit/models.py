from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping


class SupportLabel(str, Enum):
    SUPPORTED = "supported"
    REFUTED = "refuted"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class Claim:
    id: str
    text: str
    source_ids: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text("claim id", self.id)
        _require_text("claim text", self.text)
        source_ids_value: object = self.source_ids
        if isinstance(source_ids_value, str):
            raise TypeError("source_ids must be a sequence of strings, not a string")
        source_ids = tuple(self.source_ids)
        _require_unique_ids("source_ids", source_ids, allow_empty=True)
        object.__setattr__(self, "source_ids", source_ids)
        object.__setattr__(self, "metadata", _snapshot(self.metadata))


@dataclass(frozen=True)
class Evidence:
    id: str
    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text("evidence id", self.id)
        _require_text("evidence text", self.text)
        object.__setattr__(self, "metadata", _snapshot(self.metadata))


@dataclass(frozen=True)
class AuditExample:
    id: str
    claims: tuple[Claim, ...]
    evidence: tuple[Evidence, ...]
    labels: Mapping[str, SupportLabel]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text("example id", self.id)
        claims = tuple(self.claims)
        evidence = tuple(self.evidence)
        if not claims:
            raise ValueError("an audit example must contain at least one claim")
        _require_unique_ids("claim ids", tuple(claim.id for claim in claims))
        _require_unique_ids("evidence ids", tuple(item.id for item in evidence))

        labels = dict(self.labels)
        claim_ids = {claim.id for claim in claims}
        label_ids = set(labels)
        if missing := claim_ids - label_ids:
            raise ValueError(f"missing labels for claim ids: {sorted(missing)!r}")
        if unknown := label_ids - claim_ids:
            raise ValueError(f"labels refer to unknown claim ids: {sorted(unknown)!r}")
        for claim_id, label in labels.items():
            if not isinstance(label, SupportLabel):
                raise TypeError(f"label for claim {claim_id!r} must be a SupportLabel")

        object.__setattr__(self, "claims", claims)
        object.__setattr__(self, "evidence", evidence)
        object.__setattr__(self, "labels", MappingProxyType(labels))
        object.__setattr__(self, "metadata", _snapshot(self.metadata))


@dataclass(frozen=True)
class VerificationResult:
    """A verifier's judgment for one claim.

    ``score`` is optional, verifier-defined information. The core audit flow
    neither constrains its range nor uses it to determine the audit outcome.
    """

    claim_id: str
    label: SupportLabel
    score: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text("verified claim id", self.claim_id)
        if not isinstance(self.label, SupportLabel):
            raise TypeError("verification label must be a SupportLabel")
        object.__setattr__(self, "metadata", _snapshot(self.metadata))


@dataclass(frozen=True)
class AuditResult:
    example_id: str
    budget: int
    ranking: tuple[str, ...]
    selected_claim_ids: tuple[str, ...]
    verification_results: tuple[VerificationResult, ...]
    passed: bool

    def __post_init__(self) -> None:
        _require_text("example id", self.example_id)
        object.__setattr__(self, "ranking", tuple(self.ranking))
        object.__setattr__(self, "selected_claim_ids", tuple(self.selected_claim_ids))
        object.__setattr__(
            self, "verification_results", tuple(self.verification_results)
        )


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be empty")


def _require_unique_ids(
    name: str, values: tuple[str, ...], *, allow_empty: bool = False
) -> None:
    if not values and allow_empty:
        return
    for value in values:
        _require_text(name, value)
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must be unique")


def _snapshot(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(mapping, Mapping):
        raise TypeError("metadata must be a mapping")
    return MappingProxyType(dict(mapping))
