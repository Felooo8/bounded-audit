from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from typing import Protocol, Sequence

from .models import AuditExample, Claim, SupportLabel


class AuditPolicy(Protocol):
    def rank(self, example: AuditExample) -> Sequence[str]: ...


@dataclass(frozen=True)
class RandomPolicy:
    seed: int

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")

    def rank(self, example: AuditExample) -> tuple[str, ...]:
        return tuple(
            claim.id
            for claim in sorted(
                example.claims,
                key=lambda claim: (
                    _claim_priority(self.seed, example.id, claim.id),
                    claim.id,
                ),
            )
        )


def _claim_priority(seed: int, example_id: str, claim_id: str) -> bytes:
    material = (
        f"bounded-audit-random-priority-v1\0{seed}\0{example_id}\0{claim_id}"
    ).encode("utf-8")
    return sha256(material).digest()


class EvidenceGapPolicy:
    """Rank explicit synthetic risk scores from highest to lowest.

    A claim's ``metadata["evidence_gap"]`` value must be a finite number. A
    missing value means zero. Ties retain the example's claim order. This is a
    transparent risk-aware benchmark heuristic over supplied metadata, not a
    learned or real-world evidence model and not a claim of optimal inspection.
    """

    def rank(self, example: AuditExample) -> tuple[str, ...]:
        ranked = sorted(
            example.claims,
            key=_evidence_gap,
            reverse=True,
        )
        return tuple(claim.id for claim in ranked)


def _evidence_gap(claim: Claim) -> float:
    value = claim.metadata.get("evidence_gap", 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"claim {claim.id!r} evidence_gap must be a finite number")
    score = float(value)
    if not isfinite(score):
        raise ValueError(f"claim {claim.id!r} evidence_gap must be a finite number")
    return score


class OraclePolicy:
    """Benchmark-only upper bound that reads ground-truth labels."""

    def rank(self, example: AuditExample) -> tuple[str, ...]:
        unacceptable = tuple(
            claim.id
            for claim in example.claims
            if example.labels[claim.id] is not SupportLabel.SUPPORTED
        )
        supported = tuple(
            claim.id
            for claim in example.claims
            if example.labels[claim.id] is SupportLabel.SUPPORTED
        )
        return unacceptable + supported
