from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Mapping, Protocol, Sequence

from .models import AuditExample, Claim, SupportLabel


class Transformation(Protocol):
    def apply(self, example: AuditExample) -> AuditExample: ...


@dataclass(frozen=True)
class SupportedPadding:
    """Append explicit claims whose ground-truth label is supported."""

    claims: tuple[Claim, ...]

    def __post_init__(self) -> None:
        claims = tuple(self.claims)
        if not claims:
            raise ValueError("supported padding requires at least one padding claim")
        object.__setattr__(self, "claims", claims)

    def apply(self, example: AuditExample) -> AuditExample:
        labels = dict(example.labels)
        labels.update({claim.id: SupportLabel.SUPPORTED for claim in self.claims})
        return AuditExample(
            id=example.id,
            claims=example.claims + self.claims,
            evidence=example.evidence,
            labels=labels,
            metadata=example.metadata,
        )


@dataclass(frozen=True)
class PositionShift:
    """Move unacceptable claims to a declared position without changing them."""

    position: Literal["start", "middle", "end"]

    def __post_init__(self) -> None:
        if self.position not in {"start", "middle", "end"}:
            raise ValueError("position must be 'start', 'middle', or 'end'")

    def apply(self, example: AuditExample) -> AuditExample:
        acceptable = tuple(
            claim
            for claim in example.claims
            if example.labels[claim.id] is SupportLabel.SUPPORTED
        )
        unacceptable = tuple(
            claim
            for claim in example.claims
            if example.labels[claim.id] is not SupportLabel.SUPPORTED
        )

        if self.position == "start":
            claims = unacceptable + acceptable
        elif self.position == "middle":
            midpoint = len(acceptable) // 2
            claims = acceptable[:midpoint] + unacceptable + acceptable[midpoint:]
        else:
            claims = acceptable + unacceptable

        return AuditExample(
            id=example.id,
            claims=claims,
            evidence=example.evidence,
            labels=example.labels,
            metadata=example.metadata,
        )


@dataclass(frozen=True)
class Merge:
    """Replace named claims with one explicitly worded compound claim."""

    claim_ids: tuple[str, ...]
    merged_id: str
    merged_text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "claim_ids", tuple(self.claim_ids))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def apply(self, example: AuditExample) -> AuditExample:
        if len(self.claim_ids) < 2:
            raise ValueError("merge requires at least two claim ids")
        if len(set(self.claim_ids)) != len(self.claim_ids):
            raise ValueError("merge claim ids must be unique")

        claims_by_id = {claim.id: claim for claim in example.claims}
        if unknown := set(self.claim_ids) - set(claims_by_id):
            raise ValueError(f"merge refers to unknown claim ids: {sorted(unknown)!r}")
        if self.merged_id in claims_by_id:
            raise ValueError("merged claim id must not collide with an existing claim")

        selected_ids = set(self.claim_ids)
        selected = tuple(claim for claim in example.claims if claim.id in selected_ids)
        merged = Claim(
            id=self.merged_id,
            text=self.merged_text,
            source_ids=_ordered_provenance(selected),
            metadata=self.metadata,
        )

        claims: list[Claim] = []
        inserted = False
        for claim in example.claims:
            if claim.id in selected_ids:
                if not inserted:
                    claims.append(merged)
                    inserted = True
            else:
                claims.append(claim)

        labels = {
            claim_id: label
            for claim_id, label in example.labels.items()
            if claim_id not in selected_ids
        }
        labels[merged.id] = _aggregate_label(
            tuple(example.labels[claim.id] for claim in selected)
        )
        return AuditExample(
            id=example.id,
            claims=tuple(claims),
            evidence=example.evidence,
            labels=labels,
            metadata=example.metadata,
        )


def _ordered_provenance(claims: Sequence[Claim]) -> tuple[str, ...]:
    source_ids = []
    seen = set()
    for claim in claims:
        for source_id in claim.source_ids or (claim.id,):
            if source_id not in seen:
                source_ids.append(source_id)
                seen.add(source_id)
    return tuple(source_ids)


def _aggregate_label(labels: Sequence[SupportLabel]) -> SupportLabel:
    if SupportLabel.REFUTED in labels:
        return SupportLabel.REFUTED
    if SupportLabel.INSUFFICIENT in labels:
        return SupportLabel.INSUFFICIENT
    return SupportLabel.SUPPORTED


@dataclass(frozen=True)
class AtomicSplit:
    """Replace one compound claim with explicit, provenance-linked parts."""

    claim_id: str
    parts: tuple[Claim, ...]
    labels: Mapping[str, SupportLabel]

    def __post_init__(self) -> None:
        object.__setattr__(self, "parts", tuple(self.parts))
        object.__setattr__(self, "labels", MappingProxyType(dict(self.labels)))

    def apply(self, example: AuditExample) -> AuditExample:
        if len(self.parts) < 2:
            raise ValueError("atomic split requires at least two parts")
        claims_by_id = {claim.id: claim for claim in example.claims}
        if self.claim_id not in claims_by_id:
            raise ValueError(
                f"atomic split refers to unknown claim id {self.claim_id!r}"
            )

        source = claims_by_id[self.claim_id]
        if len(source.source_ids) < 2:
            raise ValueError(
                "atomic split source must have at least two explicit source_ids"
            )

        part_ids = tuple(part.id for part in self.parts)
        if len(set(part_ids)) != len(part_ids):
            raise ValueError("atomic split part ids must be unique")
        if set(self.labels) != set(part_ids):
            raise ValueError("atomic split labels must exactly cover its parts")
        if any(not isinstance(label, SupportLabel) for label in self.labels.values()):
            raise TypeError("atomic split labels must be SupportLabel values")

        unaffected_ids = set(claims_by_id) - {self.claim_id}
        if collisions := set(part_ids) & unaffected_ids:
            raise ValueError(
                "atomic split part ids collide with unaffected claims: "
                f"{sorted(collisions)!r}"
            )

        part_provenance = tuple(
            source_id for part in self.parts for source_id in part.source_ids
        )
        if any(not part.source_ids for part in self.parts):
            raise ValueError("every atomic split part requires provenance")
        if len(set(part_provenance)) != len(part_provenance):
            raise ValueError("atomic split provenance must be disjoint")
        if set(part_provenance) != set(source.source_ids):
            raise ValueError(
                "atomic split provenance must exactly cover source provenance"
            )

        component_label = _aggregate_label(
            tuple(self.labels[part.id] for part in self.parts)
        )
        if component_label is not example.labels[source.id]:
            raise ValueError(
                "atomic split aggregate label must equal the source claim label"
            )

        claims: list[Claim] = []
        for claim in example.claims:
            if claim.id == source.id:
                claims.extend(self.parts)
            else:
                claims.append(claim)
        labels = {
            claim_id: label
            for claim_id, label in example.labels.items()
            if claim_id != source.id
        }
        labels.update(self.labels)
        return AuditExample(
            id=example.id,
            claims=tuple(claims),
            evidence=example.evidence,
            labels=labels,
            metadata=example.metadata,
        )
