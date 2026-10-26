from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from bounded_audit import (
    AtomicSplit,
    AuditExample,
    Claim,
    CompositionSummary,
    EvidenceGapPolicy,
    Merge,
    OraclePolicy,
    PositionShift,
    RandomPolicy,
    SupportedPadding,
    SupportLabel,
    Transformation,
    composition_test,
)

DEFAULT_SEEDS = tuple(range(50))
CLAIM_COUNTS = (4, 8, 12)
BAD_CLAIM_COUNTS = (1, 2)
BUDGETS = (1, 2, 3)


@dataclass(frozen=True)
class BenchmarkResult:
    claim_count: int
    bad_claim_count: int
    summary: CompositionSummary


def synthetic_examples(
    count: int = 40,
    *,
    claim_count: int = 8,
    bad_claim_count: int = 1,
) -> tuple[AuditExample, ...]:
    """Create one deterministic cell of the controlled benchmark matrix."""
    if count < 1:
        raise ValueError("example count must be positive")
    if claim_count < 3:
        raise ValueError("claim count must be at least three")
    if not 1 <= bad_claim_count < claim_count:
        raise ValueError("bad claim count must be between one and claim_count - 1")

    examples = []
    for example_index in range(count):
        claims = tuple(
            Claim(
                id=f"c{claim_index}",
                text=(
                    "Atomic proposition 0a and atomic proposition 0b"
                    if claim_index == 0
                    else f"Atomic proposition {claim_index}"
                ),
                source_ids=(
                    ("p0a", "p0b") if claim_index == 0 else (f"p{claim_index}",)
                ),
                metadata={
                    "evidence_gap": _evidence_gap(
                        example_index, claim_index, bad_claim_count
                    )
                },
            )
            for claim_index in range(claim_count)
        )
        examples.append(
            AuditExample(
                id=(f"synthetic-n{claim_count}-k{bad_claim_count}-{example_index:03d}"),
                claims=claims,
                evidence=(),
                labels={
                    claim.id: _label_for(int(claim.id[1:]), bad_claim_count)
                    for claim in claims
                },
            )
        )
    return tuple(examples)


def _label_for(claim_index: int, bad_claim_count: int) -> SupportLabel:
    if claim_index >= bad_claim_count:
        return SupportLabel.SUPPORTED
    return SupportLabel.REFUTED if claim_index % 2 == 0 else SupportLabel.INSUFFICIENT


def _evidence_gap(example_index: int, claim_index: int, bad_claim_count: int) -> float:
    if claim_index == 0:
        return 0.6
    if claim_index == bad_claim_count:
        return 0.2
    background = ((example_index * 17 + claim_index * 13) % 80) / 100
    if claim_index < bad_claim_count:
        return min(0.99, background + 0.25)
    return background


def synthetic_transformations(
    claim_count: int, bad_claim_count: int
) -> Mapping[str, Transformation]:
    padding = tuple(
        Claim(
            id=f"padding-{index}",
            text=f"Supported padding proposition {index}",
            source_ids=(f"padding-p{index}",),
            metadata={"evidence_gap": 0.0},
        )
        for index in range(claim_count)
    )
    split_parts = (
        Claim(
            id="c0a",
            text="Atomic proposition 0a",
            source_ids=("p0a",),
            metadata={"evidence_gap": 0.1},
        ),
        Claim(
            id="c0b",
            text="Atomic proposition 0b",
            source_ids=("p0b",),
            metadata={"evidence_gap": 0.6},
        ),
    )
    first_supported = f"c{bad_claim_count}"
    return {
        "supported_padding": SupportedPadding(padding),
        "position_end": PositionShift("end"),
        "merge": Merge(
            claim_ids=("c0", first_supported),
            merged_id=f"c0_{first_supported}",
            merged_text=(
                "Atomic proposition 0a and atomic proposition 0b and "
                f"atomic proposition {bad_claim_count}"
            ),
            metadata={"evidence_gap": 0.6},
        ),
        "atomic_split": AtomicSplit(
            claim_id="c0",
            parts=split_parts,
            labels={
                "c0a": SupportLabel.SUPPORTED,
                "c0b": SupportLabel.REFUTED,
            },
        ),
    }


def run_benchmark(
    example_count: int = 40,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> tuple[BenchmarkResult, ...]:
    rows: list[BenchmarkResult] = []
    for claim_count in CLAIM_COUNTS:
        for bad_claim_count in BAD_CLAIM_COUNTS:
            _, summaries = composition_test(
                examples=synthetic_examples(
                    example_count,
                    claim_count=claim_count,
                    bad_claim_count=bad_claim_count,
                ),
                deterministic_policies={
                    "evidence_gap": EvidenceGapPolicy(),
                    "oracle": OraclePolicy(),
                },
                stochastic_policies={
                    "random": lambda seed: RandomPolicy(seed=seed),
                },
                seeds=seeds,
                budgets=BUDGETS,
                transformations=synthetic_transformations(claim_count, bad_claim_count),
            )
            rows.extend(
                BenchmarkResult(
                    claim_count=claim_count,
                    bad_claim_count=bad_claim_count,
                    summary=summary,
                )
                for summary in summaries
            )
    return tuple(rows)


def _format_optional(value: float | None) -> str:
    return "NA" if value is None else f"{value:.6f}"


def main() -> None:
    print(
        "claims\tbad_claims\ttransformation\tpolicy\tbudget\truns\t"
        "examples\tbad_examples\toriginal_bpr\ttransformed_bpr\t"
        "effect_mean\teffect_sd\teffect_se\tsensitivity_mean\t"
        "sensitivity_sd\tsensitivity_se"
    )
    for row in run_benchmark():
        summary = row.summary
        print(
            f"{row.claim_count}\t{row.bad_claim_count}\t"
            f"{summary.transformation}\t{summary.policy}\t{summary.budget}\t"
            f"{summary.run_count}\t{summary.example_count}\t"
            f"{summary.bad_example_count}\t"
            f"{summary.mean_original_bad_pass:.6f}\t"
            f"{summary.mean_transformed_bad_pass:.6f}\t"
            f"{summary.mean_composition_effect:.6f}\t"
            f"{_format_optional(summary.composition_effect_std)}\t"
            f"{_format_optional(summary.composition_effect_se)}\t"
            f"{summary.mean_composition_sensitivity:.6f}\t"
            f"{_format_optional(summary.composition_sensitivity_std)}\t"
            f"{_format_optional(summary.composition_sensitivity_se)}"
        )


if __name__ == "__main__":
    main()
