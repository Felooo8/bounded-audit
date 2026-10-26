from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Sequence

from bounded_audit import SupportLabel

from .run_synthetic import (
    BenchmarkResult,
    run_benchmark,
    synthetic_examples,
    synthetic_transformations,
)

MONTE_CARLO_TOLERANCE = 0.04


@dataclass(frozen=True)
class RandomValidationResult:
    claim_count: int
    bad_claim_count: int
    transformation: str
    budget: int
    run_count: int
    transformed_claim_count: int
    transformed_bad_claim_count: int
    empirical_original_bpr: float
    theoretical_original_bpr: float
    original_absolute_error: float
    empirical_transformed_bpr: float
    theoretical_transformed_bpr: float
    transformed_absolute_error: float
    empirical_effect: float
    theoretical_effect: float
    effect_absolute_error: float


def exact_random_bad_pass_probability(
    total_claims: int,
    bad_claims: int,
    budget: int,
) -> float:
    """Return the chance that uniform inspection selects no bad claims.

    This benchmark-only oracle models sampling ``budget`` distinct claims
    without replacement from ``total_claims`` claims, of which ``bad_claims``
    are unacceptable.
    """
    for name, value in (
        ("total_claims", total_claims),
        ("bad_claims", bad_claims),
        ("budget", budget),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    if total_claims < 0:
        raise ValueError("total_claims must be non-negative")
    if not 0 <= bad_claims <= total_claims:
        raise ValueError("bad_claims must be between zero and total_claims")
    if not 0 <= budget <= total_claims:
        raise ValueError("budget must be between zero and total_claims")

    acceptable_claims = total_claims - bad_claims
    if budget > acceptable_claims:
        return 0.0
    return comb(acceptable_claims, budget) / comb(total_claims, budget)


def transformed_counts(
    claim_count: int,
    bad_claim_count: int,
    transformation: str,
) -> tuple[int, int]:
    """Apply a synthetic transformation and return its actual claim counts."""
    example = synthetic_examples(
        1,
        claim_count=claim_count,
        bad_claim_count=bad_claim_count,
    )[0]
    transformations = synthetic_transformations(claim_count, bad_claim_count)
    if transformation not in transformations:
        raise ValueError(f"unknown synthetic transformation {transformation!r}")
    transformed = transformations[transformation].apply(example)
    transformed_bad_claims = sum(
        label is not SupportLabel.SUPPORTED for label in transformed.labels.values()
    )
    return len(transformed.claims), transformed_bad_claims


def validate_random_benchmark(
    benchmark_rows: Sequence[BenchmarkResult] | None = None,
) -> tuple[RandomValidationResult, ...]:
    """Compare every RandomPolicy benchmark cell with its exact expectation."""
    rows = run_benchmark() if benchmark_rows is None else tuple(benchmark_rows)
    random_rows = tuple(row for row in rows if row.summary.policy == "random")
    if not random_rows:
        raise ValueError("benchmark results contain no RandomPolicy rows")

    validation = []
    for row in random_rows:
        summary = row.summary
        transformed_claim_count, transformed_bad_claim_count = transformed_counts(
            row.claim_count,
            row.bad_claim_count,
            summary.transformation,
        )
        theoretical_original = exact_random_bad_pass_probability(
            row.claim_count,
            row.bad_claim_count,
            summary.budget,
        )
        theoretical_transformed = exact_random_bad_pass_probability(
            transformed_claim_count,
            transformed_bad_claim_count,
            summary.budget,
        )
        theoretical_effect = theoretical_transformed - theoretical_original
        validation.append(
            RandomValidationResult(
                claim_count=row.claim_count,
                bad_claim_count=row.bad_claim_count,
                transformation=summary.transformation,
                budget=summary.budget,
                run_count=summary.run_count,
                transformed_claim_count=transformed_claim_count,
                transformed_bad_claim_count=transformed_bad_claim_count,
                empirical_original_bpr=summary.mean_original_bad_pass,
                theoretical_original_bpr=theoretical_original,
                original_absolute_error=abs(
                    summary.mean_original_bad_pass - theoretical_original
                ),
                empirical_transformed_bpr=summary.mean_transformed_bad_pass,
                theoretical_transformed_bpr=theoretical_transformed,
                transformed_absolute_error=abs(
                    summary.mean_transformed_bad_pass - theoretical_transformed
                ),
                empirical_effect=summary.mean_composition_effect,
                theoretical_effect=theoretical_effect,
                effect_absolute_error=abs(
                    summary.mean_composition_effect - theoretical_effect
                ),
            )
        )
    return tuple(validation)


def main() -> None:
    print(
        "claims\tbad_claims\ttransformation\tbudget\truns\t"
        "transformed_claims\ttransformed_bad_claims\t"
        "empirical_original_bpr\ttheoretical_original_bpr\t"
        "original_absolute_error\tempirical_transformed_bpr\t"
        "theoretical_transformed_bpr\ttransformed_absolute_error\t"
        "empirical_effect\ttheoretical_effect\teffect_absolute_error"
    )
    for row in validate_random_benchmark():
        print(
            f"{row.claim_count}\t{row.bad_claim_count}\t"
            f"{row.transformation}\t{row.budget}\t{row.run_count}\t"
            f"{row.transformed_claim_count}\t"
            f"{row.transformed_bad_claim_count}\t"
            f"{row.empirical_original_bpr:.6f}\t"
            f"{row.theoretical_original_bpr:.6f}\t"
            f"{row.original_absolute_error:.6f}\t"
            f"{row.empirical_transformed_bpr:.6f}\t"
            f"{row.theoretical_transformed_bpr:.6f}\t"
            f"{row.transformed_absolute_error:.6f}\t"
            f"{row.empirical_effect:.6f}\t"
            f"{row.theoretical_effect:.6f}\t"
            f"{row.effect_absolute_error:.6f}"
        )


if __name__ == "__main__":
    main()
