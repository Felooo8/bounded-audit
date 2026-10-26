from __future__ import annotations

from typing import Sequence

from .models import AuditExample, AuditResult, SupportLabel, VerificationResult
from .policies import AuditPolicy
from .verifiers import Verifier


def audit(
    example: AuditExample,
    policy: AuditPolicy,
    budget: int,
    verifier: Verifier,
) -> AuditResult:
    """Rank, select, verify, and decide one bounded audit."""
    validate_budget(example, budget)
    ranking = _validated_ranking(example, policy.rank(example))
    selected_claim_ids = select_claim_ids(ranking, budget)
    claims_by_id = {claim.id: claim for claim in example.claims}
    verification_results = tuple(
        verifier.verify(claims_by_id[claim_id], example)
        for claim_id in selected_claim_ids
    )
    _validate_verification_results(selected_claim_ids, verification_results)
    passed = all(
        result.label is SupportLabel.SUPPORTED for result in verification_results
    )
    return AuditResult(
        example_id=example.id,
        budget=budget,
        ranking=ranking,
        selected_claim_ids=selected_claim_ids,
        verification_results=verification_results,
        passed=passed,
    )


def validate_budget(example: AuditExample, budget: int) -> None:
    if isinstance(budget, bool) or not isinstance(budget, int):
        raise TypeError("budget must be an integer")
    if budget < 1:
        raise ValueError("budget must be at least 1")
    claim_count = len(example.claims)
    if budget > claim_count:
        raise ValueError(f"budget {budget} exceeds the example's {claim_count} claims")


def select_claim_ids(ranking: tuple[str, ...], budget: int) -> tuple[str, ...]:
    return ranking[:budget]


def _validated_ranking(
    example: AuditExample, ranking: Sequence[str]
) -> tuple[str, ...]:
    ranking = tuple(ranking)
    if any(not isinstance(claim_id, str) for claim_id in ranking):
        raise TypeError("policy rankings must contain claim ID strings")
    if len(set(ranking)) != len(ranking):
        raise ValueError("policy ranking contains duplicate claim ids")

    expected = {claim.id for claim in example.claims}
    ranked = set(ranking)
    if missing := expected - ranked:
        raise ValueError(f"policy ranking is missing claim ids: {sorted(missing)!r}")
    if unknown := ranked - expected:
        raise ValueError(
            f"policy ranking contains unknown claim ids: {sorted(unknown)!r}"
        )
    return ranking


def _validate_verification_results(
    selected_claim_ids: tuple[str, ...],
    verification_results: tuple[VerificationResult, ...],
) -> None:
    result_ids = tuple(result.claim_id for result in verification_results)
    if result_ids != selected_claim_ids:
        raise ValueError(
            "verifier result claim ids must match the selected claims in order"
        )
