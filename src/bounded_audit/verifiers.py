from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from .models import AuditExample, Claim, VerificationResult


class Verifier(Protocol):
    def verify(self, claim: Claim, example: AuditExample) -> VerificationResult: ...


@dataclass(frozen=True)
class CallableVerifier:
    """Adapt a verification function to the Verifier protocol."""

    function: Callable[[Claim, AuditExample], VerificationResult]

    def __post_init__(self) -> None:
        if not callable(self.function):
            raise TypeError("verification function must be callable")

    def verify(self, claim: Claim, example: AuditExample) -> VerificationResult:
        return self.function(claim, example)


class GroundTruthVerifier:
    """Return the benchmark label for a claim belonging to an example.

    Claim IDs locate canonical claims, but ID alone does not establish
    membership: the supplied claim must be structurally equal to the example's
    claim with that ID.
    """

    def verify(self, claim: Claim, example: AuditExample) -> VerificationResult:
        claims_by_id = {candidate.id: candidate for candidate in example.claims}
        if claim.id not in claims_by_id:
            raise ValueError(
                f"claim {claim.id!r} does not belong to example {example.id!r}"
            )
        if claim != claims_by_id[claim.id]:
            raise ValueError(
                f"claim {claim.id!r} is inconsistent with the claim in "
                f"example {example.id!r}"
            )
        return VerificationResult(
            claim_id=claim.id,
            label=example.labels[claim.id],
        )
