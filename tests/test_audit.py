from dataclasses import dataclass

import pytest

from bounded_audit import (
    AuditExample,
    CallableVerifier,
    Claim,
    GroundTruthVerifier,
    SupportLabel,
    VerificationResult,
    audit,
)


@dataclass(frozen=True)
class FixedRanking:
    claim_ids: tuple[str, ...]

    def rank(self, example: AuditExample) -> tuple[str, ...]:
        return self.claim_ids


class ListRanking:
    def rank(self, example: AuditExample) -> list[str]:
        return [claim.id for claim in example.claims]


def _example(
    second_label: SupportLabel = SupportLabel.REFUTED,
) -> AuditExample:
    claims = (
        Claim(id="supported", text="This claim is supported."),
        Claim(id="questionable", text="This claim may be unacceptable."),
    )
    return AuditExample(
        id="example-1",
        claims=claims,
        evidence=(),
        labels={
            "supported": SupportLabel.SUPPORTED,
            "questionable": second_label,
        },
    )


@pytest.mark.parametrize("budget", [0, -1, 3])
def test_audit_rejects_out_of_range_budgets(budget: int) -> None:
    with pytest.raises(ValueError, match="budget"):
        audit(
            example=_example(),
            policy=FixedRanking(("supported", "questionable")),
            budget=budget,
            verifier=GroundTruthVerifier(),
        )


@pytest.mark.parametrize("budget", [True, 1.5, "1"])
def test_audit_rejects_non_integer_budgets(budget: object) -> None:
    with pytest.raises(TypeError, match="budget must be an integer"):
        audit(
            example=_example(),
            policy=FixedRanking(("supported", "questionable")),
            budget=budget,  # type: ignore[arg-type]
            verifier=GroundTruthVerifier(),
        )


def test_audit_selects_the_budget_prefix_and_can_miss_a_bad_claim() -> None:
    result = audit(
        example=_example(),
        policy=FixedRanking(("supported", "questionable")),
        budget=1,
        verifier=GroundTruthVerifier(),
    )

    assert result.selected_claim_ids == ("supported",)
    assert tuple(item.claim_id for item in result.verification_results) == (
        "supported",
    )
    assert result.passed is True
    assert not hasattr(result, "bad_pass")


def test_audit_accepts_a_general_sequence_and_normalizes_it() -> None:
    result = audit(
        example=_example(),
        policy=ListRanking(),
        budget=1,
        verifier=GroundTruthVerifier(),
    )

    assert isinstance(result.ranking, tuple)
    assert result.ranking == ("supported", "questionable")


def test_all_supported_inspected_claims_pass() -> None:
    result = audit(
        example=_example(second_label=SupportLabel.SUPPORTED),
        policy=FixedRanking(("supported", "questionable")),
        budget=2,
        verifier=GroundTruthVerifier(),
    )

    assert result.passed is True


@pytest.mark.parametrize(
    "unacceptable_label",
    [SupportLabel.REFUTED, SupportLabel.INSUFFICIENT],
)
def test_audit_fails_when_an_inspected_claim_is_unacceptable(
    unacceptable_label: SupportLabel,
) -> None:
    result = audit(
        example=_example(second_label=unacceptable_label),
        policy=FixedRanking(("questionable", "supported")),
        budget=1,
        verifier=GroundTruthVerifier(),
    )

    assert result.passed is False
    assert result.verification_results[0].label is unacceptable_label


@pytest.mark.parametrize(
    "ranking",
    [
        ("supported", "supported"),
        ("supported",),
        ("supported", "questionable", "unknown"),
    ],
)
def test_audit_rejects_invalid_policy_rankings(
    ranking: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError, match="policy ranking"):
        audit(
            example=_example(),
            policy=FixedRanking(ranking),
            budget=1,
            verifier=GroundTruthVerifier(),
        )


class WrongClaimVerifier:
    def verify(self, claim: Claim, example: AuditExample) -> VerificationResult:
        return VerificationResult(
            claim_id="different-claim",
            label=SupportLabel.SUPPORTED,
        )


def test_audit_rejects_a_verifier_result_for_the_wrong_claim() -> None:
    with pytest.raises(ValueError, match="must match the selected claims"):
        audit(
            example=_example(),
            policy=FixedRanking(("supported", "questionable")),
            budget=1,
            verifier=WrongClaimVerifier(),
        )


def test_callable_verifier_adapts_a_verification_function() -> None:
    example = _example()
    calls: list[tuple[Claim, AuditExample]] = []

    def verify(claim: Claim, source: AuditExample) -> VerificationResult:
        calls.append((claim, source))
        return VerificationResult(
            claim_id=claim.id,
            label=SupportLabel.INSUFFICIENT,
            score=2.5,
        )

    result = CallableVerifier(verify).verify(example.claims[0], example)

    assert calls == [(example.claims[0], example)]
    assert result == VerificationResult(
        claim_id="supported",
        label=SupportLabel.INSUFFICIENT,
        score=2.5,
    )


def test_callable_verifier_rejects_a_non_callable() -> None:
    with pytest.raises(TypeError, match="verification function must be callable"):
        CallableVerifier(None)  # type: ignore[arg-type]


def test_ground_truth_verifier_rejects_an_unknown_claim() -> None:
    with pytest.raises(ValueError, match="does not belong"):
        GroundTruthVerifier().verify(
            Claim(id="unknown", text="Not in the example"),
            _example(),
        )


def test_ground_truth_verifier_rejects_reused_id_with_different_content() -> None:
    with pytest.raises(ValueError, match="inconsistent with the claim"):
        GroundTruthVerifier().verify(
            Claim(id="supported", text="Different content"),
            _example(),
        )


def test_ground_truth_verifier_accepts_an_equal_claim_value() -> None:
    example = _example()
    reconstructed = Claim(
        id=example.claims[0].id,
        text=example.claims[0].text,
        source_ids=example.claims[0].source_ids,
        metadata=example.claims[0].metadata,
    )

    result = GroundTruthVerifier().verify(reconstructed, example)

    assert result.claim_id == reconstructed.id
    assert result.label is SupportLabel.SUPPORTED


def test_audit_does_not_mutate_the_example() -> None:
    example = _example()
    claims_before = example.claims
    labels_before = dict(example.labels)

    audit(
        example=example,
        policy=FixedRanking(("questionable", "supported")),
        budget=1,
        verifier=GroundTruthVerifier(),
    )

    assert example.claims == claims_before
    assert dict(example.labels) == labels_before
