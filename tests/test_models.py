from dataclasses import FrozenInstanceError

import pytest

from bounded_audit import (
    AuditExample,
    Claim,
    Evidence,
    SupportLabel,
    VerificationResult,
)


@pytest.mark.parametrize("claim_id", ["", "   "])
def test_claim_rejects_missing_ids(claim_id: str) -> None:
    with pytest.raises(ValueError, match="claim id must not be empty"):
        Claim(id=claim_id, text="A claim")


@pytest.mark.parametrize("evidence_id", ["", "   "])
def test_evidence_rejects_missing_ids(evidence_id: str) -> None:
    with pytest.raises(ValueError, match="evidence id must not be empty"):
        Evidence(id=evidence_id, text="An evidence excerpt")


@pytest.mark.parametrize("example_id", ["", "   "])
def test_example_rejects_missing_ids(example_id: str) -> None:
    claim = Claim(id="c1", text="A claim")

    with pytest.raises(ValueError, match="example id must not be empty"):
        AuditExample(
            id=example_id,
            claims=(claim,),
            evidence=(),
            labels={"c1": SupportLabel.SUPPORTED},
        )


def test_original_claim_may_have_no_provenance() -> None:
    claim = Claim(id="c1", text="The result was reproducible.")

    assert claim.source_ids == ()


@pytest.mark.parametrize(
    "source_ids",
    [
        ("",),
        ("   ",),
        ("p1", "p1"),
    ],
)
def test_claim_rejects_invalid_provenance(
    source_ids: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError):
        Claim(id="c1", text="A claim", source_ids=source_ids)


def test_frozen_models_snapshot_caller_owned_mappings() -> None:
    claim_metadata = {"risk": "low"}
    labels = {"c1": SupportLabel.SUPPORTED}
    claim = Claim(id="c1", text="A claim", metadata=claim_metadata)
    example = AuditExample(
        id="example-1",
        claims=(claim,),
        evidence=(),
        labels=labels,
    )

    claim_metadata["risk"] = "high"
    labels["c1"] = SupportLabel.REFUTED

    assert claim.metadata == {"risk": "low"}
    assert example.labels["c1"] is SupportLabel.SUPPORTED


def test_domain_models_reject_field_reassignment() -> None:
    claim = Claim(id="c1", text="Original text")

    with pytest.raises(FrozenInstanceError):
        claim.text = "Changed text"  # type: ignore[misc]


def test_verification_score_is_optional_and_verifier_defined() -> None:
    result = VerificationResult(
        claim_id="c1",
        label=SupportLabel.SUPPORTED,
        score=-12.5,
    )

    assert result.score == -12.5


def test_example_rejects_duplicate_claim_ids() -> None:
    claims = (
        Claim(id="c1", text="First wording"),
        Claim(id="c1", text="Second wording"),
    )

    with pytest.raises(ValueError, match="claim ids must be unique"):
        AuditExample(
            id="example-1",
            claims=claims,
            evidence=(),
            labels={"c1": SupportLabel.SUPPORTED},
        )


def test_example_rejects_duplicate_evidence_ids() -> None:
    claim = Claim(id="c1", text="A claim")
    evidence = (
        Evidence(id="e1", text="First excerpt"),
        Evidence(id="e1", text="Second excerpt"),
    )

    with pytest.raises(ValueError, match="evidence ids must be unique"):
        AuditExample(
            id="example-1",
            claims=(claim,),
            evidence=evidence,
            labels={"c1": SupportLabel.SUPPORTED},
        )


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        ({}, "missing labels"),
        (
            {
                "c1": SupportLabel.SUPPORTED,
                "unknown": SupportLabel.REFUTED,
            },
            "unknown claim ids",
        ),
    ],
)
def test_example_requires_exact_label_coverage(
    labels: dict[str, SupportLabel], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        AuditExample(
            id="example-1",
            claims=(Claim(id="c1", text="A claim"),),
            evidence=(),
            labels=labels,
        )


def test_example_requires_support_label_values() -> None:
    with pytest.raises(TypeError, match="must be a SupportLabel"):
        AuditExample(
            id="example-1",
            claims=(Claim(id="c1", text="A claim"),),
            evidence=(),
            labels={"c1": "supported"},  # type: ignore[dict-item]
        )
