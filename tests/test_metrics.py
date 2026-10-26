import pytest

from bounded_audit import (
    AuditExample,
    AuditResult,
    Claim,
    SupportLabel,
    bad_pass_rate,
    detection_at_budget,
)


def _example(example_id: str, label: SupportLabel) -> AuditExample:
    claim = Claim(id="c1", text="A claim")
    return AuditExample(
        id=example_id,
        claims=(claim,),
        evidence=(),
        labels={claim.id: label},
    )


def _result(example_id: str, *, passed: bool, budget: int = 1) -> AuditResult:
    return AuditResult(
        example_id=example_id,
        budget=budget,
        ranking=("c1",),
        selected_claim_ids=("c1",),
        verification_results=(),
        passed=passed,
    )


def test_metrics_use_only_bad_examples_in_the_denominator() -> None:
    examples = (
        _example("good", SupportLabel.SUPPORTED),
        _example("bad-pass", SupportLabel.REFUTED),
        _example("detected", SupportLabel.INSUFFICIENT),
    )
    results = (
        _result("good", passed=True),
        _result("bad-pass", passed=True),
        _result("detected", passed=False),
    )

    assert bad_pass_rate(examples, results) == 0.5
    assert detection_at_budget(examples, results) == 0.5


def test_metrics_are_computed_directly_for_hand_checked_outcomes() -> None:
    examples = (
        _example("bad-1", SupportLabel.REFUTED),
        _example("bad-2", SupportLabel.REFUTED),
        _example("bad-3", SupportLabel.REFUTED),
    )
    results = (
        _result("bad-1", passed=True),
        _result("bad-2", passed=True),
        _result("bad-3", passed=False),
    )

    assert bad_pass_rate(examples, results) == pytest.approx(2 / 3)
    assert detection_at_budget(examples, results) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("examples", "results", "message"),
    [
        ((), (), "at least one audit result"),
        (
            (_example("good", SupportLabel.SUPPORTED),),
            (_result("good", passed=True),),
            "no bad examples",
        ),
        (
            (_example("bad", SupportLabel.REFUTED),),
            (),
            "same length",
        ),
        (
            (_example("bad", SupportLabel.REFUTED),),
            (_result("other", passed=True),),
            "aligned by example id",
        ),
        (
            (
                _example("bad-1", SupportLabel.REFUTED),
                _example("bad-2", SupportLabel.REFUTED),
            ),
            (
                _result("bad-1", passed=True, budget=1),
                _result("bad-2", passed=True, budget=2),
            ),
            "one audit budget",
        ),
    ],
)
def test_metrics_reject_undefined_or_misaligned_inputs(
    examples: tuple[AuditExample, ...],
    results: tuple[AuditResult, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        bad_pass_rate(examples, results)
