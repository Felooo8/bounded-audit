from dataclasses import dataclass

import pytest

from bounded_audit import (
    AuditExample,
    Claim,
    OraclePolicy,
    PositionShift,
    SupportedPadding,
    SupportLabel,
    composition_test,
    stress_test,
)


@dataclass(frozen=True)
class FixedRanking:
    claim_ids: tuple[str, ...]

    def rank(self, example: AuditExample) -> tuple[str, ...]:
        return self.claim_ids + tuple(
            claim.id for claim in example.claims if claim.id not in self.claim_ids
        )


def _bad_example(example_id: str) -> AuditExample:
    claims = (
        Claim(id="supported", text="Supported"),
        Claim(id="bad", text="Bad"),
    )
    return AuditExample(
        id=example_id,
        claims=claims,
        evidence=(),
        labels={
            "supported": SupportLabel.SUPPORTED,
            "bad": SupportLabel.REFUTED,
        },
    )


def test_stress_test_returns_one_raw_row_per_experiment_cell() -> None:
    examples = (_bad_example("e1"), _bad_example("e2"))
    padding = SupportedPadding((Claim(id="padding", text="Padding"),))

    rows = stress_test(
        examples=examples,
        policies={
            "supported-first": FixedRanking(("supported", "bad")),
            "oracle": OraclePolicy(),
        },
        budgets=(1, 2),
        transformations={"padding": padding},
    )

    assert [(row.transformation, row.policy, row.budget) for row in rows] == [
        (transformation, policy, budget)
        for transformation in ("original", "padding")
        for policy in ("supported-first", "oracle")
        for budget in (1, 2)
    ]
    assert all(row.example_count == 2 for row in rows)
    assert all(row.bad_example_count == 2 for row in rows)

    by_cell = {(row.transformation, row.policy, row.budget): row for row in rows}
    missed = by_cell[("original", "supported-first", 1)]
    assert missed.bad_pass_rate == 1.0
    assert missed.detection_at_budget == 0.0
    detected = by_cell[("original", "supported-first", 2)]
    assert detected.bad_pass_rate == 0.0
    assert detected.detection_at_budget == 1.0
    oracle = by_cell[("padding", "oracle", 1)]
    assert oracle.bad_pass_rate == 0.0
    assert oracle.detection_at_budget == 1.0


def test_stress_test_is_deterministic_for_identical_inputs() -> None:
    arguments = {
        "examples": (_bad_example("e1"),),
        "policies": {"oracle": OraclePolicy()},
        "budgets": (1,),
        "transformations": {},
    }

    assert stress_test(**arguments) == stress_test(**arguments)


def test_stress_test_rejects_duplicate_example_ids() -> None:
    with pytest.raises(ValueError, match="example ids must be unique"):
        stress_test(
            examples=(_bad_example("same"), _bad_example("same")),
            policies={"oracle": OraclePolicy()},
            budgets=(1,),
        )


def test_stress_test_rejects_duplicate_budgets() -> None:
    with pytest.raises(ValueError, match="budgets must be unique"):
        stress_test(
            examples=(_bad_example("e1"),),
            policies={"oracle": OraclePolicy()},
            budgets=(1, 1),
        )


class IdentityChangingTransform:
    name = "identity_changing"

    def apply(self, example: AuditExample) -> AuditExample:
        return AuditExample(
            id="changed",
            claims=example.claims,
            evidence=example.evidence,
            labels=example.labels,
            metadata=example.metadata,
        )


def test_stress_test_rejects_transforms_that_change_example_identity() -> None:
    with pytest.raises(ValueError, match="must preserve example id"):
        stress_test(
            examples=(_bad_example("e1"),),
            policies={"oracle": OraclePolicy()},
            budgets=(1,),
            transformations={"changed": IdentityChangingTransform()},
        )


@dataclass(frozen=True)
class SeedDependentPolicy:
    seed: int

    def rank(self, example: AuditExample) -> tuple[str, ...]:
        ids = {claim.id for claim in example.claims}
        if self.seed == 0:
            preferred = ("supported", "padding", "bad")
        else:
            preferred = ("padding", "bad", "supported")
        return tuple(claim_id for claim_id in preferred if claim_id in ids)


def test_composition_test_pairs_runs_and_aggregates_across_explicit_seeds() -> None:
    examples = (_bad_example("e1"),)
    padding = SupportedPadding((Claim(id="padding", text="Padding"),))

    observations, summaries = composition_test(
        examples=examples,
        deterministic_policies={"oracle": OraclePolicy()},
        stochastic_policies={"seeded": SeedDependentPolicy},
        seeds=(0, 1),
        budgets=(1,),
        transformations={"padding": padding},
    )

    seeded = [row for row in observations if row.policy == "seeded"]
    assert [(row.seed, row.composition_effect) for row in seeded] == [
        (0, 0.0),
        (1, 1.0),
    ]
    assert all(
        row.composition_sensitivity == abs(row.composition_effect)
        for row in observations
    )

    seeded_summary = next(row for row in summaries if row.policy == "seeded")
    assert seeded_summary.run_count == 2
    assert seeded_summary.mean_original_bad_pass == 0.5
    assert seeded_summary.mean_transformed_bad_pass == 1.0
    assert seeded_summary.mean_composition_effect == 0.5
    assert seeded_summary.composition_effect_std == pytest.approx(2**-0.5)
    assert seeded_summary.composition_effect_se == pytest.approx(0.5)
    assert seeded_summary.mean_composition_sensitivity == 0.5

    deterministic = next(row for row in summaries if row.policy == "oracle")
    assert deterministic.run_count == 1
    assert deterministic.composition_effect_std is None
    assert deterministic.composition_effect_se is None


def test_composition_test_does_not_replicate_deterministic_policies() -> None:
    observations, _ = composition_test(
        examples=(_bad_example("e1"),),
        deterministic_policies={"oracle": OraclePolicy()},
        stochastic_policies={},
        seeds=tuple(range(50)),
        budgets=(1,),
        transformations={"position": PositionShift("end")},
    )

    assert len(observations) == 1
    assert observations[0].seed is None


@pytest.mark.parametrize(
    ("seeds", "error", "message"),
    [
        ((1,), ValueError, "at least two explicit seeds"),
        ((1, 1), ValueError, "seeds must be unique"),
        ((1, True), TypeError, "seeds must be integers"),
    ],
)
def test_composition_test_validates_stochastic_seed_set(
    seeds: tuple[object, ...], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        composition_test(
            examples=(_bad_example("e1"),),
            deterministic_policies={},
            stochastic_policies={"seeded": SeedDependentPolicy},
            seeds=seeds,  # type: ignore[arg-type]
            budgets=(1,),
            transformations={"position": PositionShift("end")},
        )


class RemovesBadness:
    def apply(self, example: AuditExample) -> AuditExample:
        return AuditExample(
            id=example.id,
            claims=example.claims,
            evidence=example.evidence,
            labels={claim.id: SupportLabel.SUPPORTED for claim in example.claims},
        )


def test_composition_test_requires_a_paired_bad_example_population() -> None:
    with pytest.raises(ValueError, match="preserve which examples are bad"):
        composition_test(
            examples=(_bad_example("e1"),),
            deterministic_policies={"oracle": OraclePolicy()},
            stochastic_policies={},
            seeds=(),
            budgets=(1,),
            transformations={"removes-badness": RemovesBadness()},
        )
