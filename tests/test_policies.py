import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from bounded_audit import (
    AuditExample,
    Claim,
    EvidenceGapPolicy,
    OraclePolicy,
    RandomPolicy,
    SupportLabel,
)


def _example(example_id: str = "example-1") -> AuditExample:
    claims = tuple(Claim(id=f"c{index}", text=f"Claim {index}") for index in range(8))
    return AuditExample(
        id=example_id,
        claims=claims,
        evidence=(),
        labels={claim.id: SupportLabel.SUPPORTED for claim in claims},
    )


def test_random_ranking_contains_every_claim_once() -> None:
    example = _example()

    ranking = RandomPolicy(seed=42).rank(example)

    assert len(ranking) == len(example.claims)
    assert set(ranking) == {claim.id for claim in example.claims}


def test_random_ranking_is_repeatable_and_does_not_touch_global_rng() -> None:
    example = _example()
    policy = RandomPolicy(seed=42)
    global_state = random.getstate()

    first = policy.rank(example)
    second = policy.rank(example)

    assert first == second
    assert random.getstate() == global_state


def test_random_ranking_is_independent_of_example_call_order() -> None:
    first_example = _example("example-1")
    second_example = _example("example-2")
    policy = RandomPolicy(seed=42)

    first_then_second = (
        policy.rank(first_example),
        policy.rank(second_example),
    )
    second_then_first = (
        policy.rank(second_example),
        policy.rank(first_example),
    )

    assert first_then_second == (
        second_then_first[1],
        second_then_first[0],
    )


def test_random_ranking_is_independent_of_claim_input_order() -> None:
    example = _example()
    reordered = AuditExample(
        id=example.id,
        claims=tuple(reversed(example.claims)),
        evidence=example.evidence,
        labels=example.labels,
        metadata=example.metadata,
    )

    assert RandomPolicy(seed=42).rank(example) == RandomPolicy(seed=42).rank(reordered)


def test_random_ranking_preserves_unchanged_relative_priorities_after_padding() -> None:
    example = _example()
    padding = tuple(
        Claim(id=f"padding-{index}", text=f"Padding {index}") for index in range(5)
    )
    padded = AuditExample(
        id=example.id,
        claims=example.claims + padding,
        evidence=example.evidence,
        labels={
            **example.labels,
            **{claim.id: SupportLabel.SUPPORTED for claim in padding},
        },
    )
    policy = RandomPolicy(seed=42)
    original_ids = {claim.id for claim in example.claims}

    filtered_padded_ranking = tuple(
        claim_id for claim_id in policy.rank(padded) if claim_id in original_ids
    )

    assert filtered_padded_ranking == policy.rank(example)


def test_random_ranking_is_stable_across_hash_seeds() -> None:
    project_root = Path(__file__).parents[1]
    program = """
import json
from bounded_audit import AuditExample, Claim, RandomPolicy, SupportLabel
claims = tuple(Claim(id=f'c{i}', text=f'Claim {i}') for i in range(8))
example = AuditExample(
    id='example-1', claims=claims, evidence=(),
    labels={claim.id: SupportLabel.SUPPORTED for claim in claims},
)
print(json.dumps(RandomPolicy(seed=42).rank(example)))
"""

    outputs = []
    for hash_seed in ("1", "987654"):
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = hash_seed
        environment["PYTHONPATH"] = str(project_root / "src")
        completed = subprocess.run(
            [sys.executable, "-c", program],
            check=True,
            capture_output=True,
            text=True,
            env=environment,
        )
        outputs.append(json.loads(completed.stdout))

    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("seed", [True, 1.5, "42"])
def test_random_policy_requires_an_integer_seed(seed: object) -> None:
    with pytest.raises(TypeError, match="seed must be an integer"):
        RandomPolicy(seed=seed)  # type: ignore[arg-type]


def test_evidence_gap_policy_ranks_high_scores_first_and_ties_stably() -> None:
    claims = (
        Claim(id="missing", text="No score"),
        Claim(id="high-first", text="High", metadata={"evidence_gap": 0.8}),
        Claim(id="low", text="Low", metadata={"evidence_gap": 0.2}),
        Claim(id="high-second", text="High", metadata={"evidence_gap": 0.8}),
    )
    example = AuditExample(
        id="evidence-gap",
        claims=claims,
        evidence=(),
        labels={claim.id: SupportLabel.SUPPORTED for claim in claims},
    )

    ranking = EvidenceGapPolicy().rank(example)

    assert ranking == ("high-first", "high-second", "low", "missing")


@pytest.mark.parametrize("score", [True, "high", float("nan"), float("inf")])
def test_evidence_gap_policy_rejects_invalid_scores(score: object) -> None:
    claim = Claim(id="c1", text="Claim", metadata={"evidence_gap": score})
    example = AuditExample(
        id="invalid-score",
        claims=(claim,),
        evidence=(),
        labels={"c1": SupportLabel.SUPPORTED},
    )

    with pytest.raises((TypeError, ValueError), match="evidence_gap"):
        EvidenceGapPolicy().rank(example)


def test_oracle_policy_stably_ranks_all_unacceptable_claims_first() -> None:
    claims = tuple(Claim(id=f"c{index}", text=f"Claim {index}") for index in range(5))
    labels = (
        SupportLabel.SUPPORTED,
        SupportLabel.INSUFFICIENT,
        SupportLabel.SUPPORTED,
        SupportLabel.REFUTED,
        SupportLabel.SUPPORTED,
    )
    example = AuditExample(
        id="oracle",
        claims=claims,
        evidence=(),
        labels={claim.id: label for claim, label in zip(claims, labels)},
    )

    ranking = OraclePolicy().rank(example)

    assert ranking == ("c1", "c3", "c0", "c2", "c4")
