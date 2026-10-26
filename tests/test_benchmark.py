from benchmarks.run_synthetic import (
    BAD_CLAIM_COUNTS,
    BUDGETS,
    CLAIM_COUNTS,
    run_benchmark,
    synthetic_examples,
)


def test_synthetic_examples_are_deterministic_and_structurally_valid() -> None:
    first = synthetic_examples(5, claim_count=12, bad_claim_count=2)
    second = synthetic_examples(5, claim_count=12, bad_claim_count=2)

    assert first == second
    assert len(first) == 5
    assert all(len(example.claims) == 12 for example in first)
    assert all(
        sum(label.value != "supported" for label in example.labels.values()) == 2
        for example in first
    )


def test_synthetic_benchmark_is_deterministic_and_complete() -> None:
    first = run_benchmark(5, seeds=(10, 20))
    second = run_benchmark(5, seeds=(10, 20))

    assert first == second
    assert len(first) == (
        len(CLAIM_COUNTS) * len(BAD_CLAIM_COUNTS) * 4 * 3 * len(BUDGETS)
    )
    assert {row.claim_count for row in first} == set(CLAIM_COUNTS)
    assert {row.bad_claim_count for row in first} == set(BAD_CLAIM_COUNTS)
    assert {
        row.summary.run_count for row in first if row.summary.policy == "random"
    } == {2}
    assert {
        row.summary.run_count for row in first if row.summary.policy != "random"
    } == {1}
    assert all(
        row.summary.mean_composition_effect == 0.0
        for row in first
        if row.summary.policy == "random"
        and row.summary.transformation == "position_end"
    )
