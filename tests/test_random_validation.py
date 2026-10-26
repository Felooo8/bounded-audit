import pytest

from benchmarks.random_validation import (
    MONTE_CARLO_TOLERANCE,
    exact_random_bad_pass_probability,
    transformed_counts,
    validate_random_benchmark,
)
from benchmarks.run_synthetic import (
    BAD_CLAIM_COUNTS,
    BUDGETS,
    CLAIM_COUNTS,
)


@pytest.mark.parametrize(
    ("total", "bad", "budget", "expected"),
    [
        (4, 1, 1, 3 / 4),
        (4, 1, 2, 1 / 2),
        (5, 2, 2, 3 / 10),
        (5, 0, 3, 1.0),
        (5, 5, 1, 0.0),
        (4, 1, 4, 0.0),
        (0, 0, 0, 1.0),
        (5, 2, 0, 1.0),
    ],
)
def test_exact_random_bad_pass_probability_hand_checked(
    total: int, bad: int, budget: int, expected: float
) -> None:
    assert exact_random_bad_pass_probability(total, bad, budget) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    ("total", "bad", "budget", "error"),
    [
        (-1, 0, 0, ValueError),
        (4, -1, 1, ValueError),
        (4, 5, 1, ValueError),
        (4, 1, -1, ValueError),
        (4, 1, 5, ValueError),
        (True, 0, 0, TypeError),
        (4, 1.0, 1, TypeError),
    ],
)
def test_exact_random_bad_pass_probability_rejects_invalid_counts(
    total: object, bad: object, budget: object, error: type[Exception]
) -> None:
    with pytest.raises(error):
        exact_random_bad_pass_probability(total, bad, budget)  # type: ignore[arg-type]


def test_position_shift_leaves_theoretical_probability_unchanged() -> None:
    for total in CLAIM_COUNTS:
        for bad in BAD_CLAIM_COUNTS:
            transformed_total, transformed_bad = transformed_counts(
                total, bad, "position_end"
            )
            assert (transformed_total, transformed_bad) == (total, bad)
            for budget in BUDGETS:
                assert exact_random_bad_pass_probability(
                    transformed_total, transformed_bad, budget
                ) == exact_random_bad_pass_probability(total, bad, budget)


def test_transformations_have_expected_count_based_probabilities() -> None:
    total, bad, budget = 8, 1, 2

    assert transformed_counts(total, bad, "supported_padding") == (16, 1)
    assert transformed_counts(total, bad, "merge") == (7, 1)
    assert transformed_counts(total, bad, "atomic_split") == (9, 1)

    original = exact_random_bad_pass_probability(total, bad, budget)
    padded = exact_random_bad_pass_probability(16, 1, budget)
    merged = exact_random_bad_pass_probability(7, 1, budget)
    split = exact_random_bad_pass_probability(9, 1, budget)

    assert original == pytest.approx(3 / 4)
    assert padded == pytest.approx(7 / 8)
    assert merged == pytest.approx(5 / 7)
    assert split == pytest.approx(7 / 9)
    assert padded > split > original > merged


def test_every_random_benchmark_cell_agrees_with_theory_within_tolerance() -> None:
    rows = validate_random_benchmark()

    assert len(rows) == (len(CLAIM_COUNTS) * len(BAD_CLAIM_COUNTS) * 4 * len(BUDGETS))
    assert all(row.run_count == 50 for row in rows)
    assert max(row.original_absolute_error for row in rows) < MONTE_CARLO_TOLERANCE
    assert max(row.transformed_absolute_error for row in rows) < MONTE_CARLO_TOLERANCE
    assert max(row.effect_absolute_error for row in rows) < MONTE_CARLO_TOLERANCE
