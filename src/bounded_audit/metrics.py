from __future__ import annotations

from typing import Sequence

from .models import AuditExample, AuditResult, SupportLabel


def bad_pass_rate(
    examples: Sequence[AuditExample],
    results: Sequence[AuditResult],
) -> float:
    """Return the fraction of bad examples whose audit passed."""
    bad_results = _results_for_bad_examples(examples, results)
    return sum(result.passed for result in bad_results) / len(bad_results)


def detection_at_budget(
    examples: Sequence[AuditExample],
    results: Sequence[AuditResult],
) -> float:
    """Return the fraction of bad examples whose audit failed."""
    bad_results = _results_for_bad_examples(examples, results)
    return sum(not result.passed for result in bad_results) / len(bad_results)


def _results_for_bad_examples(
    examples: Sequence[AuditExample],
    results: Sequence[AuditResult],
) -> tuple[AuditResult, ...]:
    if len(examples) != len(results):
        raise ValueError("examples and results must have the same length")
    if not results:
        raise ValueError("metrics require at least one audit result")
    if len({result.budget for result in results}) != 1:
        raise ValueError("metric inputs must contain exactly one audit budget")

    bad_results = []
    for example, result in zip(examples, results):
        if result.example_id != example.id:
            raise ValueError("examples and results must be aligned by example id")
        if any(
            label is not SupportLabel.SUPPORTED for label in example.labels.values()
        ):
            bad_results.append(result)

    if not bad_results:
        raise ValueError("metric is undefined when there are no bad examples")
    return tuple(bad_results)
