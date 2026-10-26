from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from statistics import stdev
from typing import Callable, Mapping, Sequence

from .audit import audit
from .metrics import bad_pass_rate, detection_at_budget
from .models import AuditExample, SupportLabel
from .policies import AuditPolicy
from .transforms import Transformation
from .verifiers import GroundTruthVerifier, Verifier


@dataclass(frozen=True)
class StressResult:
    transformation: str
    policy: str
    budget: int
    example_count: int
    bad_example_count: int
    bad_pass_rate: float
    detection_at_budget: float


@dataclass(frozen=True)
class CompositionResult:
    """One paired original/transformed composition observation."""

    transformation: str
    policy: str
    budget: int
    seed: int | None
    example_count: int
    bad_example_count: int
    original_bad_pass: float
    transformed_bad_pass: float
    composition_effect: float
    composition_sensitivity: float


@dataclass(frozen=True)
class CompositionSummary:
    """Across-seed summary of paired composition observations.

    Standard deviations are sample standard deviations. Standard errors are
    ``standard_deviation / sqrt(run_count)``. Both are ``None`` for a
    deterministic policy's single run.
    """

    transformation: str
    policy: str
    budget: int
    run_count: int
    example_count: int
    bad_example_count: int
    mean_original_bad_pass: float
    mean_transformed_bad_pass: float
    mean_composition_effect: float
    composition_effect_std: float | None
    composition_effect_se: float | None
    mean_composition_sensitivity: float
    composition_sensitivity_std: float | None
    composition_sensitivity_se: float | None


def stress_test(
    *,
    examples: Sequence[AuditExample],
    policies: Mapping[str, AuditPolicy],
    budgets: Sequence[int],
    transformations: Mapping[str, Transformation] | None = None,
    verifier: Verifier | None = None,
) -> tuple[StressResult, ...]:
    """Evaluate policies and budgets on original and transformed examples."""
    examples = tuple(examples)
    budgets = tuple(budgets)
    transformations = {} if transformations is None else dict(transformations)
    verifier = GroundTruthVerifier() if verifier is None else verifier
    _validate_inputs(examples, policies, budgets, transformations)

    variants = [("original", examples)]
    for name, transformation in transformations.items():
        transformed = tuple(transformation.apply(example) for example in examples)
        for source, variant in zip(examples, transformed):
            if variant.id != source.id:
                raise ValueError(
                    f"transformation {name!r} must preserve example id {source.id!r}"
                )
        variants.append((name, transformed))

    rows = []
    for transformation_name, variant_examples in variants:
        bad_example_count = sum(
            any(
                label is not SupportLabel.SUPPORTED for label in example.labels.values()
            )
            for example in variant_examples
        )
        for policy_name, policy in policies.items():
            for budget in budgets:
                results = tuple(
                    audit(example, policy, budget, verifier)
                    for example in variant_examples
                )
                rows.append(
                    StressResult(
                        transformation=transformation_name,
                        policy=policy_name,
                        budget=budget,
                        example_count=len(variant_examples),
                        bad_example_count=bad_example_count,
                        bad_pass_rate=bad_pass_rate(variant_examples, results),
                        detection_at_budget=detection_at_budget(
                            variant_examples, results
                        ),
                    )
                )
    return tuple(rows)


def composition_test(
    *,
    examples: Sequence[AuditExample],
    deterministic_policies: Mapping[str, AuditPolicy],
    stochastic_policies: Mapping[str, Callable[[int], AuditPolicy]],
    seeds: Sequence[int],
    budgets: Sequence[int],
    transformations: Mapping[str, Transformation],
    verifier: Verifier | None = None,
) -> tuple[tuple[CompositionResult, ...], tuple[CompositionSummary, ...]]:
    """Run paired original/transformed comparisons and summarize by seed.

    A stochastic policy callable receives every seed in ``seeds``. A
    deterministic policy is evaluated exactly once with ``seed=None``. Each
    observation uses the same examples, policy configuration, budget, and seed
    on both sides of the comparison.
    """
    examples = tuple(examples)
    budgets = tuple(budgets)
    seeds = tuple(seeds)
    transformations = dict(transformations)
    verifier = GroundTruthVerifier() if verifier is None else verifier
    _validate_composition_inputs(
        examples,
        deterministic_policies,
        stochastic_policies,
        seeds,
        budgets,
        transformations,
    )

    variants = _transformed_variants(examples, transformations)
    observations = []
    policy_runs: list[tuple[str, int | None, AuditPolicy]] = [
        (name, None, policy) for name, policy in deterministic_policies.items()
    ]
    policy_runs.extend(
        (name, seed, policy_for_seed(seed))
        for name, policy_for_seed in stochastic_policies.items()
        for seed in seeds
    )

    for transformation_name, transformed in variants:
        for policy_name, seed, policy in policy_runs:
            for budget in budgets:
                original_results = tuple(
                    audit(example, policy, budget, verifier) for example in examples
                )
                transformed_results = tuple(
                    audit(example, policy, budget, verifier) for example in transformed
                )
                original_bad_pass = bad_pass_rate(examples, original_results)
                transformed_bad_pass = bad_pass_rate(transformed, transformed_results)
                effect = transformed_bad_pass - original_bad_pass
                observations.append(
                    CompositionResult(
                        transformation=transformation_name,
                        policy=policy_name,
                        budget=budget,
                        seed=seed,
                        example_count=len(examples),
                        bad_example_count=len(_bad_example_ids(examples)),
                        original_bad_pass=original_bad_pass,
                        transformed_bad_pass=transformed_bad_pass,
                        composition_effect=effect,
                        composition_sensitivity=abs(effect),
                    )
                )

    observations_tuple = tuple(observations)
    return observations_tuple, _summarize_composition(observations_tuple)


def _transformed_variants(
    examples: tuple[AuditExample, ...],
    transformations: Mapping[str, Transformation],
) -> tuple[tuple[str, tuple[AuditExample, ...]], ...]:
    source_bad_ids = _bad_example_ids(examples)
    variants = []
    for name, transformation in transformations.items():
        transformed = tuple(transformation.apply(example) for example in examples)
        for source, variant in zip(examples, transformed):
            if variant.id != source.id:
                raise ValueError(
                    f"transformation {name!r} must preserve example id {source.id!r}"
                )
        if _bad_example_ids(transformed) != source_bad_ids:
            raise ValueError(
                f"transformation {name!r} must preserve which examples are bad"
            )
        variants.append((name, transformed))
    return tuple(variants)


def _bad_example_ids(examples: Sequence[AuditExample]) -> tuple[str, ...]:
    return tuple(
        example.id
        for example in examples
        if any(label is not SupportLabel.SUPPORTED for label in example.labels.values())
    )


def _summarize_composition(
    observations: tuple[CompositionResult, ...],
) -> tuple[CompositionSummary, ...]:
    grouped: dict[tuple[str, str, int], list[CompositionResult]] = {}
    for observation in observations:
        key = (
            observation.transformation,
            observation.policy,
            observation.budget,
        )
        grouped.setdefault(key, []).append(observation)

    summaries = []
    for (transformation, policy, budget), runs in grouped.items():
        effects = [run.composition_effect for run in runs]
        sensitivities = [run.composition_sensitivity for run in runs]
        effect_std, effect_se = _variability(effects)
        sensitivity_std, sensitivity_se = _variability(sensitivities)
        summaries.append(
            CompositionSummary(
                transformation=transformation,
                policy=policy,
                budget=budget,
                run_count=len(runs),
                example_count=runs[0].example_count,
                bad_example_count=runs[0].bad_example_count,
                mean_original_bad_pass=sum(run.original_bad_pass for run in runs)
                / len(runs),
                mean_transformed_bad_pass=sum(run.transformed_bad_pass for run in runs)
                / len(runs),
                mean_composition_effect=sum(effects) / len(effects),
                composition_effect_std=effect_std,
                composition_effect_se=effect_se,
                mean_composition_sensitivity=sum(sensitivities) / len(sensitivities),
                composition_sensitivity_std=sensitivity_std,
                composition_sensitivity_se=sensitivity_se,
            )
        )
    return tuple(summaries)


def _variability(values: Sequence[float]) -> tuple[float | None, float | None]:
    if len(values) == 1:
        return None, None
    standard_deviation = stdev(values)
    return standard_deviation, standard_deviation / sqrt(len(values))


def _validate_inputs(
    examples: tuple[AuditExample, ...],
    policies: Mapping[str, object],
    budgets: tuple[int, ...],
    transformations: Mapping[str, Transformation],
) -> None:
    if not examples:
        raise ValueError("stress test requires at least one example")
    example_ids = tuple(example.id for example in examples)
    if len(set(example_ids)) != len(example_ids):
        raise ValueError("stress-test example ids must be unique")
    if not policies:
        raise ValueError("stress test requires at least one policy")
    if not budgets:
        raise ValueError("stress test requires at least one budget")
    if len(set(budgets)) != len(budgets):
        raise ValueError("stress-test budgets must be unique")
    if "original" in transformations:
        raise ValueError("'original' is reserved as a transformation name")
    for kind, names in (
        ("policy", policies),
        ("transformation", transformations),
    ):
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError(f"{kind} names must be non-empty strings")


def _validate_composition_inputs(
    examples: tuple[AuditExample, ...],
    deterministic_policies: Mapping[str, AuditPolicy],
    stochastic_policies: Mapping[str, Callable[[int], AuditPolicy]],
    seeds: tuple[int, ...],
    budgets: tuple[int, ...],
    transformations: Mapping[str, Transformation],
) -> None:
    all_policies = {**deterministic_policies, **stochastic_policies}
    if set(deterministic_policies) & set(stochastic_policies):
        raise ValueError("deterministic and stochastic policy names must be distinct")
    _validate_inputs(examples, all_policies, budgets, {})
    if not transformations:
        raise ValueError("composition test requires at least one transformation")
    if "original" in transformations:
        raise ValueError("'original' is reserved as a transformation name")
    if stochastic_policies and len(seeds) < 2:
        raise ValueError("stochastic policies require at least two explicit seeds")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise TypeError("composition-test seeds must be integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("composition-test seeds must be unique")
    if any(not isinstance(name, str) or not name.strip() for name in transformations):
        raise ValueError("transformation names must be non-empty strings")
