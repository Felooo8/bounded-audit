"""Inspect AI adapters for pre-labelled claim audits (requires the inspect extra)."""

from __future__ import annotations

from pathlib import Path

try:
    from inspect_ai.dataset import Sample
    from inspect_ai.scorer import (
        Metric,
        SampleScore,
        Score,
        Scorer,
        Target,
        metric,
        scorer,
    )
    from inspect_ai.solver import TaskState
except ModuleNotFoundError as error:
    if error.name != "inspect_ai":
        raise
    raise ImportError(
        "Inspect AI support requires: pip install 'bounded-audit[inspect]'"
    ) from error

from .audit import audit
from .jsonl import _decode_example, _encode_example, _json_value
from .models import AuditExample, SupportLabel
from .policies import AuditPolicy, RandomPolicy
from .transforms import Transformation
from .verifiers import GroundTruthVerifier, Verifier

__all__ = ["audit_sample", "bounded_audit_scorer"]


def audit_sample(example: AuditExample) -> Sample:
    """Snapshot an example into Inspect metadata using the JSONL record schema."""
    return Sample(
        id=example.id,
        input="\n".join(claim.text for claim in example.claims),
        metadata={"bounded_audit": _encode_example(example)},
    )


@metric
def _audit_rates() -> Metric:
    """Report conditional rates and their denominators for one audit condition."""

    def calculate(scores: list[SampleScore]) -> dict[str, float]:
        values = [sample.score.as_dict() for sample in scores]
        count = len(values)
        bad_count = sum(value["bad_example"] == 1 for value in values)
        return {
            "examples": float(count),
            "bad_examples": float(bad_count),
            "audit_pass_rate": (
                sum(value["audit_pass"] == 1 for value in values) / count
                if count
                else float("nan")
            ),
            "bad_pass_rate": (
                sum(value["bad_pass"] == 1 for value in values) / bad_count
                if bad_count
                else float("nan")
            ),
            "detection_at_budget": (
                sum(value["detection"] == 1 for value in values) / bad_count
                if bad_count
                else float("nan")
            ),
        }

    return calculate


@scorer(metrics=[_audit_rates()])
def bounded_audit_scorer(
    policy: AuditPolicy,
    budget: int,
    *,
    verifier: Verifier | None = None,
    transformation: Transformation | None = None,
    transformation_name: str = "original",
) -> Scorer:
    """Audit the example in state.metadata['bounded_audit'], ignoring model output.

    Use one task per policy/budget/seed/transformation, with one epoch. Custom
    policies and verifiers must be deterministic for their supplied configuration
    and safe to reuse across samples. Exceptions propagate to Inspect.
    """
    if isinstance(budget, bool) or not isinstance(budget, int):
        raise TypeError("budget must be an integer")
    if budget < 1:
        raise ValueError("budget must be at least 1")
    if not isinstance(transformation_name, str) or not transformation_name.strip():
        raise ValueError("transformation_name must be a non-empty string")
    if (transformation is None) != (transformation_name == "original"):
        raise ValueError("supply a non-'original' name when using a transformation")
    verifier = GroundTruthVerifier() if verifier is None else verifier

    async def score(state: TaskState, target: Target) -> Score:
        if state.epoch != 1:
            raise ValueError(
                "bounded audits require one epoch; use explicit seed tasks"
            )
        if "bounded_audit" not in state.metadata:
            raise ValueError(
                "missing bounded_audit metadata; use audit_sample(example)"
            )
        example = _decode_example(
            state.metadata["bounded_audit"], Path("Inspect sample"), 1
        )
        if state.sample_id != example.id:
            raise ValueError("Inspect sample id must match the AuditExample id")
        bad = any(
            label is not SupportLabel.SUPPORTED for label in example.labels.values()
        )
        if transformation is not None:
            transformed = transformation.apply(example)
            if transformed.id != example.id:
                raise ValueError("transformation must preserve example id")
            if bad != any(
                label is not SupportLabel.SUPPORTED
                for label in transformed.labels.values()
            ):
                raise ValueError("transformation must preserve which examples are bad")
            example = transformed
        result = audit(example, policy, budget, verifier)
        details = {
            "example": _encode_example(example),
            "budget": budget,
            "policy": f"{type(policy).__module__}.{type(policy).__qualname__}",
            "seed": policy.seed if isinstance(policy, RandomPolicy) else None,
            "transformation": transformation_name,
            "ranking": list(result.ranking),
            "selected_claim_ids": list(result.selected_claim_ids),
            "verification_results": [
                {
                    "claim_id": item.claim_id,
                    "label": item.label.value,
                    "score": item.score,
                    "metadata": _json_value(item.metadata, "verification metadata"),
                }
                for item in result.verification_results
            ],
        }
        return Score(
            value={
                "audit_pass": int(result.passed),
                "bad_example": int(bad),
                "bad_pass": int(bad and result.passed),
                "detection": int(bad and not result.passed),
            },
            answer="pass" if result.passed else "fail",
            metadata=details,
        )

    return score
