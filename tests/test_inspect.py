import asyncio
import json
import math
import socket
from dataclasses import replace

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai import Task, eval
from inspect_ai.log import read_eval_log
from inspect_ai.model import ModelName
from inspect_ai.scorer import SampleScore, Target
from inspect_ai.solver import TaskState

from bounded_audit import (
    AtomicSplit,
    AuditExample,
    CallableVerifier,
    Claim,
    Evidence,
    GroundTruthVerifier,
    Merge,
    OraclePolicy,
    PositionShift,
    RandomPolicy,
    SupportedPadding,
    SupportLabel,
    VerificationResult,
    audit,
    bad_pass_rate,
    detection_at_budget,
)
from bounded_audit.inspect import _audit_rates, audit_sample, bounded_audit_scorer


def example(label=SupportLabel.REFUTED, example_id="example"):
    return AuditExample(
        id=example_id,
        claims=(
            Claim("good", "Supported", metadata={"tags": ["local"]}),
            Claim("bad", "Compound", source_ids=("a", "b")),
        ),
        evidence=(Evidence("e", "Local evidence", {"source": "fixture"}),),
        labels={"good": SupportLabel.SUPPORTED, "bad": label},
        metadata={"split": "test"},
    )


def state_for(source):
    sample = audit_sample(source)
    return TaskState(
        model=ModelName("mockllm/model"),
        sample_id=sample.id,
        epoch=1,
        input=sample.input,
        messages=[],
        metadata=sample.metadata,
    )


def score_example(source, policy=None, **kwargs):
    scorer = bounded_audit_scorer(
        RandomPolicy(42) if policy is None else policy, 1, **kwargs
    )
    return asyncio.run(scorer(state_for(source), Target("")))


def test_sample_snapshots_complete_json_metadata():
    source = example()
    sample = audit_sample(source)
    record = sample.metadata["bounded_audit"]
    assert json.loads(json.dumps(record)) == record
    assert record["claims"][1]["source_ids"] == ["a", "b"]
    assert record["evidence"][0]["metadata"] == {"source": "fixture"}
    assert record["metadata"] == {"split": "test"}
    record["claims"][0]["metadata"]["tags"].append("changed")
    assert source.claims[0].metadata["tags"] == ["local"]


@pytest.mark.parametrize("label", list(SupportLabel))
@pytest.mark.parametrize("policy", [RandomPolicy(42), OraclePolicy()])
def test_scores_match_core(label, policy):
    source = example(label)
    expected = audit(source, policy, 1, GroundTruthVerifier())
    score = score_example(source, policy)
    bad = label is not SupportLabel.SUPPORTED
    assert score.value == {
        "audit_pass": int(expected.passed),
        "bad_example": int(bad),
        "bad_pass": int(bad and expected.passed),
        "detection": int(bad and not expected.passed),
    }
    assert score.metadata["ranking"] == list(expected.ranking)
    assert score.metadata["selected_claim_ids"] == list(expected.selected_claim_ids)


@pytest.mark.parametrize(
    "transform",
    [
        SupportedPadding((Claim("padding", "Supported padding"),)),
        PositionShift("end"),
        Merge(("good", "bad"), "merged", "Compound"),
        AtomicSplit(
            "bad",
            (Claim("a", "A", ("a",)), Claim("b", "B", ("b",))),
            {"a": SupportLabel.SUPPORTED, "b": SupportLabel.REFUTED},
        ),
    ],
)
def test_transforms_delegate_to_core_and_preserve_pairing(transform):
    source = example()
    transformed = transform.apply(source)
    expected = audit(transformed, RandomPolicy(42), 1, GroundTruthVerifier())
    score = score_example(
        source, transformation=transform, transformation_name="variant"
    )
    assert score.metadata["example"]["id"] == source.id
    assert score.metadata["seed"] == 42
    assert score.metadata["selected_claim_ids"] == list(expected.selected_claim_ids)
    assert score.value["audit_pass"] == int(expected.passed)
    assert len(source.claims) == 2


def test_custom_verifier_results_and_errors_are_preserved():
    result = VerificationResult(
        "bad", SupportLabel.INSUFFICIENT, 2.5, {"reason": "local"}
    )
    score = score_example(
        example(),
        OraclePolicy(),
        verifier=CallableVerifier(lambda claim, source: result),
    )
    assert score.metadata["verification_results"] == [
        {
            "claim_id": "bad",
            "label": "insufficient",
            "score": 2.5,
            "metadata": {"reason": "local"},
        }
    ]
    wrong = CallableVerifier(lambda claim, source: replace(result, claim_id="wrong"))
    with pytest.raises(ValueError, match="must match"):
        score_example(example(), OraclePolicy(), verifier=wrong)

    def broken(claim, source):
        raise RuntimeError("verifier unavailable")

    with pytest.raises(RuntimeError, match="verifier unavailable"):
        score_example(example(), verifier=CallableVerifier(broken))


def test_metrics_use_only_bad_examples_for_conditional_rates():
    sources = [example(), example(SupportLabel.SUPPORTED, "good-example")]
    policy = RandomPolicy(42)
    scores = [SampleScore(score=score_example(source, policy)) for source in sources]
    results = [audit(source, policy, 1, GroundTruthVerifier()) for source in sources]
    metrics = _audit_rates()(scores)
    assert metrics["examples"] == 2
    assert metrics["bad_examples"] == 1
    assert metrics["bad_pass_rate"] == bad_pass_rate(sources, results)
    assert metrics["detection_at_budget"] == detection_at_budget(sources, results)
    assert metrics["audit_pass_rate"] == sum(r.passed for r in results) / 2


def test_no_bad_examples_is_undefined():
    metrics = _audit_rates()(
        [SampleScore(score=score_example(example(SupportLabel.SUPPORTED)))]
    )
    assert metrics["bad_examples"] == 0
    assert math.isnan(metrics["bad_pass_rate"])
    assert math.isnan(metrics["detection_at_budget"])
    assert metrics["audit_pass_rate"] == 1


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_bad_budget_rejected(budget):
    with pytest.raises((ValueError, TypeError), match="budget"):
        bounded_audit_scorer(RandomPolicy(42), budget)


def test_sample_validation_and_epoch_guard():
    scorer = bounded_audit_scorer(OraclePolicy(), 1)
    state = state_for(example())
    state.metadata.clear()
    with pytest.raises(ValueError, match="missing bounded_audit"):
        asyncio.run(scorer(state, Target("")))
    state.metadata["bounded_audit"] = {"id": "bad"}
    with pytest.raises(ValueError, match="missing fields"):
        asyncio.run(scorer(state, Target("")))
    state = state_for(example())
    state.metadata["bounded_audit"]["id"] = "different"
    with pytest.raises(ValueError, match="sample id"):
        asyncio.run(scorer(state, Target("")))
    state = TaskState(
        model=ModelName("mockllm/model"), sample_id="e", epoch=2, input="", messages=[]
    )
    with pytest.raises(ValueError, match="one epoch"):
        asyncio.run(scorer(state, Target("")))
    scorer = bounded_audit_scorer(OraclePolicy(), 3)
    with pytest.raises(ValueError, match="exceeds"):
        asyncio.run(scorer(state_for(example()), Target("")))


@pytest.mark.parametrize("change", ["id", "labels"])
def test_transform_cannot_break_pairing(change):
    class InvalidTransform:
        def apply(self, source):
            if change == "id":
                return replace(source, id="other")
            return replace(
                source, labels={c.id: SupportLabel.SUPPORTED for c in source.claims}
            )

    with pytest.raises(ValueError, match="must preserve"):
        score_example(
            example(), transformation=InvalidTransform(), transformation_name="invalid"
        )


def test_non_json_metadata_rejected():
    with pytest.raises(TypeError, match="unsupported value"):
        audit_sample(replace(example(), metadata={"bad": object()}))


def test_local_eval_and_log_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("INSPECT_TRACE_FILE", str(tmp_path / "trace.log"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    def no_network(*args, **kwargs):
        raise AssertionError("local audit must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network)
    sources = [example(), example(SupportLabel.SUPPORTED, "good-example")]
    tasks = [
        Task(
            name=f"audit_{name}",
            dataset=[audit_sample(e) for e in sources],
            solver=[],
            scorer=bounded_audit_scorer(
                RandomPolicy(42), 1, transformation=transform, transformation_name=name
            ),
            epochs=1,
            fail_on_error=True,
        )
        for name, transform in [("original", None), ("shift", PositionShift("end"))]
    ]
    logs = eval(
        tasks, model="mockllm/model", log_dir=str(tmp_path / "logs"), display="none"
    )
    assert len(logs) == 2
    for log in logs:
        assert log.status == "success", log.error
        stored = read_eval_log(log.location)
        assert len(stored.samples) == 2
        assert stored.results.completed_samples == 2
        metrics = stored.results.scores[0].metrics
        assert metrics["examples"].value == 2
        assert metrics["bad_examples"].value == 1
        for sample in stored.samples:
            score = next(iter(sample.scores.values()))
            assert score.metadata["example"]["id"] == sample.id
            assert score.metadata["example"]["claims"][1]["source_ids"] == ["a", "b"]
            assert score.metadata["seed"] == 42
            assert sample.metadata["bounded_audit"]["metadata"] == {"split": "test"}
        assert not stored.stats.model_usage


@pytest.mark.parametrize(
    "kwargs",
    [
        {"transformation_name": ""},
        {"transformation_name": "variant"},
        {"transformation": PositionShift("end")},
    ],
)
def test_transformation_name_must_identify_condition(kwargs):
    with pytest.raises(ValueError, match="name"):
        bounded_audit_scorer(OraclePolicy(), 1, **kwargs)
