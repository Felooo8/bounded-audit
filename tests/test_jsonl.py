import json

import pytest

from bounded_audit import (
    AuditExample,
    Claim,
    Evidence,
    JsonlValidationError,
    SupportLabel,
    load_examples,
    save_examples,
)


def _example() -> AuditExample:
    return AuditExample(
        id="example-α",
        claims=(
            Claim(
                id="c2",
                text="Second claim",
                source_ids=("p2a", "p2b"),
                metadata={"risk": 0.7, "tags": ["compound"]},
            ),
            Claim(
                id="c1",
                text="First claim",
                metadata={"nested": {"reviewed": True}},
            ),
        ),
        evidence=(
            Evidence(
                id="e1",
                text="Evidence text",
                metadata={"source": "fixture"},
            ),
        ),
        labels={
            "c2": SupportLabel.REFUTED,
            "c1": SupportLabel.SUPPORTED,
        },
        metadata={"slice": "round-trip", "indices": [2, 1]},
    )


def test_jsonl_round_trip_preserves_the_complete_example(tmp_path) -> None:
    path = tmp_path / "examples.jsonl"
    examples = (_example(),)

    save_examples(path, examples)
    loaded = load_examples(path)

    assert loaded == examples
    assert tuple(claim.id for claim in loaded[0].claims) == ("c2", "c1")
    assert loaded[0].claims[0].source_ids == ("p2a", "p2b")
    assert loaded[0].evidence == examples[0].evidence
    assert dict(loaded[0].labels) == dict(examples[0].labels)
    assert dict(loaded[0].metadata) == dict(examples[0].metadata)


def test_save_is_canonical_and_stable(tmp_path) -> None:
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"

    save_examples(first, (_example(),))
    save_examples(second, load_examples(first))

    assert first.read_bytes() == second.read_bytes()
    assert first.read_text(encoding="utf-8").endswith("\n")


def test_empty_dataset_round_trips(tmp_path) -> None:
    path = tmp_path / "empty.jsonl"

    save_examples(path, ())

    assert path.read_text(encoding="utf-8") == ""
    assert load_examples(path) == ()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("\n", "blank lines are not allowed"),
        ("{not-json}\n", "invalid JSON"),
        ('{"id":"a","id":"b"}\n', "duplicate object key"),
        ("NaN\n", "non-standard constant"),
        ("[]\n", "example must be a JSON object"),
        (
            json.dumps(
                {
                    "id": "e1",
                    "claims": [],
                    "evidence": [],
                    "labels": {},
                    "metadata": {},
                    "extra": True,
                }
            )
            + "\n",
            "unknown fields",
        ),
        (
            json.dumps(
                {
                    "id": "e1",
                    "claims": [],
                    "evidence": [],
                    "labels": {},
                    "metadata": {},
                }
            )
            + "\n",
            "at least one claim",
        ),
        (
            json.dumps(
                {
                    "id": "e1",
                    "claims": [
                        {"id": "c1", "text": "Claim", "source_ids": [], "metadata": {}}
                    ],
                    "evidence": [],
                    "labels": {"c1": "maybe"},
                    "metadata": {},
                }
            )
            + "\n",
            "must be one of",
        ),
    ],
)
def test_load_rejects_malformed_records(tmp_path, content: str, message: str) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(JsonlValidationError, match=message) as error:
        load_examples(path)

    assert str(error.value).startswith(f"{path}:1:")


def test_load_rejects_duplicate_example_ids(tmp_path) -> None:
    path = tmp_path / "duplicates.jsonl"
    save_examples(path, (_example(),))
    path.write_text(path.read_text(encoding="utf-8") * 2, encoding="utf-8")

    with pytest.raises(JsonlValidationError, match="duplicate example id") as error:
        load_examples(path)

    assert f"{path}:2:" in str(error.value)


def test_save_rejects_non_json_metadata_before_overwriting(tmp_path) -> None:
    path = tmp_path / "examples.jsonl"
    path.write_text("keep me\n", encoding="utf-8")
    invalid = AuditExample(
        id="invalid-metadata",
        claims=(Claim(id="c1", text="Claim", metadata={"bad": object()}),),
        evidence=(),
        labels={"c1": SupportLabel.SUPPORTED},
    )

    with pytest.raises(JsonlValidationError, match="not JSON serializable"):
        save_examples(path, (invalid,))

    assert path.read_text(encoding="utf-8") == "keep me\n"


def test_documented_example_dataset_is_valid() -> None:
    from pathlib import Path

    dataset = Path(__file__).parents[1] / "examples" / "audit_examples.jsonl"

    examples = load_examples(dataset)

    assert tuple(example.id for example in examples) == (
        "medical-summary",
        "product-summary",
    )
