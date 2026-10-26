from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from math import isfinite
from pathlib import Path
from typing import Any

from .models import AuditExample, Claim, Evidence, SupportLabel


class JsonlValidationError(ValueError):
    """A JSONL record could not be parsed into a valid audit example."""

    def __init__(
        self,
        path: str | Path,
        line: int | None,
        message: str,
    ) -> None:
        self.path = Path(path)
        self.line = line
        location = str(self.path) if line is None else f"{self.path}:{line}"
        super().__init__(f"{location}: {message}")


class _DuplicateKeyError(ValueError):
    pass


def load_examples(path: str | Path) -> tuple[AuditExample, ...]:
    """Load strict one-example-per-line JSONL from ``path``."""
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise JsonlValidationError(source, None, "file is not valid UTF-8") from error

    examples = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise JsonlValidationError(
                source, line_number, "blank lines are not allowed"
            )
        try:
            record = json.loads(
                line,
                object_pairs_hook=_unique_object,
                parse_constant=_reject_json_constant,
            )
        except (json.JSONDecodeError, _DuplicateKeyError, ValueError) as error:
            raise JsonlValidationError(
                source, line_number, f"invalid JSON: {error}"
            ) from error

        example = _decode_example(record, source, line_number)
        if example.id in seen_ids:
            raise JsonlValidationError(
                source, line_number, f"duplicate example id {example.id!r}"
            )
        seen_ids.add(example.id)
        examples.append(example)
    return tuple(examples)


def save_examples(
    path: str | Path,
    examples: Iterable[AuditExample],
) -> None:
    """Validate and save examples as canonical UTF-8 JSONL."""
    destination = Path(path)
    lines = []
    seen_ids: set[str] = set()
    for index, example in enumerate(examples, start=1):
        if not isinstance(example, AuditExample):
            raise TypeError(f"example {index} must be an AuditExample")
        if example.id in seen_ids:
            raise JsonlValidationError(
                destination, index, f"duplicate example id {example.id!r}"
            )
        seen_ids.add(example.id)
        try:
            line = json.dumps(
                _encode_example(example),
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError) as error:
            raise JsonlValidationError(
                destination,
                index,
                f"example {example.id!r} is not JSON serializable: {error}",
            ) from error
        lines.append(line)

    destination.write_text(
        "" if not lines else "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _decode_example(
    value: object,
    source: Path,
    line_number: int,
) -> AuditExample:
    try:
        record = _object_with_fields(
            value,
            context="example",
            fields={"id", "claims", "evidence", "labels", "metadata"},
        )
        claims_value = _list(record["claims"], "example.claims")
        evidence_value = _list(record["evidence"], "example.evidence")
        labels_value = _object(record["labels"], "example.labels")
        labels = {
            claim_id: _label(label, f"example.labels[{claim_id!r}]")
            for claim_id, label in labels_value.items()
        }
        return AuditExample(
            id=_string(record["id"], "example.id"),
            claims=tuple(
                _decode_claim(claim, index) for index, claim in enumerate(claims_value)
            ),
            evidence=tuple(
                _decode_evidence(item, index)
                for index, item in enumerate(evidence_value)
            ),
            labels=labels,
            metadata=_object(record["metadata"], "example.metadata"),
        )
    except (TypeError, ValueError) as error:
        raise JsonlValidationError(source, line_number, str(error)) from error


def _decode_claim(value: object, index: int) -> Claim:
    context = f"example.claims[{index}]"
    record = _object_with_fields(
        value,
        context=context,
        fields={"id", "text", "source_ids", "metadata"},
    )
    source_ids = _list(record["source_ids"], f"{context}.source_ids")
    return Claim(
        id=_string(record["id"], f"{context}.id"),
        text=_string(record["text"], f"{context}.text"),
        source_ids=tuple(
            _string(source_id, f"{context}.source_ids[{source_index}]")
            for source_index, source_id in enumerate(source_ids)
        ),
        metadata=_object(record["metadata"], f"{context}.metadata"),
    )


def _decode_evidence(value: object, index: int) -> Evidence:
    context = f"example.evidence[{index}]"
    record = _object_with_fields(
        value,
        context=context,
        fields={"id", "text", "metadata"},
    )
    return Evidence(
        id=_string(record["id"], f"{context}.id"),
        text=_string(record["text"], f"{context}.text"),
        metadata=_object(record["metadata"], f"{context}.metadata"),
    )


def _encode_example(example: AuditExample) -> dict[str, object]:
    return {
        "id": example.id,
        "claims": [
            {
                "id": claim.id,
                "text": claim.text,
                "source_ids": list(claim.source_ids),
                "metadata": _json_value(claim.metadata, f"claim {claim.id!r} metadata"),
            }
            for claim in example.claims
        ],
        "evidence": [
            {
                "id": item.id,
                "text": item.text,
                "metadata": _json_value(
                    item.metadata, f"evidence {item.id!r} metadata"
                ),
            }
            for item in example.evidence
        ],
        "labels": {
            claim.id: example.labels[claim.id].value for claim in example.claims
        },
        "metadata": _json_value(example.metadata, f"example {example.id!r} metadata"),
    }


def _json_value(value: Any, context: str) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError(f"{context} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{context} contains a non-string object key")
            result[key] = _json_value(item, f"{context}.{key}")
        return result
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            _json_value(item, f"{context}[{index}]") for index, item in enumerate(value)
        ]
    raise TypeError(f"{context} contains unsupported value {type(value).__name__}")


def _object_with_fields(
    value: object,
    *,
    context: str,
    fields: set[str],
) -> dict[str, object]:
    record = _object(value, context)
    actual = set(record)
    if missing := fields - actual:
        raise ValueError(f"{context} is missing fields: {sorted(missing)!r}")
    if unknown := actual - fields:
        raise ValueError(f"{context} has unknown fields: {sorted(unknown)!r}")
    return record


def _object(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{context} must be a JSON object")
    if any(not isinstance(key, str) for key in value):
        raise TypeError(f"{context} keys must be strings")
    return value


def _list(value: object, context: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{context} must be a JSON array")
    return value


def _string(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context} must be a string")
    return value


def _label(value: object, context: str) -> SupportLabel:
    label = _string(value, context)
    try:
        return SupportLabel(label)
    except ValueError as error:
        allowed = ", ".join(item.value for item in SupportLabel)
        raise ValueError(f"{context} must be one of: {allowed}") from error


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard constant {value!r} is not allowed")
