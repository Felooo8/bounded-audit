# AuditExample JSONL

A dataset is UTF-8 JSON Lines with exactly one `AuditExample` object per line.
Blank lines, duplicate JSON keys, non-standard numeric constants, and unknown
fields are errors. The canonical machine-readable schema is
[`audit-example.schema.json`](audit-example.schema.json).

Every record contains these required fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | Unique example ID within the file |
| `claims` | array | Non-empty, ordered list of claim objects |
| `evidence` | array | Ordered list of evidence objects; may be empty |
| `labels` | object | Claim ID to ground-truth support label |
| `metadata` | object | JSON metadata; may be empty |

A claim requires `id`, `text`, `source_ids`, and `metadata`. `source_ids` is an
ordered array of unique non-empty strings and may be empty for original claims.
An evidence item requires `id`, `text`, and `metadata`.

Labels are exactly `supported`, `refuted`, or `insufficient`. Labels must cover
every claim exactly and cannot refer to unknown claims. Claim IDs and evidence
IDs must be unique within an example. IDs and text cannot be blank.

`load_examples()` reports validation failures as `JsonlValidationError` with
the file and line number. `save_examples()` emits the canonical field layout
and validates all metadata as finite, JSON-compatible values before opening the
destination for writing.
