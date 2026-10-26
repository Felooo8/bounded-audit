# Contributing

Bounded Audit is intentionally small. Changes should keep the execution path
easy to follow: models, policy ranking, budget selection, verification, result.

## Development setup

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
```

Run the same checks as CI:

```bash
ruff check .
ruff format --check .
mypy
pytest
python -m build
```

For Inspect adapter development, install `.[dev,inspect]` and run the same
checks plus `python examples/inspect_local.py`. Without the extra, adapter tests
are skipped and optional-dependency tests still run. CI covers both installs.

Add focused tests for behavior changes. Do not add provider integrations,
automatic claim extraction, or new abstraction layers without a concrete use
case and an explicit scope decision.
