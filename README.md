# Bounded Audit

[![CI](https://github.com/Felooo8/bounded-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/Felooo8/bounded-audit/actions/workflows/ci.yml)

Bounded Audit provides a stable Python API and CLI with a synthetic tutorial. The core has no
mandatory runtime dependencies. See [CHANGELOG.md](CHANGELOG.md) for changes and
[Releases](https://github.com/Felooo8/bounded-audit/releases) for tagged versions.

Bounded Audit studies representation sensitivity in claim-level audits with fixed
inspection budgets. It asks whether the same underlying factual content can
receive different audit outcomes solely because claims are split, merged,
padded with supported content, or reordered.

The library provides a small evaluation framework that separates claim
representation, ranking, budget selection, verification, and audit outcomes.
Ground-truth labels provide a controlled evaluation path; they are not a
production fact-checking system.

## Installation

The package is not published on PyPI. Install it directly from GitHub:

```bash
python -m pip install "git+https://github.com/Felooo8/bounded-audit"
```

or from a repository checkout:

```bash
python -m pip install .
```

Python 3.11 or newer is required.

## Quickstart

```python
from bounded_audit import (
    AuditExample,
    Claim,
    GroundTruthVerifier,
    RandomPolicy,
    SupportLabel,
    audit,
)

claims = (
    Claim(id="c1", text="The trial enrolled 100 people."),
    Claim(id="c2", text="The trial proved the treatment works."),
)
example = AuditExample(
    id="trial-summary",
    claims=claims,
    evidence=(),
    labels={"c1": SupportLabel.SUPPORTED, "c2": SupportLabel.REFUTED},
)
result = audit(example, RandomPolicy(seed=42), 1, GroundTruthVerifier())
print(result.passed, result.selected_claim_ids)
```

The selected IDs are the first claim IDs in the policy ranking. An audit fails
when any selected claim is `refuted` or `insufficient`.
`CallableVerifier` adapts a function with the same `(claim, example)` inputs to
the verifier interface.

## Tutorial

The [step-by-step tutorial](docs/tutorial.md) and [notebook](examples/representation_sensitivity.ipynb) compare policies, controlled transformations and a custom evidence-based toy verifier. The standalone example runs with `python examples/representation_sensitivity.py`. These examples use invented records; they do not reproduce the Factcheck-Bench study.

## JSONL and CLI

The strict dataset format is documented in [docs/jsonl.md](docs/jsonl.md). An
example is provided at [examples/audit_examples.jsonl](examples/audit_examples.jsonl).

```bash
bounded-audit run examples/audit_examples.jsonl --policy random --budget 1 --seed 42
bounded-audit stress examples/audit_examples.jsonl --policy random --policy oracle --budgets 1 2
```

Both commands default to a plain terminal table and also support
`--format json`, `--format tsv`, and `--output PATH`. Stress runs can include
source-order checks with `--position start`, `middle`, or `end`.

## Inspect AI

The optional Inspect adapter exposes audit outcomes and provenance in evaluation
logs. A local example compares original and padded claims without model calls:

```bash
python -m pip install '.[inspect]'
python examples/inspect_local.py
```

See [docs/inspect.md](docs/inspect.md) for task construction, metrics, pairing,
and supported scope. The core package does not require Inspect.

## Controlled benchmark

The synthetic benchmark validates transformation mechanics and implementation
correctness. For 8 total claims, 1 unacceptable claim, and budget 2,
RandomPolicy produced mean bad-pass rate `0.742500`; the exact probability is
`0.750000`. Adding 8 supported padding claims produced `0.874500`, versus the
exact `0.875000`. These are synthetic correctness checks, not real-world model
findings.

```bash
PYTHONPATH=src python -m benchmarks.run_synthetic
PYTHONPATH=src python -m benchmarks.random_validation
```

See [benchmarks/METHODOLOGY.md](benchmarks/METHODOLOGY.md) for the paired-seed
estimator, variability, and analytical oracle. Detailed transformation
contracts are in [TRANSFORMATIONS.md](TRANSFORMATIONS.md).

## SoftwareX reproduction companion

The separately packaged SoftwareX reproduction companion, attached as a ZIP
archive to a [GitHub release](https://github.com/Felooo8/bounded-audit/releases),
contains pinned acquisition
instructions, reference-only reproduction, cached NLI score replay and aggregate
results for the Factcheck-Bench demonstrations. It does not redistribute the
dataset text or evidence. The reproduction environment remains pinned to the
core release used for the reported experiments; see
[docs/reproduction.md](docs/reproduction.md) for the exact versions.

See [docs/reproduction.md](docs/reproduction.md) for scope and instructions,
and [CITATION.cff](CITATION.cff) for software citation metadata. These controlled
demonstrations use reference labels as the verifier, not a practical fact checker.

## Limitations and non-goals

- Ground-truth verification assumes claims and labels are already available.
- EvidenceGapPolicy ranks explicit synthetic metadata; it is not an evidence
  model.
- The package does not extract claims or call language-model providers.
- No conclusions about deployed model factuality follow from the synthetic
  benchmark.
- Provider APIs, dashboards, and web interfaces remain outside the package.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). Bounded Audit is released under the
[MIT License](LICENSE.txt).
