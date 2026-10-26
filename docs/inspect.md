# Inspect AI integration

The optional adapter runs labelled claim audits as Inspect scorers. It accepts
existing `AuditExample` objects, including examples loaded with `load_examples()`.
It does not extract claims or judge generated text.

## Install and run

From a checkout:

```bash
python -m pip install '.[inspect]'
python examples/inspect_local.py --budget 1 --seed 42
```

The example evaluates original and supported-padding conditions in one `eval()`
call. It uses local synthetic JSONL, `solver=[]`, and `mockllm/model`; after
installation it needs neither credentials nor network access. Inspect writes
evaluation logs to `logs/inspect-local` and its usual local trace directory.
Pass `--log-dir PATH` to select another evaluation-log directory.

Inspect's CLI can also run an individual condition:

```bash
inspect eval examples/inspect_local.py --model mockllm/model \
  -T budget=1 -T seed=42 -T variant=padding
```

The distribution extra is `bounded-audit[inspect]`. The supported dependency
range is `inspect-ai>=0.3.265,<0.4`; 0.3.265 is the first tested version.

## Use in a task

```python
from inspect_ai import Task
from bounded_audit import RandomPolicy, load_examples
from bounded_audit.inspect import audit_sample, bounded_audit_scorer

examples = load_examples("examples/audit_examples.jsonl")
task = Task(
    dataset=[audit_sample(example) for example in examples],
    solver=[],
    scorer=bounded_audit_scorer(RandomPolicy(seed=42), budget=1),
    epochs=1,
    fail_on_error=True,
)
```

`audit_sample()` stores a detached JSON-compatible record in
`Sample.metadata["bounded_audit"]`. Its ID is the original example ID; its input
is claim text for inspection in logs. The scorer reads that record from
`TaskState.metadata`. It ignores model output and Inspect's target. An existing
pipeline can attach the same record from `audit_sample(example).metadata` once
claims, evidence, and labels are available; keep the sample ID equal to the
example ID. Dataset example IDs must be unique.

The scorer accepts any existing `AuditPolicy` and synchronous `Verifier`.
`GroundTruthVerifier` is the default; `CallableVerifier` also works. Custom
implementations must be deterministic for their supplied configuration and safe
to reuse across samples. Record custom policy/verifier configuration in the
Inspect task metadata; the adapter records policy class and the seed for
`RandomPolicy`, but cannot infer arbitrary configuration. Blocking verifiers
block the scoring coroutine; async verifiers are not supported yet.

## Scores, metrics, and provenance

Each score has numeric `audit_pass`, `bad_example`, `bad_pass`, and `detection`
indicators and a `pass` or `fail` answer. `bad_pass` is derived at scoring time;
it is not added to the core `AuditResult`.

| Metric | Denominator |
| --- | --- |
| `audit_pass_rate` | All successfully scored examples |
| `bad_pass_rate` | Examples with at least one refuted or insufficient label |
| `detection_at_budget` | The same bad examples |

The metric also reports `examples` and `bad_examples`. Conditional rates are
`NaN` (undefined) if there are no bad examples, rather than zero. Core metric
functions still raise on that case. Errors are raised to Inspect; use
`fail_on_error=True` and check log status and completed sample counts before
comparing runs. Allowing partial runs changes the observed denominator.

Sample metadata retains the original record. Score metadata contains the
audited record (including transformed claims, source IDs, evidence, labels, and
metadata), ranking, selected IDs, each verification result, budget, policy class,
random seed, and transformation name. Verification scores are verifier-defined,
not probabilities. Metadata must be finite and JSON-compatible, following the
existing JSONL rules. The verifier's optional numeric score keeps its core
semantics and is handed to Inspect unchanged.

## Composition comparisons

Pass an existing `Transformation` and a non-`original` `transformation_name` to
the scorer. It calls `apply()` and checks that the example ID and whether the
example is bad remain unchanged. This supports padding, position shift, merge,
and atomic split without reimplementing any of them.

Use separate tasks for original and transformed conditions, with the same
examples, IDs, policy configuration, budget, and seed. Inspect task names may
differ; the original example ID used by `RandomPolicy` must not. A budget must
fit both conditions, including the smaller claim count after a merge.

For repeated stochastic comparisons, use an explicit seed set and pair each
seed's conditions. Use the existing `composition_test()` for means, sample
standard deviations, and standard errors; the adapter reports one condition
per task and does not add a second aggregation implementation. Deterministic
policies run once. Inspect epochs are not random-policy seeds; the scorer rejects
epochs other than 1. Keep `epochs=1`, including on retries and CLI overrides.

The local example and existing synthetic benchmark check mechanics and
correctness. They provide no real-world model findings. `EvidenceGapPolicy`
remains a heuristic over explicit synthetic metadata.

## Design and supported scope

The integration uses the public Inspect extension points
[`Sample.metadata`](https://inspect.aisi.org.uk/datasets.html),
[`@scorer`, `Score`, and `TaskState`](https://inspect.aisi.org.uk/custom-scorers.html),
and [`@metric`](https://inspect.aisi.org.uk/reference/inspect_ai.scorer.html).
The adapter supports Inspect 0.3.265 and the dependency range listed above.
Tasks and `eval()` remain Inspect's API.

One module, `bounded_audit.inspect`, provides two public functions. Data flows
from `AuditExample` through the existing JSONL record codec to `Sample`, then
through optional core transformation and core `audit()` to Inspect scores and
logs. Internal JSONL helpers are reused within the package; no second schema or
core serialization API is introduced. Only this module imports Inspect. Core
imports and the existing CLI remain usable without the extra; importing the
adapter without it raises an installation hint. Other import failures are not
masked.

Tests compare adapter results with core results, exercise every transformation,
check mixed good/bad denominators and invalid inputs, run actual local Inspect
evaluations, round-trip logs, and test imports with Inspect unavailable. CI runs
separate core and extra environments.

Supported: labelled local datasets, configurable policies/budgets, synchronous
verifiers, single-condition scores and metrics, paired conditions in an Inspect
evaluation, and retained provenance. Automatic claim extraction, async/provider
verifiers, model generation, dashboards, and cross-seed log aggregation are
not supported by this integration. Automatic scorer reconstruction from saved logs is not
supported for arbitrary Python policy/verifier/transformation objects; recreate
the configured scorer in Python when rescoring.
