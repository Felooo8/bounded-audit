# Compare audit policies and test representation sensitivity

Bounded Audit 1.0.1 evaluates which claims are inspected when an audit has a
fixed number of checks. This tutorial uses four invented trial records and
requires no dataset, language model, API key, GPU, or network access after
installation.

## Start here

Open `examples/representation_sensitivity.ipynb` in Jupyter or upload it to
[Colab](https://colab.research.google.com/). Run all cells in order. The first
cell downloads the versioned release wheel and checks its SHA-256 before
installing it. Use a fresh kernel. The plots and optional budget selector are
for illustration, not evidence from Factcheck-Bench. For local notebook execution, install a Jupyter kernel and plotting dependencies with `python -m pip install jupyter matplotlib numpy`; `ipywidgets` is optional. The core and standalone script do not require these packages.

Alternatively, from a checkout (Python 3.11+):

```bash
python -m venv .venv
# Activate the environment (POSIX: source .venv/bin/activate;
# Windows PowerShell: .venv\Scripts\Activate.ps1)
python -m pip install .
python examples/representation_sensitivity.py
```

To use only the released wheel, download it from the
[v1.0.1 release](https://github.com/Felooo8/bounded-audit/releases/tag/v1.0.1)
and run `python -m pip install --no-deps bounded_audit-1.0.1-py3-none-any.whl`.
The Python example itself has no extra dependencies.

## 1. Compare ranking policies

For the import examples below, start Python from the repository’s `examples/` directory.

An `AuditExample` stores the claim list, evidence, reference labels and a parent
ID. Here, three of four examples contain at least one refuted or insufficiently
supported claim. With the reference verifier, an audit fails if any selected
claim has either label. The bad-pass rate (BPR) is the pass rate among the three
problematic examples; the fully supported control is not in this denominator.

```python
from bounded_audit import GroundTruthVerifier, RandomPolicy, audit
from representation_sensitivity import examples, LengthRanker

x = examples()[0]
result = audit(x, RandomPolicy(seed=42), 2, GroundTruthVerifier())
print(result.selected_claim_ids, result.passed)
```

Use the notebook to compare source order, character length and random rankings
at the same feasible budgets. A single random seed gives a realization, not an
estimate of the expected BPR. The example uses 50 fixed seeds for the latter.

## 2. Compare the same answers after a controlled transformation

The example groups the first pair with an explicit conjunction, appends an exact
copy of one supported claim and moves problematic claims to the end. Each
transform preserves the parent ID and whether the example is problematic.
Padding and position shift use reference labels; they are diagnostic tests, not
realistic attack demonstrations. Claim-count budgets do not hold reviewed text
or verification effort constant.

`stress_test` evaluates each variant. `composition_test` compares paired runs
and returns signed BPR changes and their absolute values at the cohort/seed
level. It does **not** return the per-parent absolute change or paired flip rate
from the SoftwareX study. The tutorial computes those with a small external
helper using only public API calls. For the reproduction scripts and study
metrics, see [reproduction.md](reproduction.md).

Read the reported values as fractions. For example, 0.1 in the signed effect
column is a ten-percentage-point increase in BPR. Do not equate signed effects,
mean absolute per-parent changes and paired decision flips.

## 3. Implement your own policy and verifier

A policy implements `rank(example)` and returns **every claim ID exactly once**.
The audit engine selects the first `budget` IDs. The custom `LengthRanker`
uses character length with claim ID tie-breaking. It does not read labels and
is not an evidence model or an optimal policy.

A verifier implements `verify(claim, example)` and returns a
`VerificationResult` with the same claim ID. `CallableVerifier` adapts a function:

```python
from bounded_audit import CallableVerifier, audit
from representation_sensitivity import examples, LengthRanker, verify_record

x = examples()[0]
result = audit(x, LengthRanker(), 2, CallableVerifier(verify_record))
print(result.selected_claim_ids, result.passed)
```

The example's `verify_record` reads only claim text and supplied evidence. It
compares key/value records and explicitly handles conjunctions, returning
`refuted` on a conflicting value and `insufficient` on a missing field. It is an
illustrative executable adapter, not an independent natural-language fact
checker. Its agreement with the invented reference labels is a test of the
fixture, not general verification accuracy. A real application would replace
this function with a validated evidence-checking procedure. The core passes
complete examples to custom policies/verifiers; it does not enforce label
isolation. Do not read reference labels in a purported practical method.

Run the notebook's negative controls: invalid budgets, incomplete rankings,
incorrect verifier IDs, and a verifier that reads evidence despite reference
label changes. These should reject invalid inputs or keep the evidence-based
judgment unchanged, as appropriate.

## 4. Next steps

Load your own explicit claims and labels using [JSONL](jsonl.md), keep parent IDs
and provenance stable, and select an appropriate verifier. Use the optional
[Inspect AI adapter](inspect.md) if you need an evaluation runner. Claim
extraction, evidence retrieval, model scoring, and word/time/cost budgets are
not provided by the core. Use the reproduction companion for the published
study rather than treating this tutorial as its reproduction.
