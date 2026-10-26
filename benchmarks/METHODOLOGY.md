# Composition methodology

## Estimand

For a fixed example set, policy configuration, claim-count budget, and (for a
stochastic policy) seed, let `BPR_original` and `BPR_transformed` be the bad-pass
rates before and after one composition transformation.

```text
composition_effect = BPR_transformed - BPR_original
composition_sensitivity = abs(composition_effect)
```

A positive effect means the transformation made bad examples more likely to
pass the bounded audit. A negative effect means it made detection easier. The
absolute sensitivity records the magnitude without discarding the signed
direction, which remains available separately.

## Pairing and repeated seeds

Every comparison is paired on the same examples, example IDs, policy type,
policy configuration, budget, and seed. Transformations must preserve which
examples are bad so that both rates use the same denominator.

`RandomPolicy` assigns every claim a stable SHA-256 priority derived from
`(seed, example.id, claim.id)`. Consequently, adding or removing unrelated
claims does not reorder claims that remain unchanged. The benchmark uses the
explicit seed set `0..49`. It computes each seed's paired effect first and then
aggregates those effects; it does not subtract two independently averaged,
unpaired runs.

Deterministic policies run once. They are not copied across the seed set.

## Aggregation and variability

For stochastic policies, reported means are arithmetic means across seed-level
paired observations. `effect_sd` and `sensitivity_sd` are sample standard
deviations across seeds. Standard errors are `SD / sqrt(number of seeds)`.
Single deterministic runs report `NA` for standard deviation and standard
error because replication would add no information.

The standard error describes variability across this deterministic seed set;
it does not capture uncertainty from benchmark construction, verifier error,
or model sampling.

## Synthetic matrix

The benchmark crosses:

- claim counts: 4, 8, 12;
- bad-claim counts: 1, 2;
- budgets: 1, 2, 3;
- transformations: supported padding, bad-claim position shift, merge, and
  atomic split;
- policies: random, evidence-gap, and oracle.

`EvidenceGapPolicy` is a synthetic, transparent risk-aware heuristic. It ranks
explicit numeric metadata supplied by this benchmark; it is not a learned or
real-world evidence model, and its results should not be interpreted as such.

Each cell contains 40 deterministic synthetic examples. All examples are bad,
so bad-pass rate uses 40 examples in every original/transformed comparison.
Padding adds `claim_count` supported claims. Merge combines one refuted claim
with the first supported claim. Atomic split replaces that refuted compound
with one supported and one refuted atomic claim.

The refuted compound has evidence-gap score `0.6`; its merged and refuted split
forms retain `0.6`, while the supported merge partner has score `0.2`. This
avoids attributing an arbitrary score rewrite to composition. `EvidenceGapPolicy`
can still respond to a position shift when claims tie, because its documented
tie-break is source order. `RandomPolicy` cannot respond to position alone,
because its priorities do not depend on source order.

This benchmark isolates policy and composition mechanics. It is not evidence
about real-model factuality or verifier quality.

## Analytical RandomPolicy validation

For uniform inspection without replacement, the exact probability that a
budget of `k` claims contains no unacceptable claim is

```text
C(n - b, k) / C(n, k)
```

where `n` is total claims and `b` is unacceptable claims. The probability is
zero when `k > n - b`; a zero budget has probability one. The implementation
also validates `0 <= b <= n` and `0 <= k <= n`.

This formula is a benchmark validation oracle only. It is deliberately kept
outside the production `bounded_audit` package. For each RandomPolicy matrix
cell, the validation applies the actual transformation, counts its claims and
unacceptable claims, and compares the repeated-seed empirical mean with the
exact probability. It also compares empirical and theoretical composition
effects.

The fixed Monte Carlo acceptance tolerance is `0.04` absolute probability.
There are 2,000 deterministic claim rankings behind each empirical mean (40
examples by 50 seeds), so this is a conservative correctness threshold rather
than a confidence interval. The raw errors remain visible rather than being
replaced by a pass/fail flag.

Accordingly, RandomPolicy behavior in this synthetic benchmark is primarily a
demonstration of count and composition mechanics and a correctness check on
ranking, transformation, and aggregation code. It is not presented as a novel
empirical finding about deployed audit systems.
