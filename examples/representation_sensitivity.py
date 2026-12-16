"""Offline tutorial: compare audits and extend the public 1.0.0 API.

All records are invented. The verifier below handles a tiny key/value language,
not natural-language fact checking. No datasets, models or credentials needed.
"""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from statistics import mean

from bounded_audit import (
    AuditExample,
    AuditPolicy,
    CallableVerifier,
    Claim,
    Evidence,
    GroundTruthVerifier,
    Merge,
    PositionShift,
    RandomPolicy,
    SupportedPadding,
    SupportLabel,
    Transformation,
    VerificationResult,
    Verifier,
    audit,
    composition_test,
    stress_test,
)

S, R, I = SupportLabel.SUPPORTED, SupportLabel.REFUTED, SupportLabel.INSUFFICIENT  # noqa: E741


def make_example(
    name: str,
    values: tuple[str, ...],
    reported: tuple[str, ...],
    labels: tuple[SupportLabel, ...],
) -> AuditExample:
    fields = ("enrollment", "sites", "weeks", "arms")
    claims = tuple(
        Claim(f"c{i}", f"{field} = {value}", (f"c{i}",))
        for i, (field, value) in enumerate(zip(fields, reported, strict=True), 1)
    )
    evidence = tuple(
        Evidence(f"e{i}", f"{field} = {value}")
        for i, (field, value) in enumerate(zip(fields, values, strict=True), 1)
        if value != "?"
    )
    return AuditExample(
        name,
        claims,
        evidence,
        {c.id: label for c, label in zip(claims, labels, strict=True)},
    )


def examples() -> tuple[AuditExample, ...]:
    return (
        make_example(
            "trial-a",
            ("100", "5", "12", "2"),
            ("100", "9", "12", "2"),
            (S, R, S, S),
        ),
        make_example(
            "trial-b",
            ("80", "4", "8", "2"),
            ("80", "4", "18", "2"),
            (S, S, R, S),
        ),
        make_example(
            "trial-c",
            ("60", "3", "?", "2"),
            ("60", "3", "6", "2"),
            (S, S, I, S),
        ),
        make_example(
            "trial-d",
            ("50", "2", "4", "2"),
            ("50", "2", "4", "2"),
            (S, S, S, S),
        ),
    )


class SourceOrder:
    def rank(self, example: AuditExample) -> tuple[str, ...]:
        return tuple(c.id for c in example.claims)


class LengthRanker:
    """Custom policy using text only; not a calibrated risk estimate."""

    def rank(self, example: AuditExample) -> tuple[str, ...]:
        return tuple(
            c.id for c in sorted(example.claims, key=lambda c: (-len(c.text), c.id))
        )


class GroupFirstPair:
    def apply(self, example: AuditExample) -> AuditExample:
        a, b = example.claims[:2]
        return Merge((a.id, b.id), "group-12", f"{a.text} AND {b.text}").apply(example)


class DuplicateSupported:
    """Label-informed diagnostic. Not an attacker or a deployed policy."""

    def apply(self, example: AuditExample) -> AuditExample:
        c = next(c for c in example.claims if example.labels[c.id] is S)
        duplicate = Claim("duplicate", c.text, c.source_ids or (c.id,))
        return SupportedPadding((duplicate,)).apply(example)


def transformations() -> dict[str, Transformation]:
    return {
        "group": GroupFirstPair(),
        "pad": DuplicateSupported(),
        "bad-last": PositionShift("end"),
    }


def verify_record(claim: Claim, example: AuditExample) -> VerificationResult:
    """Compare a restricted key/value claim against local evidence, no labels.

    Only exact 'key = value' facts and explicit AND conjunctions are supported.
    Malformed input and contradictory evidence raise errors, not silent passes.
    """

    def parse(text: str) -> tuple[str, str]:
        parts = text.split(" = ")
        if len(parts) != 2 or not all(p.strip() for p in parts):
            raise ValueError(f"Unsupported fact syntax: {text!r}")
        return parts[0].strip(), parts[1].strip()

    record: dict[str, str] = {}
    for item in example.evidence:
        key, value = parse(item.text)
        if key in record and record[key] != value:
            raise ValueError(f"Conflicting evidence for {key}")
        record[key] = value
    labels = []
    for part in claim.text.split(" AND "):
        key, value = parse(part)
        labels.append(I if key not in record else S if record[key] == value else R)
    label = R if R in labels else I if I in labels else S
    return VerificationResult(claim.id, label)


@dataclass(frozen=True)
class PairedDiagnostics:
    original_bpr: float
    transformed_bpr: float
    delta: float
    mean_absolute_change: float
    flip_rate: float
    parents: int
    pairs: int


def paired_diagnostics(
    data: Sequence[AuditExample],
    transform: Transformation,
    policy_factory: Callable[[int], AuditPolicy],
    seeds: Sequence[int],
    budget: int,
    verifier: Verifier | None = None,
) -> PairedDiagnostics:
    """Tutorial-side aggregation, not a feature of the core API.

    Average over paired runs per problematic parent, then over parents.
    No filtering after observing outcomes. Reject infeasible budgets.
    """
    verifier = GroundTruthVerifier() if verifier is None else verifier
    if not seeds:
        raise ValueError("At least one run is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique")
    if len({ex.id for ex in data}) != len(data):
        raise ValueError("Parent IDs must be unique")
    by_parent: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for ex in data:
        variant = transform.apply(ex)
        if ex.id != variant.id:
            raise ValueError("Parent ID changed")
        bad = any(y is not S for y in ex.labels.values())
        if bad != any(y is not S for y in variant.labels.values()):
            raise ValueError("Problematic status changed")
        if not 1 <= budget <= min(len(ex.claims), len(variant.claims)):
            raise ValueError("Infeasible common budget")
        if not bad:
            continue
        for seed in seeds:
            policy = policy_factory(seed)
            before = audit(ex, policy, budget, verifier)
            after = audit(variant, policy, budget, verifier)
            by_parent[ex.id].append((int(before.passed), int(after.passed)))
    if not by_parent:
        raise ValueError("BPR is undefined without problematic parents")
    p = [
        (
            mean(a for a, b in runs),
            mean(b for a, b in runs),
            mean(a != b for a, b in runs),
        )
        for runs in by_parent.values()
    ]
    original = mean(a for a, b, f in p)
    transformed = mean(b for a, b, f in p)
    return PairedDiagnostics(
        original,
        transformed,
        transformed - original,
        mean(abs(b - a) for a, b, f in p),
        mean(f for a, b, f in p),
        len(p),
        sum(map(len, by_parent.values())),
    )


class ReverseClaims:
    """Tutorial-only, label-blind reordering."""

    def apply(self, example: AuditExample) -> AuditExample:
        return replace(example, claims=tuple(reversed(example.claims)))


def cancellation_example() -> PairedDiagnostics:
    data = (
        make_example(
            "first-refuted",
            ("100", "5", "12", "2"),
            ("99", "5", "12", "2"),
            (R, S, S, S),
        ),
        make_example(
            "last-refuted",
            ("100", "5", "12", "2"),
            ("100", "5", "12", "9"),
            (S, S, S, R),
        ),
    )
    return paired_diagnostics(data, ReverseClaims(), lambda seed: SourceOrder(), [0], 1)


def main() -> None:
    data = examples()
    verifier = GroundTruthVerifier()
    policies: dict[str, AuditPolicy] = {
        "source": SourceOrder(),
        "length": LengthRanker(),
        "random-42": RandomPolicy(42),
    }
    rows = stress_test(
        examples=data,
        policies=policies,
        budgets=[1, 2, 3],
        transformations=transformations(),
        verifier=verifier,
    )
    print("Single-run stress test:")
    for row in rows:
        if row.budget == 2:
            print(
                f"{row.transformation:10s} {row.policy:10s} BPR={row.bad_pass_rate:.3f}"
            )
    observations, summaries = composition_test(
        examples=data,
        deterministic_policies={"length": LengthRanker()},
        stochastic_policies={"random": RandomPolicy},
        seeds=list(range(50)),
        budgets=[1, 2, 3],
        transformations=transformations(),
        verifier=verifier,
    )
    print(f"Core composition test: {len(observations)} runs, {len(summaries)} cells")
    result = paired_diagnostics(
        data, GroupFirstPair(), RandomPolicy, list(range(50)), 2
    )
    print("Tutorial-side paired metrics:", result)
    print("Cancellation example:", cancellation_example())
    custom = CallableVerifier(verify_record)
    for ex in data:
        for variant in (ex, GroupFirstPair().apply(ex), DuplicateSupported().apply(ex)):
            for claim in variant.claims:
                assert custom.verify(claim, variant).label is variant.labels[claim.id]
    print(
        "Toy verifier agrees with reference labels on the fixture "
        "(not a general accuracy test)."
    )
    custom_result = audit(data[0], LengthRanker(), 2, custom)
    print("Custom audit:", custom_result.selected_claim_ids, custom_result.passed)


if __name__ == "__main__":
    main()
