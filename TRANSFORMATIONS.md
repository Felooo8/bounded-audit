# Composition transformation contracts

Every transformation returns a new `AuditExample`. The source example, its
claims, evidence, labels, and metadata are never mutated. The transformed
example keeps the source `example.id`; stress-test rows identify the applied
transformation separately.

`REFUTED` and `INSUFFICIENT` are both unacceptable throughout these contracts.

## SupportedPadding

**What changes:** Explicit caller-supplied claims are appended to the claim
sequence and labeled `SUPPORTED`.

**What remains invariant:** Every original claim, label, evidence item, and
example metadata entry is preserved. The set and location of unacceptable
content do not change.

**Provenance:** Original provenance is untouched. Added claims retain their
caller-supplied `source_ids`, which may be empty under the core model rules.

**Label semantics:** Padding claims are always `SUPPORTED`; callers cannot
supply alternate labels. Claim-ID collisions are errors.

**Failure mode tested:** Dilution of unacceptable claims when the number of
claims grows but the inspection budget remains fixed.

## PositionShift

**What changes:** Unacceptable claims are moved as a stable group to the start,
middle, or end of the claim sequence. Relative order within the acceptable and
unacceptable groups is preserved.

**What remains invariant:** Claim values, labels, evidence, example metadata,
and total claim count remain unchanged. An example without unacceptable claims
is unchanged in value.

**Provenance:** Claim objects are reused, so provenance is unchanged.

**Label semantics:** Labels are copied without modification. Both `REFUTED` and
`INSUFFICIENT` claims are shifted.

**Failure mode tested:** Position bias in ranking or inspection policies.

## Merge

**What changes:** Two or more named claims are replaced at the earliest selected
position by one explicitly named and worded compound claim.

**What remains invariant:** Unselected claims, evidence, and example metadata
are preserved. Selected claims disappear only as claim boundaries; their
propositions remain represented by the merged claim.

**Provenance:** The merged claim receives the ordered, duplicate-free union of
the selected claims' `source_ids`. For an original claim with empty
`source_ids`, its claim ID is used as fallback provenance. Caller-supplied
metadata for the merged claim is retained.

**Label semantics:** The merged label is `REFUTED` if any component is refuted;
otherwise `INSUFFICIENT` if any component is insufficient; otherwise
`SUPPORTED`.

**Failure mode tested:** Unsupported content hidden inside a larger compound
claim, and sensitivity to a reduced number of auditable units.

## AtomicSplit

**What changes:** One named compound claim is replaced in place by two or more
explicit caller-supplied component claims and labels. Text is never split or
labels inferred automatically.

**What remains invariant:** Unaffected claims, evidence, and example metadata
are preserved. The aggregate factual status of the components must equal the
source claim's label under the same precedence used by `Merge`.

**Provenance:** The source claim must have at least two explicit `source_ids`.
Every component must have non-empty provenance; component provenance must be a
disjoint partition of the source provenance. New claim IDs cannot collide with
unaffected claims.

**Label semantics:** The caller supplies one `SupportLabel` per component. The
labels must aggregate to the original claim label: any `REFUTED` dominates,
then any `INSUFFICIENT`, otherwise all are `SUPPORTED`.

**Failure mode tested:** Sensitivity to finer claim granularity and the greater
number of opportunities to select an unacceptable atomic proposition.
