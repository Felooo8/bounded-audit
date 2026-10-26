import pytest

from bounded_audit import (
    AtomicSplit,
    AuditExample,
    Claim,
    Evidence,
    Merge,
    PositionShift,
    SupportedPadding,
    SupportLabel,
)


def _base_example() -> AuditExample:
    claims = (
        Claim(id="c1", text="Supported source claim", source_ids=("p1",)),
        Claim(id="c2", text="Bad source claim", source_ids=("p2",)),
    )
    return AuditExample(
        id="example-1",
        claims=claims,
        evidence=(Evidence(id="e1", text="Evidence excerpt"),),
        labels={
            "c1": SupportLabel.SUPPORTED,
            "c2": SupportLabel.REFUTED,
        },
        metadata={"slice": "base"},
    )


def test_supported_padding_appends_supported_claims_and_preserves_source() -> None:
    example = _base_example()
    original_claims = example.claims
    original_labels = dict(example.labels)
    padding = Claim(
        id="padding-1",
        text="Additional supported context",
        source_ids=("padding-p1",),
        metadata={"evidence_gap": 0.0},
    )

    transformed = SupportedPadding((padding,)).apply(example)

    assert transformed is not example
    assert transformed.id == example.id
    assert transformed.claims == original_claims + (padding,)
    assert transformed.labels == {
        **original_labels,
        padding.id: SupportLabel.SUPPORTED,
    }
    assert transformed.evidence == example.evidence
    assert transformed.metadata == example.metadata
    assert transformed.claims[-1].source_ids == ("padding-p1",)
    assert example.claims == original_claims
    assert dict(example.labels) == original_labels


def test_supported_padding_allows_original_model_empty_provenance() -> None:
    padding = Claim(id="padding-1", text="Supported padding")

    transformed = SupportedPadding((padding,)).apply(_base_example())

    assert transformed.claims[-1].source_ids == ()


def test_supported_padding_rejects_claim_id_collisions() -> None:
    duplicate = Claim(id="c1", text="A colliding padding claim")

    with pytest.raises(ValueError, match="claim ids must be unique"):
        SupportedPadding((duplicate,)).apply(_base_example())


def test_supported_padding_requires_at_least_one_claim() -> None:
    with pytest.raises(ValueError, match="at least one padding claim"):
        SupportedPadding(())


def _position_example() -> AuditExample:
    labels = (
        SupportLabel.SUPPORTED,
        SupportLabel.REFUTED,
        SupportLabel.SUPPORTED,
        SupportLabel.INSUFFICIENT,
        SupportLabel.SUPPORTED,
    )
    claims = tuple(
        Claim(id=f"c{index}", text=f"Claim {index}", source_ids=(f"p{index}",))
        for index in range(5)
    )
    return AuditExample(
        id="position-example",
        claims=claims,
        evidence=(Evidence(id="e1", text="Evidence excerpt"),),
        labels={claim.id: label for claim, label in zip(claims, labels)},
        metadata={"slice": "position"},
    )


@pytest.mark.parametrize(
    ("position", "expected_ids"),
    [
        ("start", ("c1", "c3", "c0", "c2", "c4")),
        ("middle", ("c0", "c1", "c3", "c2", "c4")),
        ("end", ("c0", "c2", "c4", "c1", "c3")),
    ],
)
def test_position_shift_moves_bad_claims_as_a_stable_group(
    position: str, expected_ids: tuple[str, ...]
) -> None:
    example = _position_example()

    transformed = PositionShift(position).apply(example)

    assert tuple(claim.id for claim in transformed.claims) == expected_ids
    assert {id(claim) for claim in transformed.claims} == {
        id(claim) for claim in example.claims
    }
    assert transformed.labels == example.labels
    assert transformed.evidence == example.evidence
    assert transformed.metadata == example.metadata
    assert example == _position_example()


def test_position_shift_leaves_an_all_supported_example_equal() -> None:
    claims = (Claim(id="c1", text="One"), Claim(id="c2", text="Two"))
    example = AuditExample(
        id="all-supported",
        claims=claims,
        evidence=(),
        labels={claim.id: SupportLabel.SUPPORTED for claim in claims},
    )

    assert PositionShift("end").apply(example) == example


def test_position_shift_rejects_unknown_positions() -> None:
    with pytest.raises(ValueError, match="position must be"):
        PositionShift("last")


def test_merge_replaces_components_at_the_first_selected_position() -> None:
    claims = (
        Claim(id="before", text="Before", source_ids=("p0",)),
        Claim(id="first", text="First", source_ids=("p1", "shared")),
        Claim(id="between", text="Between", source_ids=("p2",)),
        Claim(id="second", text="Second"),
        Claim(id="after", text="After", source_ids=("p4",)),
    )
    example = AuditExample(
        id="merge-example",
        claims=claims,
        evidence=(Evidence(id="e1", text="Evidence excerpt"),),
        labels={
            "before": SupportLabel.SUPPORTED,
            "first": SupportLabel.SUPPORTED,
            "between": SupportLabel.SUPPORTED,
            "second": SupportLabel.REFUTED,
            "after": SupportLabel.SUPPORTED,
        },
        metadata={"slice": "merge"},
    )

    transformed = Merge(
        claim_ids=("second", "first"),
        merged_id="compound",
        merged_text="First and second",
        metadata={"evidence_gap": 0.8},
    ).apply(example)

    assert tuple(claim.id for claim in transformed.claims) == (
        "before",
        "compound",
        "between",
        "after",
    )
    merged = transformed.claims[1]
    assert merged.text == "First and second"
    assert merged.source_ids == ("p1", "shared", "second")
    assert merged.metadata == {"evidence_gap": 0.8}
    assert transformed.labels["compound"] is SupportLabel.REFUTED
    assert transformed.evidence == example.evidence
    assert transformed.metadata == example.metadata
    assert example.claims == claims
    assert "compound" not in example.labels


@pytest.mark.parametrize(
    ("component_labels", "expected"),
    [
        (
            (SupportLabel.SUPPORTED, SupportLabel.SUPPORTED),
            SupportLabel.SUPPORTED,
        ),
        (
            (SupportLabel.SUPPORTED, SupportLabel.INSUFFICIENT),
            SupportLabel.INSUFFICIENT,
        ),
        (
            (SupportLabel.INSUFFICIENT, SupportLabel.REFUTED),
            SupportLabel.REFUTED,
        ),
    ],
)
def test_merge_uses_explicit_label_precedence(
    component_labels: tuple[SupportLabel, SupportLabel],
    expected: SupportLabel,
) -> None:
    claims = (
        Claim(id="c1", text="One", source_ids=("p1",)),
        Claim(id="c2", text="Two", source_ids=("p2",)),
    )
    example = AuditExample(
        id="merge-labels",
        claims=claims,
        evidence=(),
        labels=dict(zip(("c1", "c2"), component_labels)),
    )

    transformed = Merge(("c1", "c2"), "merged", "One and two").apply(example)

    assert transformed.labels["merged"] is expected


@pytest.mark.parametrize(
    "transform",
    [
        Merge(("c1",), "merged", "Too few"),
        Merge(("c1", "c1"), "merged", "Duplicate selection"),
    ],
)
def test_merge_rejects_invalid_component_configuration(transform: Merge) -> None:
    with pytest.raises(ValueError):
        transform.apply(_base_example())


def test_merge_rejects_missing_component_ids() -> None:
    with pytest.raises(ValueError, match="unknown claim ids"):
        Merge(("c1", "missing"), "merged", "Merged").apply(_base_example())


def test_merge_rejects_a_merged_id_collision() -> None:
    claims = _base_example().claims + (Claim(id="existing", text="Existing"),)
    example = AuditExample(
        id="collision",
        claims=claims,
        evidence=(),
        labels={
            "c1": SupportLabel.SUPPORTED,
            "c2": SupportLabel.REFUTED,
            "existing": SupportLabel.SUPPORTED,
        },
    )

    with pytest.raises(ValueError, match="merged claim id"):
        Merge(("c1", "c2"), "existing", "Merged").apply(example)


def _split_example(
    label: SupportLabel = SupportLabel.REFUTED,
) -> AuditExample:
    claims = (
        Claim(id="before", text="Before", source_ids=("p0",)),
        Claim(
            id="compound",
            text="Atomic A and atomic B",
            source_ids=("p1", "p2"),
            metadata={"evidence_gap": 0.8},
        ),
        Claim(id="after", text="After", source_ids=("p3",)),
    )
    return AuditExample(
        id="split-example",
        claims=claims,
        evidence=(Evidence(id="e1", text="Evidence excerpt"),),
        labels={
            "before": SupportLabel.SUPPORTED,
            "compound": label,
            "after": SupportLabel.SUPPORTED,
        },
        metadata={"slice": "split"},
    )


def test_atomic_split_replaces_a_compound_with_explicit_atomic_parts() -> None:
    example = _split_example()
    parts = (
        Claim(
            id="atomic-a",
            text="Atomic A",
            source_ids=("p1",),
            metadata={"evidence_gap": 0.1},
        ),
        Claim(
            id="atomic-b",
            text="Atomic B",
            source_ids=("p2",),
            metadata={"evidence_gap": 0.8},
        ),
    )
    transform = AtomicSplit(
        claim_id="compound",
        parts=parts,
        labels={
            "atomic-a": SupportLabel.SUPPORTED,
            "atomic-b": SupportLabel.REFUTED,
        },
    )

    transformed = transform.apply(example)

    assert tuple(claim.id for claim in transformed.claims) == (
        "before",
        "atomic-a",
        "atomic-b",
        "after",
    )
    assert transformed.claims[1:3] == parts
    assert transformed.labels == {
        "before": SupportLabel.SUPPORTED,
        "atomic-a": SupportLabel.SUPPORTED,
        "atomic-b": SupportLabel.REFUTED,
        "after": SupportLabel.SUPPORTED,
    }
    assert transformed.evidence == example.evidence
    assert transformed.metadata == example.metadata
    assert example == _split_example()


def test_atomic_split_accepts_matching_insufficient_semantics() -> None:
    parts = (
        Claim(id="atomic-a", text="Atomic A", source_ids=("p1",)),
        Claim(id="atomic-b", text="Atomic B", source_ids=("p2",)),
    )

    transformed = AtomicSplit(
        "compound",
        parts,
        {
            "atomic-a": SupportLabel.SUPPORTED,
            "atomic-b": SupportLabel.INSUFFICIENT,
        },
    ).apply(_split_example(SupportLabel.INSUFFICIENT))

    assert transformed.labels["atomic-b"] is SupportLabel.INSUFFICIENT


def test_atomic_split_requires_explicit_source_provenance() -> None:
    source = _base_example()
    source_without_provenance = AuditExample(
        id=source.id,
        claims=(source.claims[0], Claim(id="compound", text="A and B")),
        evidence=source.evidence,
        labels={
            source.claims[0].id: SupportLabel.SUPPORTED,
            "compound": SupportLabel.REFUTED,
        },
    )
    parts = (
        Claim(id="a", text="A", source_ids=("p1",)),
        Claim(id="b", text="B", source_ids=("p2",)),
    )

    with pytest.raises(ValueError, match="explicit source_ids"):
        AtomicSplit(
            "compound",
            parts,
            {"a": SupportLabel.SUPPORTED, "b": SupportLabel.REFUTED},
        ).apply(source_without_provenance)


@pytest.mark.parametrize(
    "parts",
    [
        (
            Claim(id="a", text="A", source_ids=("p1",)),
            Claim(id="b", text="B", source_ids=("p1",)),
        ),
        (
            Claim(id="a", text="A", source_ids=("p1",)),
            Claim(id="b", text="B", source_ids=("other",)),
        ),
    ],
)
def test_atomic_split_requires_a_disjoint_exact_provenance_partition(
    parts: tuple[Claim, Claim],
) -> None:
    labels = {"a": SupportLabel.SUPPORTED, "b": SupportLabel.REFUTED}

    with pytest.raises(ValueError, match="provenance"):
        AtomicSplit("compound", parts, labels).apply(_split_example())


def test_atomic_split_rejects_label_semantics_that_change_factual_status() -> None:
    parts = (
        Claim(id="a", text="A", source_ids=("p1",)),
        Claim(id="b", text="B", source_ids=("p2",)),
    )

    with pytest.raises(ValueError, match="aggregate label"):
        AtomicSplit(
            "compound",
            parts,
            {"a": SupportLabel.SUPPORTED, "b": SupportLabel.SUPPORTED},
        ).apply(_split_example())


def test_atomic_split_requires_exact_labels_for_parts() -> None:
    parts = (
        Claim(id="a", text="A", source_ids=("p1",)),
        Claim(id="b", text="B", source_ids=("p2",)),
    )

    with pytest.raises(ValueError, match="labels must exactly cover"):
        AtomicSplit(
            "compound",
            parts,
            {"a": SupportLabel.SUPPORTED},
        ).apply(_split_example())


def test_atomic_split_rejects_ids_that_collide_with_unaffected_claims() -> None:
    parts = (
        Claim(id="before", text="Collision", source_ids=("p1",)),
        Claim(id="b", text="B", source_ids=("p2",)),
    )

    with pytest.raises(ValueError, match="collide with unaffected"):
        AtomicSplit(
            "compound",
            parts,
            {"before": SupportLabel.SUPPORTED, "b": SupportLabel.REFUTED},
        ).apply(_split_example())
