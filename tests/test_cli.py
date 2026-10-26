import csv
import json

import pytest

from bounded_audit import AuditExample, Claim, SupportLabel, save_examples
from bounded_audit.cli import main


def _dataset(tmp_path):
    path = tmp_path / "examples.jsonl"
    examples = (
        AuditExample(
            id="bad-example",
            claims=(
                Claim(id="good", text="Supported", metadata={"evidence_gap": 0.1}),
                Claim(id="bad", text="Refuted", metadata={"evidence_gap": 0.9}),
            ),
            evidence=(),
            labels={
                "good": SupportLabel.SUPPORTED,
                "bad": SupportLabel.REFUTED,
            },
        ),
    )
    save_examples(path, examples)
    return path


def test_run_prints_a_human_readable_table(tmp_path, capsys) -> None:
    dataset = _dataset(tmp_path)

    assert main(["run", str(dataset), "--policy", "oracle", "--budget", "1"]) == 0

    output = capsys.readouterr().out
    assert "example_id" in output
    assert "bad-example" in output
    assert "selected_claim_ids" in output
    assert "bad" in output


def test_run_can_write_json_and_random_seed_is_repeatable(tmp_path) -> None:
    dataset = _dataset(tmp_path)
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    arguments = [
        "run",
        str(dataset),
        "--policy",
        "random",
        "--budget",
        "1",
        "--seed",
        "17",
        "--format",
        "json",
    ]

    main([*arguments, "--output", str(first)])
    main([*arguments, "--output", str(second)])

    assert first.read_bytes() == second.read_bytes()
    rows = json.loads(first.read_text(encoding="utf-8"))
    assert rows[0]["example_id"] == "bad-example"
    assert isinstance(rows[0]["audit_passed"], bool)
    assert isinstance(rows[0]["selected_claim_ids"], list)


def test_stress_writes_complete_tsv_matrix(tmp_path) -> None:
    dataset = _dataset(tmp_path)
    output = tmp_path / "stress.tsv"

    main(
        [
            "stress",
            str(dataset),
            "--policy",
            "random",
            "--policy",
            "oracle",
            "--budgets",
            "1",
            "2",
            "--position",
            "end",
            "--format",
            "tsv",
            "--output",
            str(output),
        ]
    )

    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == 2 * 2 * 2
    assert {row["transformation"] for row in rows} == {"original", "position_end"}
    assert {row["policy"] for row in rows} == {"random", "oracle"}
    assert {row["budget"] for row in rows} == {"1", "2"}
    assert all(not row.get(None) for row in rows)


def test_cli_reports_jsonl_errors_with_path_and_line(tmp_path, capsys) -> None:
    dataset = tmp_path / "bad.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        main(["run", str(dataset), "--budget", "1"])

    assert error.value.code == 2
    assert f"{dataset}:1:" in capsys.readouterr().err


def test_cli_rejects_duplicate_stress_policies(tmp_path, capsys) -> None:
    dataset = _dataset(tmp_path)

    with pytest.raises(SystemExit) as error:
        main(
            [
                "stress",
                str(dataset),
                "--policy",
                "random",
                "--policy",
                "random",
                "--budgets",
                "1",
            ]
        )

    assert error.value.code == 2
    assert "policies must be unique" in capsys.readouterr().err
