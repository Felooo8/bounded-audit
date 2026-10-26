from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping, Sequence
from io import StringIO
from pathlib import Path
from typing import Any

from .audit import audit
from .jsonl import JsonlValidationError, load_examples
from .models import AuditExample, SupportLabel
from .policies import AuditPolicy, EvidenceGapPolicy, OraclePolicy, RandomPolicy
from .stress import stress_test
from .transforms import PositionShift, Transformation
from .verifiers import GroundTruthVerifier

POLICY_NAMES = ("random", "evidence-gap", "oracle")
OUTPUT_FORMATS = ("table", "json", "tsv")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bounded-audit",
        description="Test claim-composition sensitivity under fixed audit budgets.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="audit every example once")
    _dataset_argument(run_parser)
    run_parser.add_argument("--policy", choices=POLICY_NAMES, default="random")
    run_parser.add_argument("--budget", type=int, required=True)
    run_parser.add_argument(
        "--seed", type=int, default=42, help="RandomPolicy seed (default: 42)"
    )
    _output_arguments(run_parser)

    stress_parser = subparsers.add_parser(
        "stress", help="evaluate policies over multiple budgets"
    )
    _dataset_argument(stress_parser)
    stress_parser.add_argument(
        "--policy",
        action="append",
        choices=POLICY_NAMES,
        dest="policies",
        help="policy to include; repeat for multiple policies (default: random)",
    )
    stress_parser.add_argument("--budgets", nargs="+", type=int, required=True)
    stress_parser.add_argument(
        "--seed", type=int, default=42, help="RandomPolicy seed (default: 42)"
    )
    stress_parser.add_argument(
        "--position",
        action="append",
        choices=("start", "middle", "end"),
        help="also evaluate a position shift; repeat to include several",
    )
    _output_arguments(stress_parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "run":
            output = _run_command(arguments)
        else:
            output = _stress_command(arguments)
        _emit(output, arguments.output)
    except (JsonlValidationError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 0


def _dataset_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("dataset", type=Path, help="AuditExample JSONL dataset")


def _output_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--format", choices=OUTPUT_FORMATS, default="table")
    parser.add_argument("--output", type=Path, help="write output to this path")


def _run_command(arguments: argparse.Namespace) -> str:
    examples = _load_nonempty(arguments.dataset)
    policy = _policy(arguments.policy, arguments.seed)
    verifier = GroundTruthVerifier()
    rows = []
    for example in examples:
        result = audit(example, policy, arguments.budget, verifier)
        bad_example = _is_bad(example)
        rows.append(
            {
                "example_id": example.id,
                "budget": result.budget,
                "audit_passed": result.passed,
                "bad_example": bad_example,
                "bad_pass": bad_example and result.passed,
                "selected_claim_ids": result.selected_claim_ids,
            }
        )
    columns = (
        "example_id",
        "budget",
        "audit_passed",
        "bad_example",
        "bad_pass",
        "selected_claim_ids",
    )
    return _render(rows, columns, arguments.format)


def _stress_command(arguments: argparse.Namespace) -> str:
    examples = _load_nonempty(arguments.dataset)
    policy_names = ["random"] if arguments.policies is None else arguments.policies
    if len(set(policy_names)) != len(policy_names):
        raise ValueError("stress policies must be unique")
    policies = {name: _policy(name, arguments.seed) for name in policy_names}
    transformations: dict[str, Transformation] = {}
    for position in arguments.position or ():
        name = f"position_{position}"
        if name in transformations:
            raise ValueError("stress position shifts must be unique")
        transformations[name] = PositionShift(position)

    results = stress_test(
        examples=examples,
        policies=policies,
        budgets=arguments.budgets,
        transformations=transformations,
    )
    rows = [
        {
            "transformation": result.transformation,
            "policy": result.policy,
            "budget": result.budget,
            "examples": result.example_count,
            "bad_examples": result.bad_example_count,
            "bad_pass_rate": result.bad_pass_rate,
            "detection_at_budget": result.detection_at_budget,
        }
        for result in results
    ]
    columns = (
        "transformation",
        "policy",
        "budget",
        "examples",
        "bad_examples",
        "bad_pass_rate",
        "detection_at_budget",
    )
    return _render(rows, columns, arguments.format)


def _load_nonempty(path: Path) -> tuple[AuditExample, ...]:
    examples = load_examples(path)
    if not examples:
        raise ValueError(f"{path}: dataset contains no examples")
    return examples


def _policy(name: str, seed: int) -> AuditPolicy:
    if name == "random":
        return RandomPolicy(seed=seed)
    if name == "evidence-gap":
        return EvidenceGapPolicy()
    if name == "oracle":
        return OraclePolicy()
    raise ValueError(f"unknown policy {name!r}")


def _is_bad(example: AuditExample) -> bool:
    return any(label is not SupportLabel.SUPPORTED for label in example.labels.values())


def _render(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    output_format: str,
) -> str:
    if output_format == "json":
        return json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
    if output_format == "tsv":
        stream = StringIO()
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(
            {column: _display(row[column]) for column in columns} for row in rows
        )
        return stream.getvalue()

    widths = {
        column: max(len(column), *(len(_display(row[column])) for row in rows))
        for column in columns
    }
    header = "  ".join(column.ljust(widths[column]) for column in columns)
    divider = "  ".join("-" * widths[column] for column in columns)
    body = [
        "  ".join(_display(row[column]).ljust(widths[column]) for column in columns)
        for row in rows
    ]
    return "\n".join((header, divider, *body)) + "\n"


def _display(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    return str(value)


def _emit(output: str, destination: Path | None) -> None:
    if destination is None:
        sys.stdout.write(output)
    else:
        destination.write_text(output, encoding="utf-8")
