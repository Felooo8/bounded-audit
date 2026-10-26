"""Run both conditions with: python examples/inspect_local.py"""

import argparse
from pathlib import Path

from inspect_ai import Task, eval, task

from bounded_audit import Claim, RandomPolicy, SupportedPadding, load_examples
from bounded_audit.inspect import audit_sample, bounded_audit_scorer


@task
def local_audit(budget: int = 1, seed: int = 42, variant: str = "original") -> Task:
    """Audit one condition of the local synthetic dataset."""
    if variant not in {"original", "padding"}:
        raise ValueError("variant must be original or padding")
    examples = load_examples(Path(__file__).with_name("audit_examples.jsonl"))
    padding = SupportedPadding((Claim(id="padding", text="One plus one is two."),))
    return Task(
        name=f"bounded_audit_{variant}",
        dataset=[audit_sample(example) for example in examples],
        solver=[],
        scorer=bounded_audit_scorer(
            RandomPolicy(seed=seed),
            budget,
            transformation=padding if variant == "padding" else None,
            transformation_name=variant,
        ),
        epochs=1,
        fail_on_error=True,
        metadata={
            "budget": budget,
            "policy": "random",
            "seed": seed,
            "transformation": variant,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-dir", default="logs/inspect-local")
    args = parser.parse_args()
    logs = eval(
        [
            local_audit(args.budget, args.seed, variant)
            for variant in ("original", "padding")
        ],
        model="mockllm/model",
        log_dir=args.log_dir,
        display="none",
    )
    for log in logs:
        print(f"{log.eval.task}: {log.status}")
        if log.status != "success":
            raise RuntimeError(f"Inspect evaluation failed: {log.error}")
        assert log.results is not None
        for score in log.results.scores:
            print({name: metric.value for name, metric in score.metrics.items()})


if __name__ == "__main__":
    main()
