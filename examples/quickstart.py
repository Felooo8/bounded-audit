from pathlib import Path

from bounded_audit import GroundTruthVerifier, RandomPolicy, audit, load_examples


def main() -> None:
    dataset = Path(__file__).with_name("audit_examples.jsonl")
    for example in load_examples(dataset):
        result = audit(
            example,
            RandomPolicy(seed=42),
            budget=1,
            verifier=GroundTruthVerifier(),
        )
        selected = ", ".join(result.selected_claim_ids)
        print(f"{example.id}: passed={result.passed}, selected={selected}")


if __name__ == "__main__":
    main()
