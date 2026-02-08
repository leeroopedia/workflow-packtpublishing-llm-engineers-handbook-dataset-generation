#!/usr/bin/env python3
"""
Inspect a generated dataset saved as JSON.

Usage:
    python scripts/inspect_dataset.py output/dataset.json
    python scripts/inspect_dataset.py output/dataset.json --samples 5
"""

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("path", type=str, help="Path to the generated dataset JSON file")
    parser.add_argument(
        "--samples",
        type=int,
        default=3,
        help="Number of samples to display per category (default: 3)",
    )
    args = parser.parse_args()

    path = Path(args.path)
    if not path.exists():
        print(f"Error: File not found: {path}", file=sys.stderr)
        sys.exit(1)

    with open(path) as f:
        data = json.load(f)

    dataset_type = data.get("dataset_type", "unknown")
    test_split_size = data.get("test_split_size", "unknown")

    print(f"Dataset Type: {dataset_type}")
    print(f"Test Split Size: {test_split_size}")
    print()

    for split_name in ("train", "test"):
        split_data = data.get(split_name, {})
        total = sum(len(samples) for samples in split_data.values())
        print(f"=== {split_name.upper()} ({total} samples) ===")

        for category, samples in split_data.items():
            print(f"\n  Category: {category} ({len(samples)} samples)")

            for i, sample in enumerate(samples[: args.samples]):
                print(f"\n    Sample {i + 1}:")
                if dataset_type == "instruction":
                    print(f"      Instruction: {sample['instruction'][:100]}...")
                    print(f"      Answer:      {sample['answer'][:100]}...")
                elif dataset_type == "preference":
                    print(f"      Instruction: {sample['instruction'][:100]}...")
                    print(f"      Rejected:    {sample['rejected'][:80]}...")
                    print(f"      Chosen:      {sample['chosen'][:80]}...")

            if len(samples) > args.samples:
                print(f"\n    ... and {len(samples) - args.samples} more samples")

        print()


if __name__ == "__main__":
    main()
