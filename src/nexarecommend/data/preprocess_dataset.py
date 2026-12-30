"""Command-line entry point for configured dataset preprocessing."""

from __future__ import annotations

import argparse
from pathlib import Path

from nexarecommend.data.preprocessing import preprocess_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/preprocessing.json")
    args = parser.parse_args()
    summary = preprocess_from_config(Path(args.config))
    print(
        "Preprocessing complete: reviews={:,}, metadata={:,}; "
        "review rows preserved={}".format(
            summary["review_rows_after"],
            summary["metadata_rows_after"],
            summary["review_rows_preserved"],
        )
    )
    print(f"Review output: {summary['outputs']['reviews']}")
    print(f"Metadata output: {summary['outputs']['metadata']}")


if __name__ == "__main__":
    main()
