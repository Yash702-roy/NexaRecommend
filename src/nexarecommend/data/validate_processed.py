"""Validate processed Parquet outputs and their review-to-metadata join."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_frames(
    reviews: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    expected_review_rows: int | None = None,
    expected_metadata_rows: int | None = None,
) -> dict[str, Any]:
    """Check required schema, cardinality, and preserved product relationships."""
    required_reviews = {"asin", "parent_asin", "user_id", "rating", "timestamp"}
    required_metadata = {"parent_asin"}
    missing_reviews = sorted(required_reviews - set(reviews.columns))
    missing_metadata = sorted(required_metadata - set(metadata.columns))
    if missing_reviews or missing_metadata:
        raise ValueError(
            f"Missing processed columns: reviews={missing_reviews}, metadata={missing_metadata}"
        )

    duplicate_metadata_rows = int(metadata["parent_asin"].duplicated(keep=False).sum())
    if duplicate_metadata_rows:
        raise ValueError(
            "Metadata parent_asin must be unique for a many-to-one join; "
            f"found {duplicate_metadata_rows} duplicated rows"
        )
    if expected_review_rows is not None and len(reviews) != expected_review_rows:
        raise ValueError(
            f"Processed review row count {len(reviews)} differs from preprocessing report "
            f"{expected_review_rows}"
        )
    if expected_metadata_rows is not None and len(metadata) != expected_metadata_rows:
        raise ValueError(
            f"Processed metadata row count {len(metadata)} differs from preprocessing report "
            f"{expected_metadata_rows}"
        )

    keys = metadata[["parent_asin"]].assign(_metadata_present=True)
    joined = reviews[["parent_asin"]].merge(
        keys, on="parent_asin", how="left", validate="many_to_one", sort=False
    )
    if len(joined) != len(reviews):
        raise AssertionError("Review-to-metadata left join changed review row count")
    unmatched = int(joined["_metadata_present"].isna().sum())
    return {
        "validation_version": 1,
        "valid": True,
        "reviews": {
            "rows": int(len(reviews)),
            "unique_asin": int(reviews["asin"].nunique(dropna=True)),
            "unique_parent_asin": int(reviews["parent_asin"].nunique(dropna=True)),
            "null_parent_asin": int(reviews["parent_asin"].isna().sum()),
        },
        "metadata": {
            "rows": int(len(metadata)),
            "unique_parent_asin": int(metadata["parent_asin"].nunique(dropna=True)),
            "duplicate_parent_asin_rows": duplicate_metadata_rows,
        },
        "review_metadata_join": {
            "type": "left",
            "validation": "many_to_one",
            "review_rows_before": int(len(reviews)),
            "review_rows_after": int(len(joined)),
            "matched_review_rows": int(len(reviews) - unmatched),
            "unmatched_review_rows": unmatched,
            "all_review_rows_preserved": True,
        },
    }


def validate_processed(config_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    root = config_path.parent.parent
    config = json.loads(config_path.read_text(encoding="utf-8"))
    outputs = config["outputs"]
    review_path = _resolve(root, outputs["reviews"])
    metadata_path = _resolve(root, outputs["metadata"])
    report_path = _resolve(root, outputs["report_json"])
    preprocessing_report = json.loads(report_path.read_text(encoding="utf-8"))
    reviews = pd.read_parquet(review_path)
    metadata = pd.read_parquet(metadata_path)
    report = validate_frames(
        reviews,
        metadata,
        expected_review_rows=preprocessing_report["review_rows_after"],
        expected_metadata_rows=preprocessing_report["metadata_rows_after"],
    )
    report["sources"] = {
        # Keep report paths portable across workstations. The config already
        # provides the canonical path strings used to resolve these files.
        "reviews": {"path": str(outputs["reviews"]), "sha256": _sha256(review_path)},
        "metadata": {"path": str(outputs["metadata"]), "sha256": _sha256(metadata_path)},
    }
    destination = _resolve(root, str(output_path))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/preprocessing.json")
    parser.add_argument("--output", default="reports/processed_validation.json")
    args = parser.parse_args()
    report = validate_processed(args.config, args.output)
    print(
        "Processed data validation passed: "
        f"reviews={report['reviews']['rows']:,}, metadata={report['metadata']['rows']:,}, "
        f"unmatched_review_rows={report['review_metadata_join']['unmatched_review_rows']:,}"
    )


if __name__ == "__main__":
    main()
