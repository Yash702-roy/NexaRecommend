"""Deterministic schema, data quality, and relationship inspection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _column_quality(series: pd.Series) -> dict[str, int]:
    """Count distinct missing representations without conflating them."""
    values = series.tolist()
    null_count = int(series.isna().sum())
    blank_count = sum(
        isinstance(value, str) and value.strip() == "" for value in values
    )
    empty_list_count = sum(
        isinstance(value, (list, tuple, np.ndarray)) and len(value) == 0
        for value in values
    )
    literal_none_count = sum(
        isinstance(value, str) and value == "None" for value in values
    )
    return {
        "null": null_count,
        "blank_string": int(blank_count),
        "empty_list": int(empty_list_count),
        "literal_none_string": int(literal_none_count),
    }


def _frame_report(frame: pd.DataFrame, key_column: str) -> dict[str, Any]:
    if key_column not in frame.columns:
        raise ValueError(f"Required key column {key_column!r} is missing")
    return {
        "row_count": int(len(frame)),
        "columns": [
            {"name": name, "dtype": str(dtype)}
            for name, dtype in frame.dtypes.items()
        ],
        "quality_by_column": {
            name: _column_quality(frame[name]) for name in frame.columns
        },
        "key": {
            "column": key_column,
            "null_count": int(frame[key_column].isna().sum()),
            "distinct_non_null_count": int(frame[key_column].nunique(dropna=True)),
            "duplicate_row_count": int(
                frame[key_column].duplicated(keep=False).sum()
            ),
        },
    }


def inspect_frames(
    reviews: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    review_source: str = "<in-memory>",
    metadata_source: str = "<in-memory>",
) -> dict[str, Any]:
    """Build a JSON-serializable inspection report for review and product frames."""
    for frame, required, label in (
        (reviews, {"asin", "parent_asin", "user_id", "rating", "timestamp"}, "reviews"),
        (metadata, {"parent_asin"}, "metadata"),
    ):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{label} is missing required columns: {missing}")

    review_parent_ids = set(reviews["parent_asin"].dropna().tolist())
    metadata_parent_ids = set(metadata["parent_asin"].dropna().tolist())
    duplicate_metadata_keys = int(metadata["parent_asin"].duplicated(keep=False).sum())
    if duplicate_metadata_keys:
        raise ValueError(
            "Metadata parent_asin must be unique for a many-to-one join; "
            f"found {duplicate_metadata_keys} rows with duplicated keys"
        )

    # Validate the same relationship and join semantics used by preprocessing.
    marker = metadata[["parent_asin"]].assign(_metadata_match=True)
    joined = reviews[["parent_asin"]].merge(
        marker,
        on="parent_asin",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if len(joined) != len(reviews):
        raise AssertionError("Left join did not preserve all review rows")

    rating_distribution = (
        reviews["rating"].value_counts(dropna=False).sort_index().to_dict()
    )
    timestamps = pd.to_numeric(reviews["timestamp"], errors="coerce").dropna()
    report: dict[str, Any] = {
        "report_version": 1,
        "sources": {
            "reviews": review_source,
            "metadata": metadata_source,
        },
        "reviews": _frame_report(reviews, "parent_asin"),
        "metadata": _frame_report(metadata, "parent_asin"),
        "review_identifier_distinction": {
            "asin_distinct_non_null_count": int(reviews["asin"].nunique(dropna=True)),
            "parent_asin_distinct_non_null_count": len(review_parent_ids),
            "asin_and_parent_asin_are_separate_columns": True,
        },
        "ratings": {
            str(key): int(value) for key, value in rating_distribution.items()
        },
        "timestamp": {
            "unit_in_source": "milliseconds since Unix epoch",
            "minimum": int(timestamps.min()) if not timestamps.empty else None,
            "maximum": int(timestamps.max()) if not timestamps.empty else None,
        },
        "parent_asin_relationship": {
            "review_rows_before_left_join": int(len(reviews)),
            "review_rows_after_left_join": int(len(joined)),
            "review_parent_ids_with_metadata": len(review_parent_ids & metadata_parent_ids),
            "review_parent_ids_without_metadata": len(review_parent_ids - metadata_parent_ids),
            "metadata_parent_ids_without_reviews": len(metadata_parent_ids - review_parent_ids),
            "metadata_parent_asin_duplicate_rows": duplicate_metadata_keys,
            "join_type": "left",
            "join_validation": "many_to_one",
            "all_review_rows_preserved": len(joined) == len(reviews),
        },
        "interpretation_notes": [
            "Nulls, blank strings, empty lists, and the literal string 'None' are counted separately.",
            "Empty categories are reported as empty lists and are not filled with invented category values.",
            "Review asin and parent_asin remain distinct identifiers.",
        ],
    }
    return report


def inspect_parquet_files(
    review_path: str | Path,
    metadata_path: str | Path,
) -> dict[str, Any]:
    """Load source Parquet files and attach file identity to the inspection report."""
    review_path = Path(review_path)
    metadata_path = Path(metadata_path)
    reviews = pd.read_parquet(review_path)
    metadata = pd.read_parquet(metadata_path)
    report = inspect_frames(
        reviews,
        metadata,
        review_source=str(review_path),
        metadata_source=str(metadata_path),
    )
    for key, path in (("reviews", review_path), ("metadata", metadata_path)):
        report["sources"][key] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
    return report


def write_inspection_report(report: dict[str, Any], json_path: str | Path, markdown_path: str | Path) -> None:
    """Write stable JSON and human-readable Markdown reports."""
    json_path = Path(json_path)
    markdown_path = Path(markdown_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    relation = report["parent_asin_relationship"]
    lines = [
        "# All_Beauty dataset inspection",
        "",
        "Generated deterministically from the configured source Parquet files.",
        "",
        "## Sources",
        "",
    ]
    for name, source in report["sources"].items():
        if isinstance(source, dict):
            lines.append(f"- **{name}:** `{source['path']}` ({source['size_bytes']} bytes; SHA-256 `{source['sha256']}`)")
        else:
            lines.append(f"- **{name}:** `{source}`")
    lines += [
        "",
        "## Dataset dimensions and key checks",
        "",
        f"- Reviews: {report['reviews']['row_count']:,} rows.",
        f"- Metadata: {report['metadata']['row_count']:,} rows.",
        f"- Distinct review `asin`: {report['review_identifier_distinction']['asin_distinct_non_null_count']:,}.",
        f"- Distinct review `parent_asin`: {report['review_identifier_distinction']['parent_asin_distinct_non_null_count']:,}.",
        f"- Review parent IDs without metadata: {relation['review_parent_ids_without_metadata']:,}.",
        f"- Metadata parent IDs without reviews: {relation['metadata_parent_ids_without_reviews']:,}.",
        f"- Rows before/after left join: {relation['review_rows_before_left_join']:,}/{relation['review_rows_after_left_join']:,}.",
        "",
        "## Per-column quality counts",
        "",
        "Counts keep null, blank string, empty list, and literal `None` separate.",
        "",
        "| Dataset | Column | Null | Blank string | Empty list | Literal `None` |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset_name in ("reviews", "metadata"):
        for column, counts in report[dataset_name]["quality_by_column"].items():
            lines.append(
                f"| {dataset_name} | `{column}` | {counts['null']:,} | "
                f"{counts['blank_string']:,} | {counts['empty_list']:,} | "
                f"{counts['literal_none_string']:,} |"
            )
    lines += [
        "",
        "## Rating and timestamp summary",
        "",
        f"- Rating counts: `{json.dumps(report['ratings'], sort_keys=True)}`.",
        f"- Timestamp range (milliseconds since Unix epoch): {report['timestamp']['minimum']} to {report['timestamp']['maximum']}.",
        "",
        "## Notes",
        "",
        "- `asin` and `parent_asin` are distinct fields and remain distinct through preprocessing.",
        "- Empty `categories` lists remain empty. No category replacement value is inferred.",
        "- The report validates a many-to-one left join and records whether all review rows survive.",
        "",
    ]
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
