"""Conservative preprocessing with row and identifier preservation checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


def preprocess_frames(
    reviews: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    normalize_price_literal_none: bool = True,
    add_review_datetime: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return copies of reviews and metadata plus a consequence summary.

    No rows are dropped. `asin` and `parent_asin` are retained as separate
    columns. The original millisecond timestamp is retained when a UTC datetime
    column is added. Metadata rows without reviews remain in the metadata output.
    """
    required_reviews = {"asin", "parent_asin", "timestamp"}
    required_metadata = {"parent_asin"}
    missing_reviews = sorted(required_reviews - set(reviews.columns))
    missing_metadata = sorted(required_metadata - set(metadata.columns))
    if missing_reviews:
        raise ValueError(f"Reviews missing required columns: {missing_reviews}")
    if missing_metadata:
        raise ValueError(f"Metadata missing required columns: {missing_metadata}")

    if reviews["parent_asin"].isna().any():
        raise ValueError("Reviews contain null parent_asin keys; join cannot be validated")
    if metadata["parent_asin"].isna().any():
        raise ValueError("Metadata contains null parent_asin keys")
    duplicated = int(metadata["parent_asin"].duplicated(keep=False).sum())
    if duplicated:
        raise ValueError(
            "Metadata parent_asin must be unique for a many-to-one join; "
            f"found {duplicated} rows with duplicated keys"
        )

    reviews_out = reviews.copy()
    metadata_out = metadata.copy()
    source_review_rows = len(reviews_out)
    source_metadata_rows = len(metadata_out)
    normalized_price_count = 0
    if normalize_price_literal_none and "price" in metadata_out.columns:
        is_literal_none = metadata_out["price"].map(
            lambda value: isinstance(value, str) and value == "None"
        )
        normalized_price_count = int(is_literal_none.sum())
        metadata_out.loc[is_literal_none, "price"] = pd.NA

    datetime_added = False
    if add_review_datetime:
        if "review_datetime" in reviews_out.columns:
            raise ValueError("Cannot add review_datetime: column already exists")
        reviews_out["review_datetime"] = pd.to_datetime(
            reviews_out["timestamp"], unit="ms", utc=True, errors="raise"
        )
        datetime_added = True

    marker = metadata_out[["parent_asin"]].assign(_metadata_match=True)
    join_check = reviews_out[["parent_asin"]].merge(
        marker,
        how="left",
        on="parent_asin",
        validate="many_to_one",
        sort=False,
    )
    if len(join_check) != source_review_rows:
        raise AssertionError(
            f"Review row count changed during left join check: "
            f"{source_review_rows} -> {len(join_check)}"
        )

    review_parent_ids = set(reviews_out["parent_asin"].tolist())
    metadata_parent_ids = set(metadata_out["parent_asin"].tolist())
    summary = {
        "review_rows_before": source_review_rows,
        "review_rows_after": len(reviews_out),
        "metadata_rows_before": source_metadata_rows,
        "metadata_rows_after": len(metadata_out),
        "review_rows_preserved": len(reviews_out) == source_review_rows == len(join_check),
        "join": {
            "type": "left",
            "key": "parent_asin",
            "validation": "many_to_one",
            "review_rows_before": source_review_rows,
            "review_rows_after": len(join_check),
            "matched_review_rows": int(join_check["_metadata_match"].fillna(False).sum()),
            "unmatched_review_rows": int(join_check["_metadata_match"].isna().sum()),
            "metadata_products_without_reviews": len(metadata_parent_ids - review_parent_ids),
        },
        "transformations": {
            "metadata_price_literal_none_to_null_count": normalized_price_count,
            "review_datetime_added_from_timestamp_milliseconds_utc": datetime_added,
            "review_datetime_added_column": "review_datetime" if datetime_added else None,
            "original_timestamp_retained": True,
            "empty_categories_replacement_count": 0,
            "empty_categories_preserved": True,
            "blank_strings_other_nulls_and_empty_lists_preserved": True,
            "asin_and_parent_asin_preserved_separately": True,
            "review_rows_dropped": 0,
            "metadata_rows_dropped": 0,
        },
        "consequences": [
            "The exact metadata price string 'None' is represented as a null in the processed output; its count is recorded above.",
            "A UTC review_datetime column is added from the source millisecond timestamp; the original timestamp is retained.",
            "Empty categories lists remain empty; no category label is invented.",
            "Blank strings, other nulls, and empty lists are preserved as provided; only the configured exact metadata price sentinel is normalized.",
            "Reviews without matching metadata remain in the review output and are counted as unmatched.",
            "Metadata products without reviews remain in the metadata output and are counted.",
        ],
    }
    if not summary["review_rows_preserved"]:
        raise AssertionError("Preprocessing did not preserve all review rows")
    if source_metadata_rows != len(metadata_out):
        raise AssertionError("Preprocessing did not preserve all metadata rows")
    return reviews_out, metadata_out, summary


def preprocess_from_config(config_path: str | Path) -> dict[str, Any]:
    """Run configured preprocessing and write processed tables and reports."""
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not all(
        config["transformations"][name]
        for name in (
            "preserve_empty_categories",
            "preserve_null_blank_and_empty_list_representations",
            "preserve_all_rows",
            "preserve_asin_and_parent_asin_separately",
        )
    ):
        raise ValueError("Configuration cannot disable required row, ID, or category preservation")
    base = config_path.resolve().parent.parent

    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else base / path

    review_path = resolve(config["inputs"]["reviews"])
    metadata_path = resolve(config["inputs"]["metadata"])
    reviews = pd.read_parquet(review_path)
    metadata = pd.read_parquet(metadata_path)
    transformations = config["transformations"]
    reviews_out, metadata_out, summary = preprocess_frames(
        reviews,
        metadata,
        normalize_price_literal_none=transformations[
            "normalize_metadata_price_literal_none_to_null"
        ],
        add_review_datetime=transformations[
            "add_review_datetime_from_timestamp_milliseconds_utc"
        ],
    )

    review_output = resolve(config["outputs"]["reviews"])
    metadata_output = resolve(config["outputs"]["metadata"])
    review_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    reviews_out.to_parquet(review_output, index=False)
    metadata_out.to_parquet(metadata_output, index=False)

    summary["configuration"] = {
        "path": str(config_path),
        "sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "values": config,
    }
    summary["outputs"] = {
        "reviews": str(review_output),
        "metadata": str(metadata_output),
    }
    json_output = resolve(config["outputs"]["report_json"])
    markdown_output = resolve(config["outputs"]["report_markdown"])
    json_output.parent.mkdir(parents=True, exist_ok=True)
    markdown_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown_output.write_text(_summary_markdown(summary), encoding="utf-8")
    return summary


def _summary_markdown(summary: dict[str, Any]) -> str:
    join = summary["join"]
    transforms = summary["transformations"]
    return "\n".join(
        [
            "# All_Beauty preprocessing report",
            "",
            "## Row preservation and join validation",
            "",
            f"- Review rows: {summary['review_rows_before']:,} before, {summary['review_rows_after']:,} after.",
            f"- Metadata rows: {summary['metadata_rows_before']:,} before, {summary['metadata_rows_after']:,} after.",
            f"- Left join matched review rows: {join['matched_review_rows']:,}; unmatched: {join['unmatched_review_rows']:,}.",
            f"- Metadata products without reviews retained: {join['metadata_products_without_reviews']:,}.",
            "",
            "## Transformations and consequences",
            "",
            f"- Metadata literal `None` prices converted to null: {transforms['metadata_price_literal_none_to_null_count']:,}.",
            "- Added `review_datetime` in UTC from source millisecond timestamps; original `timestamp` remains.",
            "- Empty categories remain empty; no replacement category is invented.",
            "- Blank strings, other nulls, and empty lists are preserved as provided.",
            "- `asin` and `parent_asin` remain separate columns.",
            "- Review rows dropped: 0. Metadata rows dropped: 0.",
            "",
            "## Reproduction",
            "",
            f"Configuration: `{summary['configuration']['path']}` (SHA-256 `{summary['configuration']['sha256']}`).",
            "",
        ]
    )
