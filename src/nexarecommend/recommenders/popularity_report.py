"""Generate a deterministic report for the configured popularity baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from nexarecommend.recommenders.popularity import PopularityRecommender


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def generate_report(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = config_path.resolve().parent.parent

    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else root / path

    review_path = resolve(config["inputs"]["training_reviews"])
    metadata_path = resolve(config["inputs"]["metadata"])
    reviews = pd.read_parquet(review_path)
    metadata = pd.read_parquet(metadata_path)
    model = PopularityRecommender.from_config(config_path).fit(reviews, metadata)
    recommendations = model.recommend(config["top_n"])
    diagnostics = model.fit_diagnostics_
    assert diagnostics is not None

    rec_rows = []
    for row in recommendations.to_dict(orient="records"):
        rec_rows.append({key: _json_scalar(value) for key, value in row.items()})
    report: dict[str, Any] = {
        "report_version": 1,
        "model": "bayesian_popularity",
        "score_formula": "(v * R + m * C) / (v + m)",
        "training_data_scope": "All rows in the configured processed review file; no train/test split has been performed in this milestone.",
        "score_inputs": ["training_reviews.parent_asin", "training_reviews.rating"],
        "ignored_catalog_aggregate_fields": ["average_rating", "rating_number"],
        "configuration": {
            "path": str(config_path),
            "sha256": _sha256(config_path),
            "prior_weight": float(config["prior_weight"]),
            "top_n": int(config["top_n"]),
            "prior_weight_rationale": config["prior_weight_rationale"],
        },
        "sources": {
            "training_reviews": {
                "path": str(review_path),
                "size_bytes": review_path.stat().st_size,
                "sha256": _sha256(review_path),
            },
            "metadata": {
                "path": str(metadata_path),
                "size_bytes": metadata_path.stat().st_size,
                "sha256": _sha256(metadata_path),
            },
        },
        "global_training_rating_mean": float(model.global_mean_),
        "prior_weight": model.prior_weight,
        "review_count_used": diagnostics["training_review_rows_used"],
        "product_count": diagnostics["recommendable_product_count"],
        "data_quality": {
            **diagnostics,
            "training_review_rows_with_null_rating": diagnostics[
                "missing_rating_rows_excluded"
            ],
            "training_review_rows_with_null_parent_asin": int(
                reviews["parent_asin"].isna().sum()
            ),
            "metadata_rows_with_null_parent_asin": int(
                metadata["parent_asin"].isna().sum()
            ),
            "metadata_rows_with_duplicate_parent_asin": int(
                metadata["parent_asin"].duplicated(keep=False).sum()
            ),
            "metadata_average_rating_column_present_but_unused": (
                "average_rating" in metadata.columns
            ),
            "metadata_rating_number_column_present_but_unused": (
                "rating_number" in metadata.columns
            ),
            "rating_policy": "Null training ratings are excluded and counted; non-null invalid ratings are rejected.",
            "join_validation": "one_to_one between unique rated review products and unique metadata parent_asin keys; left join retains products without metadata.",
        },
        "top_recommendations": rec_rows,
    }

    json_path = resolve(config["outputs"]["json_report"])
    markdown_path = resolve(config["outputs"]["markdown_report"])
    report["outputs"] = {
        "json_report": str(config["outputs"]["json_report"]),
        "markdown_report": str(config["outputs"]["markdown_report"]),
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return report


def _markdown(report: dict[str, Any]) -> str:
    quality = report["data_quality"]
    lines = [
        "# Popularity recommender report",
        "",
        "Reproducible report generated from the configured processed training reviews and metadata.",
        "No train/test split has been performed in this milestone; all rows in the configured processed review file are used.",
        "",
        "## Model configuration",
        "",
        f"- Global training rating mean: {report['global_training_rating_mean']:.6f}.",
        f"- Prior weight: {report['prior_weight']:.1f}.",
        f"- Reviews used: {report['review_count_used']:,}.",
        f"- Products ranked: {report['product_count']:,}.",
        f"- Formula: `{report['score_formula']}`.",
        f"- Rationale: {report['configuration']['prior_weight_rationale']}",
        "",
        "## Top recommendations",
        "",
        "| Rank | parent_asin | Title | Training reviews | Mean rating | Popularity score |",
        "|---:|---|---|---:|---:|---:|",
    ]
    for item in report["top_recommendations"]:
        title = item["title"] if item["title"] is not None else "(missing metadata title)"
        lines.append(
            f"| {item['rank']} | `{item['parent_asin']}` | {title} | "
            f"{item['interaction_count']:,} | {item['average_rating']:.4f} | "
            f"{item['popularity_score']:.6f} |"
        )
    lines += [
        "",
        "## Data quality and join checks",
        "",
        f"- Input review rows: {quality['training_review_rows_received']:,}; used: {quality['training_review_rows_used']:,}.",
        f"- Null ratings excluded and counted: {quality['missing_rating_rows_excluded']:,}.",
        f"- Reviewed products without metadata: {quality['reviewed_products_without_metadata']:,}; retained with null titles.",
        f"- Metadata products without training reviews: {quality['metadata_products_without_training_reviews']:,}.",
        f"- Metadata rows with duplicate `parent_asin`: {quality['metadata_rows_with_duplicate_parent_asin']:,}.",
        f"- Products with null title after the validated join: {quality['products_with_null_title_after_join']:,}.",
        "- Catalog `average_rating` and `rating_number` are not score inputs.",
        "",
        "## Reproduction inputs",
        "",
        f"- Config: `{report['configuration']['path']}` (SHA-256 `{report['configuration']['sha256']}`).",
        f"- Training reviews: `{report['sources']['training_reviews']['path']}` (SHA-256 `{report['sources']['training_reviews']['sha256']}`).",
        f"- Metadata: `{report['sources']['metadata']['path']}` (SHA-256 `{report['sources']['metadata']['sha256']}`).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/popularity.json")
    args = parser.parse_args()
    report = generate_report(args.config)
    print(f"JSON report: {report['outputs']['json_report']}")
    print(
        f"Global mean={report['global_training_rating_mean']:.6f}; "
        f"prior_weight={report['prior_weight']}; "
        f"reviews={report['review_count_used']:,}; "
        f"products={report['product_count']:,}"
    )


if __name__ == "__main__":
    main()
