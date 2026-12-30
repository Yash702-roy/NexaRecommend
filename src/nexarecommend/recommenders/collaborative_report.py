"""Generate reproducible data and item-based CF recommendation diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nexarecommend.recommenders.collaborative import (
    CollaborativeFilteringRecommender,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _distribution_summary(values: pd.Series) -> dict[str, float | int]:
    if values.empty:
        return {"min": 0, "median": 0.0, "p90": 0.0, "p99": 0.0, "max": 0}
    return {
        "min": int(values.min()),
        "median": float(values.median()),
        "p90": float(values.quantile(0.9)),
        "p99": float(values.quantile(0.99)),
        "max": int(values.max()),
    }


def _json_value(value: Any) -> Any:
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

    review_path = resolve(config["inputs"]["reviews"])
    metadata_path = resolve(config["inputs"]["metadata"])
    reviews = pd.read_parquet(
        review_path, columns=["user_id", "asin", "parent_asin", "rating"]
    )
    metadata = pd.read_parquet(metadata_path)
    model = CollaborativeFilteringRecommender.from_config(config_path).fit(
        reviews, metadata
    )
    diagnostics = model.fit_diagnostics_
    assert diagnostics is not None
    assert model.user_item_matrix_ is not None

    valid_pairs = reviews.loc[
        reviews["user_id"].notna() & reviews["parent_asin"].notna(),
        ["user_id", "parent_asin"],
    ]
    per_user = valid_pairs.groupby("user_id", sort=False).size()
    per_product = valid_pairs.groupby("parent_asin", sort=False).size()
    user_history_sizes = np.diff(model.user_item_matrix_.indptr)
    sample_user_rows = sorted(
        range(len(model._user_ids)),
        key=lambda row: (-int(user_history_sizes[row]), model._user_ids[row]),
    )
    sample_count = 3
    samples: list[dict[str, Any]] = []
    checked = 0
    for user_row in sample_user_rows:
        if len(samples) >= sample_count or checked >= 100:
            break
        checked += 1
        user_id = model._user_ids[user_row]
        recommendations = model.recommend_for_user(user_id)
        if recommendations.empty:
            continue
        history_size = int(user_history_sizes[user_row])
        recs = [
            {key: _json_value(value) for key, value in row.items()}
            for row in recommendations.to_dict(orient="records")
        ]
        # Intentionally omit user_id from every sample object.
        samples.append(
            {"user_history_size": history_size, "recommendations": recs}
        )

    report: dict[str, Any] = {
        "report_version": 1,
        "model": "personalized_item_based_collaborative_filtering",
        "result_type": "model outputs, not evaluation results",
        "dataset": {
            "review_rows": int(len(reviews)),
            "unique_user_count": int(reviews["user_id"].nunique(dropna=True)),
            "unique_parent_asin_product_count": int(
                reviews["parent_asin"].nunique(dropna=True)
            ),
            "unique_asin_count": int(reviews["asin"].nunique(dropna=True)),
            "unique_user_product_pair_count": diagnostics[
                "unique_user_product_pair_count"
            ],
            "duplicate_user_product_rows": diagnostics[
                "duplicate_user_product_rows"
            ],
            "null_user_id_rows": diagnostics["null_user_id_rows"],
            "null_parent_asin_rows": diagnostics["null_product_id_rows"],
            "null_rating_rows": diagnostics["null_rating_rows"],
            "invalid_rating_rows": diagnostics["invalid_rating_rows"],
            "rating_distribution": diagnostics["rating_distribution"],
            "interactions_per_user": _distribution_summary(per_user),
            "interactions_per_product": _distribution_summary(per_product),
            "duplicate_aggregation_policy": diagnostics["duplicate_policy"],
            "duplicate_rows_aggregated": diagnostics["duplicate_rows_aggregated"],
            "null_rating_rows_excluded": diagnostics["null_rating_rows"],
            "users_without_usable_interactions": diagnostics[
                "users_without_usable_interactions"
            ],
            "products_without_metadata": diagnostics["products_without_metadata"],
            "asin_and_parent_asin_are_distinct": True,
        },
        "diagnostics": diagnostics,
        "user_item_matrix": {
            "shape": diagnostics["matrix_shape"],
            "nonzero_entries": diagnostics["matrix_nnz"],
            "sparsity_percent": diagnostics["matrix_sparsity_percent"],
            "csr_storage_bytes": diagnostics["user_item_sparse_storage_bytes"],
        },
        "similarity": {
            **diagnostics["similarity_config"],
            "formula": "cosine(item rating vectors) * common_users / (common_users + similarity_shrinkage)",
            "item_neighbour_relationships_retained": diagnostics[
                "item_neighbour_relationships_retained"
            ],
            "sparse_graph_shape": diagnostics["item_similarity_matrix_shape"],
            "sparse_graph_nnz": diagnostics["item_similarity_matrix_nnz"],
            "sparse_graph_storage_bytes": diagnostics[
                "item_similarity_sparse_storage_bytes"
            ],
        },
        "memory_preflight": diagnostics["similarity_memory_preflight"],
        "users_with_sufficient_recommendation_history": diagnostics[
            "users_with_sufficient_history"
        ],
        "sample_recommendations": samples,
        "reproducibility": {
            "reviews_path": str(review_path),
            "reviews_sha256": _sha256(review_path),
            "metadata_path": str(metadata_path),
            "metadata_sha256": _sha256(metadata_path),
            "config_path": str(config_path),
            "config_sha256": _sha256(config_path),
        },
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
    diagnostics = report["diagnostics"]
    dataset = report["dataset"]
    matrix = report["user_item_matrix"]
    similarity = report["similarity"]
    memory = report["memory_preflight"]
    lines = [
        "# Collaborative filtering report",
        "",
        "These are personalized item-based collaborative filtering model outputs, not evaluation results.",
        "Sample user IDs are deliberately omitted.",
        "",
        "## Interaction data",
        "",
        f"- Review rows: {dataset['review_rows']:,}.",
        f"- Unique users: {dataset['unique_user_count']:,}.",
        f"- Unique `parent_asin` products: {dataset['unique_parent_asin_product_count']:,}.",
        f"- Unique `asin` values: {dataset['unique_asin_count']:,} (kept distinct from `parent_asin`).",
        f"- Unique user-product pairs: {dataset['unique_user_product_pair_count']:,}.",
        f"- Duplicate user-product excess rows: {dataset['duplicate_user_product_rows']:,}; aggregation: `{dataset['duplicate_aggregation_policy']}`.",
        f"- Null user IDs: {dataset['null_user_id_rows']:,}; null product IDs: {dataset['null_parent_asin_rows']:,}; null ratings: {dataset['null_rating_rows']:,}.",
        f"- Invalid non-null ratings: {dataset['invalid_rating_rows']:,}; null ratings excluded: {dataset['null_rating_rows_excluded']:,}.",
        f"- Rating distribution: `{json.dumps(dataset['rating_distribution'], sort_keys=True)}`.",
        f"- Interactions per user summary: `{json.dumps(dataset['interactions_per_user'], sort_keys=True)}`.",
        f"- Interactions per product summary: `{json.dumps(dataset['interactions_per_product'], sort_keys=True)}`.",
        f"- Users without usable interactions: {dataset['users_without_usable_interactions']:,}.",
        f"- Products without metadata: {dataset['products_without_metadata']:,}; these products remain valid candidates with null titles.",
        "",
        "## Sparse matrix and memory",
        "",
        f"- User-item matrix shape: `{matrix['shape']}`; nonzero entries: {matrix['nonzero_entries']:,}.",
        f"- Matrix sparsity: {matrix['sparsity_percent']:.8f}%.",
        f"- User-item CSR storage: {matrix['csr_storage_bytes']:,} bytes.",
        f"- Dense float32 user-item estimate: {memory['user_item_dense_float32_bytes']:,} bytes.",
        f"- Dense float32 full item-item estimate: {memory['full_item_item_dense_float32_bytes']:,} bytes.",
        f"- Blockwise size: {memory['block_size']} item rows; two dense-upper-bound block products would be {memory['two_block_products_dense_upper_bytes']:,} bytes.",
        f"- Similarity computation strategy: `{diagnostics['similarity_computation_strategy']}`.",
        f"- Item-neighbour graph retains {similarity['item_neighbour_relationships_retained']:,} directed relationships and uses {similarity['sparse_graph_storage_bytes']:,} CSR bytes.",
        "- Sparse preflight selects full sparse products when the conservative storage bound is below budget; otherwise it uses item-row blocks. No dense user-item or full item-item similarity matrix is built.",
        "",
        "## Similarity and scoring",
        "",
        f"- Parameters: `{json.dumps({key: similarity[key] for key in ('max_neighbors','min_common_users','similarity_shrinkage','top_n','min_user_history','similarity_block_size')}, sort_keys=True)}`.",
        f"- Similarity: {similarity['formula']}.",
        "- Candidate score: similarity-weighted mean of this user's ratings for neighbouring products; already-rated products are excluded.",
        "- Product catalog `average_rating`, `rating_number`, and review text are not inputs.",
        "",
        "## Sample recommendation outputs",
        "",
    ]
    if not report["sample_recommendations"]:
        lines.append("No sample users had positive retained neighbour evidence.")
    for sample_number, sample in enumerate(report["sample_recommendations"], start=1):
        lines += [
            f"### Sample user {sample_number} (history size {sample['user_history_size']})",
            "",
            "| Rank | parent_asin | Title | Recommendation score |",
            "|---:|---|---|---:|",
        ]
        for item in sample["recommendations"]:
            title = item["title"] if item["title"] is not None else "(missing title)"
            lines.append(
                f"| {item['rank']} | `{item['parent_asin']}` | {title} | {item['recommendation_score']:.6f} |"
            )
        lines.append("")
    lines += [
        "## Reproducibility",
        "",
        f"- Reviews SHA-256: `{report['reproducibility']['reviews_sha256']}`.",
        f"- Metadata SHA-256: `{report['reproducibility']['metadata_sha256']}`.",
        f"- Config SHA-256: `{report['reproducibility']['config_sha256']}`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/collaborative.json")
    args = parser.parse_args()
    report = generate_report(args.config)
    print(f"JSON report: {report['outputs']['json_report']}")
    print(
        f"reviews={report['dataset']['review_rows']:,}; "
        f"users={report['dataset']['unique_user_count']:,}; "
        f"products={report['dataset']['unique_parent_asin_product_count']:,}; "
        f"matrix={report['user_item_matrix']['shape']}; "
        f"neighbours={report['similarity']['item_neighbour_relationships_retained']:,}"
    )


if __name__ == "__main__":
    main()
