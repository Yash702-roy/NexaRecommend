"""Train configured TruncatedSVD and write reproducible diagnostics/examples."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nexarecommend.recommenders.svd import SVDRecommender


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _history_summary(counts: np.ndarray) -> dict[str, int | float]:
    return {
        "min": int(counts.min()),
        "median": float(np.median(counts)),
        "p90": float(np.quantile(counts, 0.9)),
        "p99": float(np.quantile(counts, 0.99)),
        "max": int(counts.max()),
    }


def _sample_users(model: SVDRecommender, top_n: int) -> list[dict[str, Any]]:
    history_counts = model._user_interaction_counts
    if history_counts is None:
        return []
    groups = [
        ("single_interaction", lambda count: count == 1),
        ("two_to_four_interactions", lambda count: 2 <= count <= 4),
        ("five_or_more_interactions", lambda count: count >= 5),
    ]
    samples: list[dict[str, Any]] = []
    for label, predicate in groups:
        indices = [
            index
            for index, count in enumerate(history_counts)
            if predicate(int(count))
        ]
        for user_row in indices[:100]:
            user_id = model._user_ids[user_row]
            recommendations = model.recommend(user_id, n=top_n)
            if recommendations.empty:
                continue
            sample_rows = [
                {key: _json_value(value) for key, value in row.items()}
                for row in recommendations.to_dict(orient="records")
            ]
            # Do not expose sampled user IDs in reports.
            samples.append(
                {
                    "history_group": label,
                    "history_size": int(history_counts[user_row]),
                    "recommendations": sample_rows,
                }
            )
            break
    return samples


def generate_report(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = config_path.resolve().parent.parent

    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else root / path

    reviews_path = resolve(config["inputs"]["reviews"])
    metadata_path = resolve(config["inputs"]["metadata"])
    reviews = pd.read_parquet(
        reviews_path, columns=["user_id", "asin", "parent_asin", "rating"]
    )
    metadata = pd.read_parquet(metadata_path)
    model = SVDRecommender.from_config(config_path).fit(reviews, metadata)
    diagnostics = model.fit_diagnostics_
    assert diagnostics is not None
    assert model.user_item_matrix_ is not None
    assert model.svd_ is not None

    user_history_counts = model._user_interaction_counts
    product_history_counts = model._product_interaction_counts
    assert user_history_counts is not None and product_history_counts is not None
    report: dict[str, Any] = {
        "report_version": 1,
        "model": "uncentered_truncated_svd_matrix_factorization",
        "result_type": "model outputs, not evaluation results",
        "method_note": "TruncatedSVD is uncentered sparse matrix factorization; it is not conventional centered-mean SVD or Surprise SVD.",
        "dataset": {
            "input_review_rows": diagnostics["input_review_rows"],
            "valid_interaction_rows_before_aggregation": diagnostics[
                "valid_interaction_rows_before_aggregation"
            ],
            "aggregated_interaction_count": diagnostics["aggregated_interaction_count"],
            "unique_user_count": diagnostics["unique_user_count"],
            "unique_parent_asin_product_count": diagnostics["unique_product_count"],
            "unique_asin_count": diagnostics["unique_asin_count"],
            "unique_user_product_pair_count": diagnostics[
                "unique_user_product_pair_count"
            ],
            "duplicate_user_product_rows": diagnostics["duplicate_user_product_rows"],
            "duplicate_rows_aggregated": diagnostics["duplicate_rows_aggregated"],
            "duplicate_policy": diagnostics["duplicate_policy"],
            "null_user_id_rows": diagnostics["null_user_id_rows"],
            "null_parent_asin_rows": diagnostics["null_parent_asin_rows"],
            "null_rating_rows": diagnostics["null_rating_rows"],
            "invalid_rating_rows": diagnostics["invalid_rating_rows"],
            "null_rows_excluded": diagnostics["null_rows_excluded"],
            "rating_distribution": diagnostics["rating_distribution"],
            "users_without_usable_interactions": diagnostics[
                "users_without_usable_interactions"
            ],
            "products_without_metadata": diagnostics["products_without_metadata"],
            "user_interactions": _history_summary(user_history_counts),
            "product_interactions": _history_summary(product_history_counts),
            "asin_and_parent_asin_are_distinct": True,
        },
        "matrix": {
            "shape": diagnostics["matrix_shape"],
            "nonzero_interactions": diagnostics["matrix_nnz"],
            "sparsity_percent": diagnostics["matrix_sparsity_percent"],
            "csr_storage_bytes": diagnostics["matrix_sparse_storage_bytes"],
            "dense_float32_bytes_avoided": int(
                diagnostics["matrix_shape"][0]
                * diagnostics["matrix_shape"][1]
                * np.dtype(np.float32).itemsize
            ),
        },
        "svd": {
            "requested_components": diagnostics["requested_components"],
            "actual_components": diagnostics["actual_components"],
            "random_state": model.random_state,
            "n_iter": model.n_iter,
            "explained_variance": diagnostics["explained_variance"],
            "explained_variance_ratio": diagnostics["explained_variance_ratio"],
            "explained_variance_ratio_sum": diagnostics[
                "explained_variance_ratio_sum"
            ],
            "training_duration_seconds": diagnostics["training_duration_seconds"],
            "user_factors_shape": diagnostics["user_factors_shape"],
            "product_factors_shape": diagnostics["product_factors_shape"],
            "factor_storage_bytes": diagnostics["factor_storage_bytes"],
            "global_prediction_offset_calibration": diagnostics[
                "global_prediction_offset_calibration"
            ],
            "global_prediction_offset": diagnostics["global_prediction_offset"],
        },
        "prediction_coverage": {
            "users_with_prediction_support": diagnostics[
                "users_with_prediction_support"
            ],
            "products_with_prediction_support": diagnostics[
                "products_with_prediction_support"
            ],
            "eligible_user_product_pair_combinations": diagnostics[
                "supported_user_product_prediction_pairs"
            ],
            "minimum_user_interactions": model.min_user_interactions,
            "minimum_product_interactions": model.min_product_interactions,
            "prediction_clipping_enabled": model.clip_predictions,
        },
        "sample_recommendations": _sample_users(model, model.top_n),
        "limitations": [
            "Unknown users and products have no latent factors and are not assigned fallback predictions.",
            "Users with one interaction are supported by the configured default but their latent factors are weakly informed.",
            "Products without observed interactions cannot receive latent factors.",
            "These samples are model outputs, not evaluation results.",
        ],
        "reproducibility": {
            "reviews_path": str(reviews_path),
            "reviews_sha256": _sha256(reviews_path),
            "metadata_path": str(metadata_path),
            "metadata_sha256": _sha256(metadata_path),
            "config_path": str(config_path),
            "config_sha256": _sha256(config_path),
        },
        "outputs": {
            "json_report": str(config["outputs"]["json_report"]),
            "markdown_report": str(config["outputs"]["markdown_report"]),
        },
    }
    json_path = resolve(config["outputs"]["json_report"])
    markdown_path = resolve(config["outputs"]["markdown_report"])
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return report


def _markdown(report: dict[str, Any]) -> str:
    dataset = report["dataset"]
    matrix = report["matrix"]
    svd = report["svd"]
    coverage = report["prediction_coverage"]
    lines = [
        "# SVD matrix factorization report",
        "",
        "These are model outputs, not evaluation results.",
        "TruncatedSVD is uncentered sparse matrix factorization, not conventional centered-mean SVD and not Surprise SVD.",
        "",
        "## Data and quality",
        "",
        f"- Input review rows: {dataset['input_review_rows']:,}.",
        f"- Valid rows before duplicate aggregation: {dataset['valid_interaction_rows_before_aggregation']:,}.",
        f"- Aggregated interactions: {dataset['aggregated_interaction_count']:,}.",
        f"- Unique users: {dataset['unique_user_count']:,}; unique `parent_asin` products: {dataset['unique_parent_asin_product_count']:,}.",
        f"- Unique `asin` values: {dataset['unique_asin_count']:,}; it remains distinct from `parent_asin`.",
        f"- Unique user-product pairs: {dataset['unique_user_product_pair_count']:,}; duplicate excess rows: {dataset['duplicate_user_product_rows']:,}; policy: `{dataset['duplicate_policy']}`.",
        f"- Null user IDs: {dataset['null_user_id_rows']:,}; null product IDs: {dataset['null_parent_asin_rows']:,}; null ratings: {dataset['null_rating_rows']:,}; invalid ratings: {dataset['invalid_rating_rows']:,}.",
        f"- Rating distribution: `{json.dumps(dataset['rating_distribution'], sort_keys=True)}`.",
        f"- Users without usable interactions: {dataset['users_without_usable_interactions']:,}; products without metadata: {dataset['products_without_metadata']:,}.",
        f"- User history summary: `{json.dumps(dataset['user_interactions'], sort_keys=True)}`.",
        f"- Product history summary: `{json.dumps(dataset['product_interactions'], sort_keys=True)}`.",
        "",
        "## Sparse matrix and factorization",
        "",
        f"- User-item matrix: `{matrix['shape']}`; nonzeros: {matrix['nonzero_interactions']:,}; sparsity: {matrix['sparsity_percent']:.8f}%.",
        f"- CSR storage: {matrix['csr_storage_bytes']:,} bytes; equivalent dense float32 allocation avoided: {matrix['dense_float32_bytes_avoided']:,} bytes.",
        f"- Requested/actual components: {svd['requested_components']}/{svd['actual_components']}.",
        f"- Explained variance ratio sum: {svd['explained_variance_ratio_sum']:.8f}.",
        f"- Global output offset calibration: {svd['global_prediction_offset_calibration']}; offset: {svd['global_prediction_offset']:.8f}. This calibrates the mean reconstructed observed training rating and does not center the input matrix.",
        f"- Training duration: {svd['training_duration_seconds']:.3f} seconds.",
        f"- Dense factor storage: {svd['factor_storage_bytes']:,} bytes (user factors {svd['user_factors_shape']}, product factors {svd['product_factors_shape']}).",
        "",
        "## Prediction coverage",
        "",
        f"- Users with prediction support: {coverage['users_with_prediction_support']:,}.",
        f"- Products with prediction support: {coverage['products_with_prediction_support']:,}.",
        f"- Eligible Cartesian user-product combinations by configured support thresholds: {coverage['eligible_user_product_pair_combinations']:,}.",
        f"- Prediction clipping to [1, 5]: {coverage['prediction_clipping_enabled']}.",
        "",
        "## Example recommendations",
        "",
        "Sample user IDs are omitted. Examples are model outputs, not evaluation results.",
        "",
    ]
    if not report["sample_recommendations"]:
        lines.append("No sample users had eligible recommendations.")
    for sample in report["sample_recommendations"]:
        lines += [
            f"### {sample['history_group'].replace('_', ' ').title()} (history size {sample['history_size']})",
            "",
            "| Rank | parent_asin | Title | Predicted rating |",
            "|---:|---|---|---:|",
        ]
        for item in sample["recommendations"]:
            title = item["title"] if item["title"] is not None else "(missing title)"
            lines.append(
                f"| {item['rank']} | `{item['parent_asin']}` | {title} | {item['predicted_rating']:.6f} |"
            )
        lines.append("")
    lines += [
        "## Limitations",
        "",
        *[f"- {limitation}" for limitation in report["limitations"]],
        "",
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
    parser.add_argument("--config", default="configs/svd.json")
    args = parser.parse_args()
    report = generate_report(args.config)
    print(f"JSON report: {report['outputs']['json_report']}")
    print(
        f"matrix={report['matrix']['shape']}; "
        f"interactions={report['matrix']['nonzero_interactions']:,}; "
        f"components={report['svd']['actual_components']}; "
        f"explained_variance_ratio_sum={report['svd']['explained_variance_ratio_sum']:.6f}"
    )


if __name__ == "__main__":
    main()
