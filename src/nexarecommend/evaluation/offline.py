"""Leakage-aware chronological splits and offline ranking metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd


REVIEW_COLUMNS = ["user_id", "parent_asin", "rating", "timestamp"]


def chronological_split(
    reviews: pd.DataFrame,
    *,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    min_interactions: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Aggregate user-product duplicates, then split each user's history by time.

    Aggregated rating is the arithmetic mean and the pair's timestamp is its
    latest timestamp. Ties are ordered by parent_asin. Users with fewer than
    ``min_interactions`` distinct pairs cannot populate all three partitions
    and are excluded from every partition.
    """
    missing = sorted(set(REVIEW_COLUMNS) - set(reviews.columns))
    if missing:
        raise ValueError(f"reviews are missing required columns: {missing}")
    fractions = (train_fraction, validation_fraction, test_fraction)
    if any(not np.isfinite(value) or value <= 0 for value in fractions):
        raise ValueError("split fractions must be finite and positive")
    if not np.isclose(sum(fractions), 1.0, rtol=0.0, atol=1e-9):
        raise ValueError("train, validation, and test fractions must sum to 1")
    if isinstance(min_interactions, bool) or not isinstance(min_interactions, int) or min_interactions < 3:
        raise ValueError("min_interactions must be an integer of at least 3")
    source = reviews[REVIEW_COLUMNS].copy()
    source = source.dropna(subset=REVIEW_COLUMNS)
    source["rating"] = pd.to_numeric(source["rating"], errors="raise")
    source["timestamp"] = pd.to_numeric(source["timestamp"], errors="raise")
    if not np.isfinite(source["rating"]).all() or not np.isfinite(source["timestamp"]).all():
        raise ValueError("rating and timestamp values must be finite")
    aggregated = (
        source.groupby(["user_id", "parent_asin"], as_index=False, sort=False)
        .agg(rating=("rating", "mean"), timestamp=("timestamp", "max"))
    )
    ordered = aggregated.sort_values(
        ["user_id", "timestamp", "parent_asin"], kind="mergesort"
    ).reset_index(drop=True)
    user_counts = ordered.groupby("user_id", sort=False).size()
    test_counts = np.maximum(1, np.floor(user_counts.to_numpy() * test_fraction).astype(int))
    validation_counts = np.maximum(1, np.floor(user_counts.to_numpy() * validation_fraction).astype(int))
    train_counts = user_counts.to_numpy() - validation_counts - test_counts
    sufficient = (user_counts.to_numpy() >= min_interactions) & (train_counts >= 1)
    eligible_counts = pd.Series(user_counts.to_numpy()[sufficient], index=user_counts.index[sufficient])
    eligible_train_counts = pd.Series(train_counts[sufficient], index=user_counts.index[sufficient])
    eligible_validation_counts = pd.Series(validation_counts[sufficient], index=user_counts.index[sufficient])
    user_positions = ordered.groupby("user_id", sort=False).cumcount().to_numpy()
    row_counts = ordered["user_id"].map(eligible_counts).to_numpy(dtype=float)
    row_train_counts = ordered["user_id"].map(eligible_train_counts).to_numpy(dtype=float)
    row_validation_counts = ordered["user_id"].map(eligible_validation_counts).to_numpy(dtype=float)
    eligible_rows = np.isfinite(row_counts)
    train_mask = eligible_rows & (user_positions < row_train_counts)
    validation_mask = eligible_rows & (user_positions >= row_train_counts) & (
        user_positions < row_train_counts + row_validation_counts
    )
    test_mask = eligible_rows & (user_positions >= row_train_counts + row_validation_counts)
    outputs = {
        "train": ordered.loc[train_mask].reset_index(drop=True),
        "validation": ordered.loc[validation_mask].reset_index(drop=True),
        "test": ordered.loc[test_mask].reset_index(drop=True),
    }
    sizes = eligible_counts.to_numpy()
    excluded_users = int(len(user_counts) - len(eligible_counts))
    pair_sets = {
        name: set(map(tuple, frame[["user_id", "parent_asin"]].itertuples(index=False, name=None)))
        for name, frame in outputs.items()
    }
    if (pair_sets["train"] & pair_sets["validation"]) or (pair_sets["train"] & pair_sets["test"]) or (pair_sets["validation"] & pair_sets["test"]):
        raise AssertionError("user-product pair leakage detected across partitions")
    report = {
        "input_review_rows": int(len(reviews)),
        "valid_review_rows": int(len(source)),
        "aggregated_user_product_pairs": int(len(aggregated)),
        "duplicate_rows_aggregated": int(len(source) - len(aggregated)),
        "users_with_sufficient_history": int(len(sizes)),
        "users_excluded_insufficient_history": int(excluded_users),
        "minimum_interactions": min_interactions,
        "requested_fractions": {"train": train_fraction, "validation": validation_fraction, "test": test_fraction},
        "partition_rows": {name: int(len(frame)) for name, frame in outputs.items()},
        "partition_pair_fractions": {
            name: float(len(frame) / max(1, sum(len(partition) for partition in outputs.values())))
            for name, frame in outputs.items()
        },
        "pair_leakage_detected": False,
        "timestamp_tie_break": "timestamp ascending, then parent_asin ascending",
        "duplicate_policy": "mean rating and maximum timestamp per user-parent_asin pair",
    }
    return outputs["train"], outputs["validation"], outputs["test"], report


def ranking_metrics(
    recommendations: Mapping[Any, Sequence[str]],
    relevant_items: Mapping[Any, set[str]],
    catalog_size: int,
    ks: Sequence[int] = (5, 10, 20),
) -> dict[str, Any]:
    """Compute macro Precision/Recall/NDCG/MAP and catalog coverage.

    Users without relevant held-out items are omitted from ranking macro
    averages and counted. Precision uses K as denominator even for short lists.
    AP@K divides by min(number of held-out relevant products, K).
    """
    if catalog_size < 0 or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("catalog_size must be non-negative and ks positive integers")
    users = list(relevant_items)
    eligible = [user for user in users if relevant_items[user]]
    excluded = len(users) - len(eligible)
    metrics: dict[str, Any] = {
        "users_evaluated": len(users),
        "users_with_relevant_test_items": len(eligible),
        "users_without_relevant_test_items_excluded": excluded,
        "catalog_coverage": 0.0,
        "unique_recommended_products": 0,
        "catalog_size": int(catalog_size),
    }
    all_recommended: set[str] = set()
    for values in recommendations.values():
        all_recommended.update(values)
    metrics["unique_recommended_products"] = len(all_recommended)
    metrics["catalog_coverage"] = float(len(all_recommended) / catalog_size) if catalog_size else 0.0
    for k in ks:
        precisions: list[float] = []
        recalls: list[float] = []
        ndcgs: list[float] = []
        average_precisions: list[float] = []
        for user in eligible:
            relevant = relevant_items[user]
            ranked = list(dict.fromkeys(recommendations.get(user, ())))[:k]
            hits = np.asarray([1.0 if item in relevant else 0.0 for item in ranked], dtype=float)
            hit_count = int(hits.sum())
            precisions.append(hit_count / k)
            recalls.append(hit_count / len(relevant))
            discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
            dcg = float(np.sum(hits * discounts))
            ideal_hits = min(len(relevant), k)
            idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_hits + 2))))
            ndcgs.append(dcg / idcg if idcg else 0.0)
            cumulative = np.cumsum(hits) / np.arange(1, len(hits) + 1)
            average_precisions.append(float(np.sum(cumulative * hits) / min(len(relevant), k)))
        for label, values in (("precision", precisions), ("recall", recalls), ("ndcg", ndcgs), ("map", average_precisions)):
            metrics[f"{label}@{k}"] = float(np.mean(values)) if values else 0.0
    return metrics


def rating_prediction_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, float | int]:
    """Calculate MAE and RMSE from paired legitimate rating predictions."""
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have equal lengths")
    if not actual:
        return {"count": 0, "mae": 0.0, "rmse": 0.0}
    errors = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    if not np.isfinite(errors).all():
        raise ValueError("rating predictions must be finite")
    return {"count": int(len(errors)), "mae": float(np.mean(np.abs(errors))), "rmse": float(np.sqrt(np.mean(errors**2)))}


def validate_weight_grid(weight_sets: Mapping[str, Mapping[str, float]], component_names: Sequence[str]) -> dict[str, dict[str, float]]:
    """Validate candidate hybrid weights without consulting any labels."""
    validated: dict[str, dict[str, float]] = {}
    for label, weights in weight_sets.items():
        if set(weights) != set(component_names):
            raise ValueError(f"weight set {label!r} must define exactly {sorted(component_names)}")
        values = {name: float(value) for name, value in weights.items()}
        if any(not np.isfinite(value) or value < 0 for value in values.values()) or not np.isclose(sum(values.values()), 1.0, atol=1e-9, rtol=0):
            raise ValueError(f"weight set {label!r} must be finite, non-negative, and sum to 1")
        validated[label] = values
    if not validated:
        raise ValueError("weight_sets must not be empty")
    return validated


def select_weights_on_validation(
    candidate_rankings: Mapping[str, Mapping[Any, Sequence[str]]],
    validation_relevance: Mapping[Any, set[str]],
    catalog_size: int,
) -> tuple[str | None, dict[str, float], dict[str, dict[str, Any]]]:
    """Select by validation NDCG@10 only; no relevant validation users means no tuning."""
    if not any(validation_relevance.values()):
        return None, {}, {}
    scores = {
        name: ranking_metrics(rankings, validation_relevance, catalog_size, ks=(10,))["ndcg@10"]
        for name, rankings in candidate_rankings.items()
    }
    selected = sorted(scores, key=lambda name: (-scores[name], name))[0]
    return selected, {"selection_metric": "ndcg@10", "selected_candidate": selected}, {
        name: {"ndcg@10": float(value)} for name, value in scores.items()
    }
