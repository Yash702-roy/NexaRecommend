"""Run reproducible chronological ranking and rating evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from nexarecommend.evaluation.offline import (
    chronological_split,
    ranking_metrics,
    rating_prediction_metrics,
    validate_weight_grid,
)
from nexarecommend.recommenders.collaborative import CollaborativeFilteringRecommender
from nexarecommend.recommenders.content_based import ContentBasedRecommender
from nexarecommend.recommenders.hybrid import HybridRecommender
from nexarecommend.recommenders.popularity import PopularityRecommender
from nexarecommend.recommenders.svd import SVDRecommender


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def _batch_content_candidates(model: ContentBasedRecommender, sources: list[str], n: int, block_size: int = 64) -> dict[str, pd.DataFrame]:
    """Batch the existing sparse cosine queries without changing their outputs."""
    if not model.is_fitted or model.tfidf_matrix_ is None or model._catalog is None or model._row_by_parent_asin is None:
        raise RuntimeError("Content model must be fitted before candidate caching")
    unique_sources = list(dict.fromkeys(source for source in sources if source in model._row_by_parent_asin))
    cached: dict[str, pd.DataFrame] = {}
    empty = pd.DataFrame(columns=["rank", "parent_asin", "title", "similarity"])
    for source in unique_sources:
        cached[source] = empty.copy()
    for start in range(0, len(unique_sources), block_size):
        source_block = unique_sources[start : start + block_size]
        source_rows = [model._row_by_parent_asin[source] for source in source_block]
        similarities = (model.tfidf_matrix_[source_rows] @ model.tfidf_matrix_.T).tocsr()
        for local_index, source in enumerate(source_block):
            row = similarities.getrow(local_index)
            source_index = source_rows[local_index]
            keep = (row.indices != source_index) & (row.data > 0.0)
            if not np.any(keep):
                continue
            candidate_indices = row.indices[keep]
            result = model._catalog.iloc[candidate_indices][["parent_asin", "title"]].copy()
            result["similarity"] = row.data[keep].astype(float)
            result = result.sort_values(
                ["similarity", "parent_asin"], ascending=[False, True], kind="mergesort"
            ).head(n).reset_index(drop=True)
            result.insert(0, "rank", range(1, len(result) + 1))
            cached[source] = result[["rank", "parent_asin", "title", "similarity"]]
    return cached


class _CachedContentModel:
    """Delegate content model state while serving equivalent cached candidates."""

    def __init__(self, model: ContentBasedRecommender, cached: dict[str, pd.DataFrame]) -> None:
        self._model = model
        self._cached = cached

    @property
    def is_fitted(self) -> bool:
        return self._model.is_fitted

    def recommend_similar(self, parent_asin: str, n: int | None = None) -> pd.DataFrame:
        if parent_asin not in self._cached:
            return self._model.recommend_similar(parent_asin, n=n)
        limit = self._model.top_n if n is None else n
        return self._cached[parent_asin].head(limit).copy().reset_index(drop=True)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


def _sample_users(
    relevant: dict[str, set[str]],
    train_counts: pd.Series,
    limit: int,
    seed: int,
) -> list[str]:
    users = sorted(relevant)
    if len(users) <= limit:
        return users
    rng = np.random.default_rng(seed)
    groups: dict[str, list[str]] = {"one": [], "two_to_four": [], "five_plus": []}
    for user in users:
        count = int(train_counts.get(user, 0))
        groups["one" if count == 1 else "two_to_four" if count < 5 else "five_plus"].append(user)
    chosen: list[str] = []
    for members in groups.values():
        target = min(len(members), max(1, int(round(limit * len(members) / len(users)))))
        if target:
            chosen.extend(rng.choice(members, size=target, replace=False).tolist())
    chosen = list(dict.fromkeys(chosen))
    if len(chosen) > limit:
        chosen = sorted(rng.choice(chosen, size=limit, replace=False).tolist())
    elif len(chosen) < limit:
        remaining = sorted(set(users) - set(chosen))
        chosen.extend(rng.choice(remaining, size=min(limit - len(chosen), len(remaining)), replace=False).tolist())
    return sorted(chosen)


def _relevance(frame: pd.DataFrame, threshold: float) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {
        user: set() for user in frame.loc[frame.user_id.notna(), "user_id"].unique().tolist()
    }
    relevant = frame.loc[frame.rating >= threshold]
    for user, group in relevant.groupby("user_id", sort=False):
        result[user] = set(group.parent_asin.tolist())
    return result


def _recommendation_lists(
    frames: dict[str, pd.DataFrame], users: list[str], score_column: str, k: int
) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for user in users:
        frame = frames.get(user, pd.DataFrame())
        if frame.empty or score_column not in frame:
            result[user] = []
            continue
        available = frame.loc[frame[score_column].notna()].sort_values(
            [score_column, "parent_asin"], ascending=[False, True], kind="mergesort"
        )
        result[user] = available.parent_asin.head(k).tolist()
    return result


def _rank_weighted(frame: pd.DataFrame, weights: dict[str, float], fallback: bool, k: int) -> list[str]:
    if frame.empty:
        return []
    if fallback:
        ranked = frame.copy()
        ranked["_score"] = ranked["popularity_score"].fillna(0.0)
    else:
        ranked = frame.copy()
        ranked["_score"] = sum(
            ranked[column].fillna(0.0) * weights[name]
            for name, column in (
                ("popularity", "popularity_score"),
                ("content_based", "content_score"),
                ("collaborative", "collaborative_score"),
                ("svd", "svd_score"),
            )
        )
    ranked = ranked.sort_values(["_score", "parent_asin"], ascending=[False, True], kind="mergesort")
    return ranked.parent_asin.head(k).tolist()


def _user_candidate_diagnostics(
    user: str,
    frame: pd.DataFrame,
    relevant_products: set[str],
    tuned_weights: dict[str, float],
    fallback: bool,
    train_history_size: int,
) -> dict[str, Any]:
    """Explain candidate availability and top-K hits for one held-out user."""
    score_columns = {
        "popularity": "popularity_score",
        "content_based": "content_score",
        "collaborative": "collaborative_score",
        "svd": "svd_score",
    }
    candidate_sets: dict[str, set[str]] = {}
    rankings: dict[str, list[str]] = {}
    for name, column in score_columns.items():
        candidates = frame.loc[frame[column].notna(), "parent_asin"].tolist() if column in frame else []
        candidate_sets[name] = set(candidates)
        ranked = frame.loc[frame[column].notna()].sort_values(
            [column, "parent_asin"], ascending=[False, True], kind="mergesort"
        ) if column in frame else pd.DataFrame(columns=["parent_asin"])
        rankings[name] = ranked.parent_asin.head(20).tolist()
    candidate_sets["hybrid_baseline"] = set(frame.parent_asin.tolist()) if not frame.empty else set()
    candidate_sets["hybrid_tuned"] = candidate_sets["hybrid_baseline"]
    rankings["hybrid_baseline"] = (
        frame.sort_values(["hybrid_score", "parent_asin"], ascending=[False, True], kind="mergesort").parent_asin.head(20).tolist()
        if not frame.empty else []
    )
    rankings["hybrid_tuned"] = _rank_weighted(frame, tuned_weights, fallback, 20)
    details: dict[str, Any] = {}
    for name, candidates in candidate_sets.items():
        ranked = rankings[name]
        relevant_available = sorted(relevant_products & candidates)
        hit_lists = {str(k): [product for product in ranked[:k] if product in relevant_products] for k in (5, 10, 20)}
        details[name] = {
            "generated_candidate_count": len(candidates),
            "relevant_products_available_to_candidate_generator": relevant_available,
            "relevant_candidate_count": len(relevant_available),
            "relevant_products_in_top_k": hit_lists,
            "has_relevant_hit_in_top_k": {k: bool(items) for k, items in hit_lists.items()},
        }
    user_key = hashlib.sha256(str(user).encode("utf-8")).hexdigest()[:16]
    return {
        "sample_user_key": user_key,
        "train_history_size": int(train_history_size),
        "relevant_heldout_products": sorted(relevant_products),
        "models": details,
    }


def _summarize_user_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    model_names = ("popularity", "content_based", "collaborative", "svd", "hybrid_baseline", "hybrid_tuned")
    summary: dict[str, Any] = {}
    for name in model_names:
        users_with_candidate = sum(bool(row["models"][name]["relevant_products_available_to_candidate_generator"]) for row in rows)
        summary[name] = {
            "users_with_relevant_candidate": users_with_candidate,
            "relevant_candidate_user_rate": float(users_with_candidate / len(rows)) if rows else 0.0,
            "users_with_relevant_hit_at_k": {
                str(k): sum(row["models"][name]["has_relevant_hit_in_top_k"][str(k)] for row in rows)
                for k in (5, 10, 20)
            },
            "relevant_products_available_total": sum(row["models"][name]["relevant_candidate_count"] for row in rows),
        }
    return summary


def _collect(
    model: HybridRecommender,
    users: list[str],
    candidate_count: int,
    threshold: float,
    heldout: pd.DataFrame,
    weights: dict[str, float],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    results: dict[str, pd.DataFrame] = {}
    diagnostics: dict[str, Any] = {}
    for user in users:
        results[user] = model.recommend(user, n=candidate_count, exclude_rated=True)
        diagnostics[user] = dict(model.last_recommendation_diagnostics_)
    return results, diagnostics


def _metrics_for_partition(
    hybrid_frames: dict[str, pd.DataFrame],
    hybrid_diagnostics: dict[str, Any],
    users: list[str],
    relevance: dict[str, set[str]],
    catalog_size: int,
    ks: list[int],
    weight_candidates: dict[str, dict[str, float]],
) -> tuple[dict[str, Any], dict[str, dict[str, list[str]]]]:
    max_k = max(ks)
    rankings: dict[str, dict[str, list[str]]] = {}
    results: dict[str, Any] = {}
    column_for = {
        "popularity": "popularity_score",
        "content_based": "content_score",
        "collaborative": "collaborative_score",
        "svd": "svd_score",
    }
    for name, column in column_for.items():
        rankings[name] = _recommendation_lists(hybrid_frames, users, column, max_k)
        results[name] = ranking_metrics(rankings[name], {u: relevance.get(u, set()) for u in users}, catalog_size, ks)
    rankings["hybrid_baseline"] = {
        user: (hybrid_frames[user].sort_values(["hybrid_score", "parent_asin"], ascending=[False, True], kind="mergesort").parent_asin.head(max_k).tolist() if not hybrid_frames[user].empty else [])
        for user in users
    }
    results["hybrid_baseline"] = ranking_metrics(rankings["hybrid_baseline"], {u: relevance.get(u, set()) for u in users}, catalog_size, ks)
    for name, weights in weight_candidates.items():
        if name == "baseline":
            continue
        candidate_rankings: dict[str, list[str]] = {}
        for user in users:
            candidate_rankings[user] = _rank_weighted(
                hybrid_frames[user], weights,
                bool(hybrid_diagnostics.get(user, {}).get("fallback_used")), max_k,
            )
        rankings[f"hybrid_{name}"] = candidate_rankings
        results[f"hybrid_{name}"] = ranking_metrics(candidate_rankings, {u: relevance.get(u, set()) for u in users}, catalog_size, ks)
    return results, rankings


def _fit_models(
    config: dict[str, Any], root: Path, train: pd.DataFrame, metadata: pd.DataFrame
) -> tuple[dict[str, Any], HybridRecommender]:
    paths = {key: _resolve(root, value) for key, value in config["inputs"].items() if key.endswith("_config")}
    popularity = PopularityRecommender.from_config(paths["popularity_config"]).fit(train, metadata)
    content = ContentBasedRecommender.from_config(paths["content_config"]).fit(metadata)
    collaborative = CollaborativeFilteringRecommender.from_config(paths["collaborative_config"]).fit(train, metadata)
    svd = SVDRecommender.from_config(paths["svd_config"]).fit(train, metadata)
    hybrid = HybridRecommender.from_config(paths["hybrid_config"])
    hybrid.components = {
        "popularity": popularity,
        "content_based": content,
        "collaborative": collaborative,
        "svd": svd,
    }
    hybrid.content_sources_per_user = int(config["evaluation"]["content_sources_per_user"])
    hybrid.fit(train, metadata)
    return {"popularity": popularity, "content_based": content, "collaborative": collaborative, "svd": svd}, hybrid


def run_evaluation(config_path: str | Path = "configs/evaluation.json") -> dict[str, Any]:
    started = perf_counter()
    path = Path(config_path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    root = path.parent.parent
    reviews_path = _resolve(root, config["inputs"]["reviews"])
    metadata_path = _resolve(root, config["inputs"]["metadata"])
    reviews = pd.read_parquet(reviews_path, columns=["user_id", "parent_asin", "rating", "timestamp"])
    metadata = pd.read_parquet(metadata_path, columns=["parent_asin", "title"])
    train, validation, test, split_report = chronological_split(reviews, **config["split"])
    models, hybrid = _fit_models(config, root, train, metadata)
    evaluation = config["evaluation"]
    threshold = float(evaluation["relevance_threshold"])
    ks = [int(k) for k in evaluation["ks"]]
    validation_relevance = _relevance(validation, threshold)
    test_relevance = _relevance(test, threshold)
    train_counts = train.groupby("user_id").parent_asin.nunique()
    validation_users = _sample_users(validation_relevance, train_counts, int(evaluation["max_users_per_partition"]), int(evaluation["seed"]))
    test_users = _sample_users(test_relevance, train_counts, int(evaluation["max_users_per_partition"]), int(evaluation["seed"]) + 1)
    content_sources = [
        source
        for user in validation_users + test_users
        for source in hybrid._user_history.get(user, [])[: hybrid.content_sources_per_user]
    ]
    content_cache = _batch_content_candidates(
        models["content_based"],
        content_sources,
        hybrid.candidate_limits["content_based"],
    )
    hybrid.components["content_based"] = _CachedContentModel(models["content_based"], content_cache)
    candidate_count = sum(hybrid.candidate_limits.values()) + hybrid.candidate_limits["content_based"] * (hybrid.content_sources_per_user - 1)
    weight_candidates = validate_weight_grid(config["hybrid_weight_candidates"], list(hybrid.weights))

    all_frames: dict[str, dict[str, pd.DataFrame]] = {}
    all_diagnostics: dict[str, dict[str, Any]] = {}
    partition_metrics: dict[str, Any] = {}
    partition_rankings: dict[str, dict[str, dict[str, list[str]]]] = {}
    for partition_name, heldout, relevance, users in (
        ("validation", validation, validation_relevance, validation_users),
        ("test", test, test_relevance, test_users),
    ):
        frames, diagnostics = _collect(hybrid, users, candidate_count, threshold, heldout, hybrid.weights)
        all_frames[partition_name] = frames
        all_diagnostics[partition_name] = diagnostics
        metrics, rankings = _metrics_for_partition(
            frames, diagnostics, users, relevance,
            int(metadata.parent_asin.nunique()), ks,
            weight_candidates if partition_name == "validation" else {"baseline": weight_candidates["baseline"]},
        )
        partition_metrics[partition_name] = metrics
        partition_rankings[partition_name] = rankings

    validation_counts = {u: len(validation_relevance.get(u, set())) for u in validation_users}
    validation_relevant_users = sum(count > 0 for count in validation_counts.values())
    tuned_name: str | None = None
    tuning_report: dict[str, Any]
    minimum_validation_users = int(evaluation["minimum_validation_users_for_tuning"])
    validation_scores = {
        name: float(metrics["ndcg@10"])
        for name, metrics in partition_metrics["validation"].items()
        if name.startswith("hybrid_") or name == "hybrid_baseline"
    }
    if validation_relevant_users >= minimum_validation_users:
        tuned_name = sorted(validation_scores, key=lambda name: (-validation_scores[name], name))[0]
        tuned_weight_label = tuned_name.removeprefix("hybrid_")
        if tuned_weight_label == "baseline":
            selected_weights = weight_candidates["baseline"]
        else:
            selected_weights = weight_candidates[tuned_weight_label]
        tuning_report = {
            "status": "selected_on_validation",
            "selection_metric": "ndcg@10",
            "validation_relevant_users": validation_relevant_users,
            "minimum_required_validation_users": minimum_validation_users,
            "candidate_validation_ndcg@10": validation_scores,
            "selected_candidate": tuned_weight_label,
            "selected_weights": selected_weights,
            "test_used_for_selection": False,
        }
    else:
        selected_weights = weight_candidates["baseline"]
        tuning_report = {
            "status": "not_tuned_insufficient_validation_data",
            "selection_metric": "ndcg@10",
            "validation_relevant_users": validation_relevant_users,
            "minimum_required_validation_users": minimum_validation_users,
            "test_used_for_selection": False,
        }
    if tuned_name is None:
        selected_test_metrics = None
    elif tuned_name == "hybrid_baseline":
        selected_test_metrics = partition_metrics["test"]["hybrid_baseline"]
    else:
        selected_test_metrics = {
            user: _rank_weighted(
                all_frames["test"][user], selected_weights,
                bool(all_diagnostics["test"].get(user, {}).get("fallback_used")), max(ks),
            )
            for user in test_users
        }
        selected_test_metrics = ranking_metrics(
            selected_test_metrics,
            {user: test_relevance.get(user, set()) for user in test_users},
            int(metadata.parent_asin.nunique()),
            ks,
        )
        partition_metrics["test"]["hybrid_tuned"] = selected_test_metrics

    # Rating prediction is reported only for SVD's explicit predict_rating API.
    actual: list[float] = []
    predicted: list[float] = []
    unavailable_pairs = 0
    for user in test_users:
        heldout_user = test.loc[test.user_id == user]
        for row in heldout_user.itertuples(index=False):
            try:
                predicted.append(models["svd"].predict_rating(user, row.parent_asin))
                actual.append(float(row.rating))
            except (KeyError, ValueError):
                unavailable_pairs += 1
    rating_metrics = rating_prediction_metrics(actual, predicted)
    rating_metrics["unsupported_heldout_pairs"] = unavailable_pairs

    test_user_diagnostics = [
        _user_candidate_diagnostics(
            user,
            all_frames["test"][user],
            test_relevance.get(user, set()),
            selected_weights,
            bool(all_diagnostics["test"].get(user, {}).get("fallback_used")),
            int(train_counts.get(user, 0)),
        )
        for user in test_users
    ]

    users_without_train = int(reviews.user_id.nunique(dropna=True) - train.user_id.nunique(dropna=True))
    all_test_products = set(test.parent_asin.tolist())
    train_products = set(train.parent_asin.tolist())
    sampled_test_diag = all_diagnostics["test"]
    fallback_count = sum(bool(value.get("fallback_used")) for value in sampled_test_diag.values())
    cold_start = {
        "train_history_user_counts": {
            "one_interaction": int((train_counts == 1).sum()),
            "two_to_four_interactions": int(train_counts.between(2, 4).sum()),
            "five_or_more_interactions": int((train_counts >= 5).sum()),
            "users_without_usable_training_history_in_full_dataset": users_without_train,
        },
        "metadata_products_without_training_interactions": int(metadata.parent_asin.nunique() - len(train_products)),
        "distinct_test_products_without_training_interactions": int(len(all_test_products - train_products)),
        "test_products_unavailable_to_training_interaction_models": int(len(all_test_products - train_products)),
        "test_user_sample_size": len(test_users),
        "popularity_fallback_users_in_test_sample": fallback_count,
        "recommendation_coverage_at_20": {
            name: metrics.get("catalog_coverage", 0.0)
            for name, metrics in partition_metrics["test"].items()
        },
    }
    report = {
        "report_version": 1,
        "result_type": "measured offline evaluation; no claims of superiority beyond reported metrics",
        "dataset": {
            "review_rows": int(len(reviews)),
            "unique_users": int(reviews.user_id.nunique(dropna=True)),
            "unique_parent_asin_products": int(reviews.parent_asin.nunique(dropna=True)),
            "metadata_products": int(metadata.parent_asin.nunique()),
        },
        "split": split_report,
        "relevance": {"threshold": threshold, "rule": f"rating >= {threshold:g} is relevant", "users_without_relevant_test_items": "excluded from macro ranking metrics and counted"},
        "evaluation_sample": {
            "max_users_per_partition": int(evaluation["max_users_per_partition"]),
            "seed": int(evaluation["seed"]),
            "validation_users_evaluated": len(validation_users),
            "test_users_evaluated": len(test_users),
            "sampling_method": "seeded stratified sample across train-history groups among held-out users; users without relevant products remain sampled but are excluded from ranking averages",
        },
        "metrics": partition_metrics,
        "sampled_test_user_diagnostics": {
            "sampled_user_count": len(test_user_diagnostics),
            "summary": _summarize_user_diagnostics(test_user_diagnostics),
            "users": test_user_diagnostics,
        },
        "rating_prediction": {"model": "SVDRecommender", "metrics": rating_metrics, "other_models": "not reported because they do not expose an explicit held-out rating prediction interface"},
        "hybrid_tuning": {
            "baseline_weights": weight_candidates["baseline"],
            "weight_candidates": weight_candidates,
            "tuning": tuning_report,
            "selected_test_metrics": selected_test_metrics,
            "baseline_test_metrics": partition_metrics["test"].get("hybrid_baseline"),
        },
        "cold_start": cold_start,
        "model_training": {
            "models_fit": ["popularity", "content_based", "collaborative", "svd"],
            "hybrid_components_fit_on_training_partition_only": True,
            "metadata_usage": "full catalog metadata is used by the content model as available item attributes; review ratings are not used in content features",
            "training_row_count": int(len(train)),
        },
        "runtime_seconds": float(perf_counter() - started),
        "reproducibility": {
            "seed": int(evaluation["seed"]),
            "reviews_sha256": _digest(reviews_path),
            "metadata_sha256": _digest(metadata_path),
            "config_sha256": _digest(path),
        },
        "limitations": [
            "Only users with at least three distinct user-product pairs can populate train, validation, and test partitions.",
            "Ranking metrics are macro averages over the configured deterministic user sample, not every eligible user.",
            "Candidate-based recommendation models cannot rank products absent from their candidate generation support; unavailable test products are counted.",
            "Content uses full-catalog metadata, which is assumed available at recommendation time; it does not use held-out ratings.",
            "Weight selection is limited to the configured finite candidate grid and validation user sample.",
            "SVD rating predictions use its existing explicit predict_rating interface and only supported test pairs.",
        ],
    }
    outputs = {name: _resolve(root, value) for name, value in config["outputs"].items()}
    outputs["json_report"].parent.mkdir(parents=True, exist_ok=True)
    outputs["json_report"].write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    outputs["markdown_report"].write_text(render_markdown(report), encoding="utf-8")
    csv_rows = []
    for partition, models_result in partition_metrics.items():
        for model_name, metrics in models_result.items():
            for metric, value in metrics.items():
                if isinstance(value, (int, float)):
                    csv_rows.append({"partition": partition, "model": model_name, "metric": metric, "value": value})
    outputs["metrics_csv"].write_text(pd.DataFrame(csv_rows).to_csv(index=False), encoding="utf-8")
    outputs["effective_config"].write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Offline recommendation evaluation", "",
        "Measured model outputs from a chronological holdout. No superiority is claimed unless supported by the reported test metrics.", "",
        f"- Reviews: {report['dataset']['review_rows']:,}; users: {report['dataset']['unique_users']:,}; `parent_asin` products: {report['dataset']['unique_parent_asin_products']:,}.",
        f"- Split pairs: `{json.dumps(report['split']['partition_rows'], sort_keys=True)}`; users excluded for insufficient history: {report['split']['users_excluded_insufficient_history']:,}.",
        f"- Effective partition pair fractions: `{json.dumps(report['split']['partition_pair_fractions'], sort_keys=True)}`; short histories make these differ from the requested 80/10/10.",
        "- Histories shorter than 10 interactions cannot receive a literal 80/10/10 per-user split while retaining at least one validation and test pair. Each eligible user receives at least one pair in all three partitions; this produces the measured global proportions above.",
        f"- Ranking metric sample: validation {report['evaluation_sample']['validation_users_evaluated']:,}, test {report['evaluation_sample']['test_users_evaluated']:,}; relevant threshold: rating >= {report['relevance']['threshold']:g}.",
        "- Macro metrics omit users with no relevant products in the evaluated holdout; those users are counted.",
        "", "## Test ranking metrics", "",
        "| Model | Precision@5 | Recall@10 | NDCG@10 | MAP@10 | Precision@20 | Recall@20 | NDCG@20 | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in report["metrics"]["test"].items():
        lines.append(f"| {name} | {metrics['precision@5']:.6f} | {metrics['recall@10']:.6f} | {metrics['ndcg@10']:.6f} | {metrics['map@10']:.6f} | {metrics['precision@20']:.6f} | {metrics['recall@20']:.6f} | {metrics['ndcg@20']:.6f} | {metrics['catalog_coverage']:.6f} |")
    diagnostic_summary = report["sampled_test_user_diagnostics"]["summary"]
    lines.extend(["", "## Test candidate availability and hits", "", "The candidate-availability counts below show where held-out relevant products were lost. They distinguish unavailable products from candidates that ranked outside top K.", "", "| Candidate generator / ranking | Users with relevant candidate | Relevant-hit users @5 | @10 | @20 |", "|---|---:|---:|---:|---:|"])
    for name, stats in diagnostic_summary.items():
        hits = stats["users_with_relevant_hit_at_k"]
        lines.append(f"| {name} | {stats['users_with_relevant_candidate']} | {hits['5']} | {hits['10']} | {hits['20']} |")
    lines.extend(["", "Per-user relevant products, candidate intersections, candidate counts, and top-5/10/20 hits are available in `evaluation_report.json` under `sampled_test_user_diagnostics.users`.", ""])
    lines.extend(["", "## Hybrid tuning", "", f"- Tuning status: {report['hybrid_tuning']['tuning']['status']}.", f"- Baseline weights: `{json.dumps(report['hybrid_tuning']['baseline_weights'], sort_keys=True)}`.", f"- Validation candidates: `{json.dumps(report['hybrid_tuning']['tuning'].get('candidate_validation_ndcg@10', {}), sort_keys=True)}`.", f"- Selected candidate: {report['hybrid_tuning']['tuning'].get('selected_candidate', 'none')}.", f"- Baseline test NDCG@10: {report['hybrid_tuning']['baseline_test_metrics']['ndcg@10']:.6f}."])
    if report["hybrid_tuning"]["selected_test_metrics"] is not None:
        lines.append(f"- Tuned selected test NDCG@10: {report['hybrid_tuning']['selected_test_metrics']['ndcg@10']:.6f}.")
    lines.extend(["", "## Rating prediction", "", f"- SVD supported pairs: {report['rating_prediction']['metrics']['count']:,}; unsupported: {report['rating_prediction']['metrics']['unsupported_heldout_pairs']:,}; MAE: {report['rating_prediction']['metrics']['mae']:.6f}; RMSE: {report['rating_prediction']['metrics']['rmse']:.6f}.", "- Other recommenders have no explicit held-out rating prediction method, so no rating error is reported for them.", "", "## Cold start", "", f"- User history groups: `{json.dumps(report['cold_start']['train_history_user_counts'], sort_keys=True)}`.", f"- Metadata products without training interactions: {report['cold_start']['metadata_products_without_training_interactions']:,}.", f"- Test products absent from training interactions: {report['cold_start']['distinct_test_products_without_training_interactions']:,}.", f"- Popularity fallback used for {report['cold_start']['popularity_fallback_users_in_test_sample']:,} sampled test users.", "", "## Limitations", "", *[f"- {item}" for item in report["limitations"]], ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/evaluation.json")
    parser.add_argument("--mlflow", action="store_true", help="Log the completed evaluation to MLflow")
    parser.add_argument("--mlflow-experiment", help="Override the MLflow experiment name")
    args = parser.parse_args()
    report = run_evaluation(args.config)
    print(f"Evaluation report: reports/evaluation_report.json")
    print(f"Partitions: {report['split']['partition_rows']}")
    print(f"Evaluated validation/test users: {report['evaluation_sample']['validation_users_evaluated']}/{report['evaluation_sample']['test_users_evaluated']}")
    if args.mlflow:
        from nexarecommend.evaluation.mlflow_tracking import log_evaluation_runs

        config_path = Path(args.config).resolve()
        config = json.loads(config_path.read_text(encoding="utf-8"))
        root = config_path.parent.parent
        artifact_paths = {
            label: _resolve(root, value)
            for label, value in config["outputs"].items()
            if label in {"json_report", "markdown_report", "metrics_csv", "effective_config"}
        }
        run_ids = log_evaluation_runs(
            report,
            config,
            artifact_paths,
            root=root,
            experiment_name=args.mlflow_experiment,
        )
        print(f"MLflow runs: {', '.join(run_ids)}")


if __name__ == "__main__":
    main()
