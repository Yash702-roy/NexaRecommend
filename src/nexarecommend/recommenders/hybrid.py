"""Configurable score-level hybrid over NexaRecommend's four recommenders."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_WEIGHTS = {
    "popularity": 0.15,
    "content_based": 0.25,
    "collaborative": 0.30,
    "svd": 0.30,
}
SCORE_COLUMNS = {
    "popularity": "popularity_score",
    "content_based": "similarity",
    "collaborative": "recommendation_score",
    "svd": "predicted_rating",
}
RESULT_COLUMNS = [
    "rank", "parent_asin", "title", "hybrid_score", "popularity_score",
    "content_score", "collaborative_score", "svd_score", "contributing_models",
]


class HybridRecommender:
    """Combine candidate-list normalized scores from independent recommenders.

    Pass component instances or use ``from_config``. ``fit`` trains only
    components that are not already fitted. Content scores are max-aggregated
    across a deterministic, bounded subset of a user's known parent ASINs.
    Missing component scores are omitted and the remaining weights are
    multiplied by its configured weight and summed. Missing component scores
    are omitted, not imputed as 0; consequently a single-model candidate cannot
    inherit that model's entire weight.
    """

    def __init__(
        self,
        components: Mapping[str, Any] | None = None,
        *,
        weights: Mapping[str, float] | None = None,
        candidate_limits: Mapping[str, int] | None = None,
        top_n: int = 10,
        exclude_rated: bool = True,
        content_sources_per_user: int = 20,
        normalization: str = "candidate_minmax",
        error_policy: str = "continue_and_record",
        popularity_fallback: bool = True,
    ) -> None:
        self.weights = self._validate_weights(weights or DEFAULT_WEIGHTS)
        self.candidate_limits = self._validate_candidate_limits(
            candidate_limits
            or {name: 100 for name in SCORE_COLUMNS}
        )
        for name, value in (("top_n", top_n), ("content_sources_per_user", content_sources_per_user)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if normalization != "candidate_minmax":
            raise ValueError("normalization must be 'candidate_minmax'")
        if error_policy != "continue_and_record":
            raise ValueError("error_policy must be 'continue_and_record'")
        if not isinstance(exclude_rated, bool) or not isinstance(popularity_fallback, bool):
            raise ValueError("exclude_rated and popularity_fallback must be booleans")
        unknown = set(components or {}) - set(SCORE_COLUMNS)
        if unknown:
            raise ValueError(f"Unknown component names: {sorted(unknown)}")
        self.components = dict(components or {})
        self.top_n = top_n
        self.exclude_rated = exclude_rated
        self.content_sources_per_user = content_sources_per_user
        self.normalization = normalization
        self.error_policy = error_policy
        self.popularity_fallback = popularity_fallback
        self.is_fitted = False
        self._user_history: dict[str, list[str]] = {}
        self.fit_diagnostics_: dict[str, Any] = {}
        self.last_recommendation_diagnostics_: dict[str, Any] = {}

    @staticmethod
    def _validate_weights(weights: Mapping[str, float]) -> dict[str, float]:
        if set(weights) != set(SCORE_COLUMNS):
            raise ValueError(f"weights must define exactly: {sorted(SCORE_COLUMNS)}")
        result: dict[str, float] = {}
        for name, value in weights.items():
            if isinstance(value, bool):
                raise ValueError("weights must be finite non-negative numbers")
            try:
                numeric = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError("weights must be finite non-negative numbers") from error
            if not np.isfinite(numeric) or numeric < 0:
                raise ValueError("weights must be finite non-negative numbers")
            result[name] = numeric
        if not np.isclose(sum(result.values()), 1.0, rtol=0.0, atol=1e-9):
            raise ValueError("weights must sum to 1")
        return result

    @staticmethod
    def _validate_candidate_limits(limits: Mapping[str, int]) -> dict[str, int]:
        if set(limits) != set(SCORE_COLUMNS):
            raise ValueError(f"candidate_limits must define exactly: {sorted(SCORE_COLUMNS)}")
        result = {}
        for name, value in limits.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("candidate limits must be positive integers")
            result[name] = value
        return result

    @classmethod
    def from_config(cls, config_path: str | Path) -> "HybridRecommender":
        """Construct components using the existing recommender config loaders."""
        from nexarecommend.recommenders.collaborative import CollaborativeFilteringRecommender
        from nexarecommend.recommenders.content_based import ContentBasedRecommender
        from nexarecommend.recommenders.popularity import PopularityRecommender
        from nexarecommend.recommenders.svd import SVDRecommender

        path = Path(config_path).resolve()
        config = json.loads(path.read_text(encoding="utf-8"))
        refs = config["component_configs"]
        classes = {
            "popularity": PopularityRecommender,
            "content_based": ContentBasedRecommender,
            "collaborative": CollaborativeFilteringRecommender,
            "svd": SVDRecommender,
        }
        components = {}
        for name, relative in refs.items():
            child = Path(relative)
            child_path = child if child.is_absolute() else path.parent.parent / child
            components[name] = classes[name].from_config(child_path)
        settings = dict(config["hybrid"])
        return cls(components, **settings)

    def fit(self, reviews: pd.DataFrame, metadata: pd.DataFrame) -> "HybridRecommender":
        """Fit any unfitted components and index observed user product history."""
        required = {"user_id", "parent_asin"}
        missing = sorted(required - set(reviews.columns))
        if missing:
            raise ValueError(f"Reviews are missing required columns: {missing}")
        if "parent_asin" not in metadata.columns:
            raise ValueError("Metadata is missing required identifier column 'parent_asin'")
        self._user_history = {}
        usable = reviews.loc[reviews["user_id"].notna() & reviews["parent_asin"].notna(), ["user_id", "parent_asin"]]
        unique_interactions = usable.drop_duplicates(
            ["user_id", "parent_asin"], keep="first", ignore_index=True
        )
        products = unique_interactions["parent_asin"].to_numpy(copy=False)
        user_positions = unique_interactions.groupby(
            "user_id", sort=False, observed=True
        ).indices
        self._user_history = {
            user_id: products[positions].tolist()
            for user_id, positions in user_positions.items()
        }

        errors: dict[str, str] = {}
        statuses: dict[str, str] = {}
        for name in SCORE_COLUMNS:
            model = self.components.get(name)
            if model is None:
                statuses[name] = "not_configured"
                continue
            try:
                if not bool(getattr(model, "is_fitted", False)):
                    if name == "content_based":
                        model.fit(metadata)
                    else:
                        model.fit(reviews, metadata)
                if not bool(getattr(model, "is_fitted", False)):
                    raise RuntimeError("component fit returned without fitted state")
                statuses[name] = "fitted" if name in errors else "ready"
            except Exception as error:  # component failures are surfaced in diagnostics
                statuses[name] = "fit_error"
                errors[name] = f"{type(error).__name__}: {error}"
        self.is_fitted = True
        self.fit_diagnostics_ = {
            "component_status": statuses,
            "component_fit_errors": errors,
            "review_rows_for_history": int(len(usable)),
            "users_with_history": int(len(self._user_history)),
            "content_history_selection": "first distinct parent_asin values in input row order, capped per request",
        }
        return self

    @staticmethod
    def _normalize(values: pd.Series) -> tuple[pd.Series, int]:
        numeric = pd.to_numeric(values, errors="coerce").astype(float)
        finite = np.isfinite(numeric.to_numpy())
        invalid = int((~finite).sum())
        result = pd.Series(np.nan, index=values.index, dtype=float)
        valid = numeric.loc[finite]
        if valid.empty:
            return result, invalid
        low, high = float(valid.min()), float(valid.max())
        if high == low:
            result.loc[valid.index] = 0.5
        else:
            result.loc[valid.index] = (valid - low) / (high - low)
        return result, invalid

    def recommend(
        self,
        user_id: str,
        n: int | None = None,
        exclude_rated: bool | None = None,
    ) -> pd.DataFrame:
        """Merge model candidate lists and compute per-item weighted scores."""
        if not self.is_fitted:
            raise RuntimeError("Call fit(reviews, metadata) before recommend")
        if n is None:
            n = self.top_n
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        if exclude_rated is None:
            exclude_rated = self.exclude_rated
        if not isinstance(exclude_rated, bool):
            raise ValueError("exclude_rated must be a boolean")
        history = self._user_history.get(user_id, [])
        excluded = set(history) if exclude_rated else set()
        diagnostics: dict[str, Any] = {
            "component_status": {}, "candidate_counts": {}, "invalid_score_counts": {},
            "component_errors": {}, "merged_unique_candidate_count": 0,
            "personalized_candidates_available": False, "fallback_used": False,
        }
        rows_by_model: dict[str, pd.DataFrame] = {}
        personalized_count = 0
        for name in SCORE_COLUMNS:
            model = self.components.get(name)
            if model is None or not bool(getattr(model, "is_fitted", False)):
                fit_error = self.fit_diagnostics_.get("component_fit_errors", {}).get(name)
                diagnostics["component_status"][name] = "fit_error" if fit_error else "unavailable"
                diagnostics["candidate_counts"][name] = 0
                if fit_error:
                    diagnostics["component_errors"][name] = fit_error
                continue
            try:
                limit = self.candidate_limits[name]
                invalid_content_scores = 0
                if name == "popularity":
                    result = model.recommend(n=limit, exclude_parent_asins=excluded)
                elif name == "content_based":
                    collected: dict[str, dict[str, Any]] = {}
                    sources = history[: self.content_sources_per_user]
                    for source in sources:
                        candidates = model.recommend_similar(source, n=limit)
                        for row in candidates.to_dict(orient="records"):
                            product = row["parent_asin"]
                            score = row.get("similarity")
                            if product in excluded or score is None:
                                continue
                            try:
                                finite_score = bool(np.isfinite(score))
                            except TypeError:
                                finite_score = False
                            if not finite_score:
                                invalid_content_scores += 1
                                continue
                            old = collected.get(product)
                            if old is None or score > old["similarity"]:
                                collected[product] = {"parent_asin": product, "title": row.get("title"), "similarity": score}
                    result = pd.DataFrame(list(collected.values()), columns=["parent_asin", "title", "similarity"])
                if name == "collaborative":
                    result = model.recommend_for_user(user_id, n=limit)
                elif name == "svd":
                    result = model.recommend(user_id, n=limit, exclude_rated=exclude_rated)
                score_col = SCORE_COLUMNS[name]
                if not isinstance(result, pd.DataFrame) or "parent_asin" not in result or score_col not in result:
                    raise ValueError(f"component output must contain parent_asin and {score_col}")
                clean = result.copy()
                clean = clean.loc[clean["parent_asin"].notna()]
                if exclude_rated:
                    clean = clean.loc[~clean["parent_asin"].isin(excluded)]
                clean = clean.drop_duplicates("parent_asin", keep="first")
                clean["_normalized"], invalid = self._normalize(clean[score_col])
                clean = clean.loc[clean["_normalized"].notna()]
                clean["_normalized"] = clean["_normalized"].clip(0.0, 1.0)
                rows_by_model[name] = clean
                diagnostics["invalid_score_counts"][name] = invalid + invalid_content_scores
                diagnostics["candidate_counts"][name] = int(len(clean))
                if name != "popularity":
                    personalized_count += len(clean)
                diagnostics["component_status"][name] = "available_with_candidates" if len(clean) else "available_no_candidates"
            except Exception as error:  # continue with remaining components; always record the reason
                diagnostics["component_status"][name] = "error"
                diagnostics["candidate_counts"][name] = 0
                diagnostics["component_errors"][name] = f"{type(error).__name__}: {error}"

        diagnostics["personalized_candidates_available"] = personalized_count > 0
        if personalized_count == 0 and self.popularity_fallback:
            popularity = self.components.get("popularity")
            if popularity is not None and bool(getattr(popularity, "is_fitted", False)):
                # Popularity is already gathered above; its source is explicitly labeled fallback.
                diagnostics["fallback_used"] = bool(rows_by_model.get("popularity", pd.DataFrame()).shape[0])

        candidates: dict[str, dict[str, Any]] = {}
        for name, frame in rows_by_model.items():
            score_col = SCORE_COLUMNS[name]
            for row in frame.to_dict(orient="records"):
                product = row["parent_asin"]
                item = candidates.setdefault(product, {"parent_asin": product, "title": pd.NA, "_scores": {}})
                title = row.get("title")
                if pd.notna(title) and pd.isna(item["title"]):
                    item["title"] = title
                item["_scores"][name] = float(row["_normalized"])
        diagnostics["merged_unique_candidate_count"] = len(candidates)
        output: list[dict[str, Any]] = []
        personalized_present = diagnostics["personalized_candidates_available"]
        for item in candidates.values():
            scores = item["_scores"]
            if diagnostics["fallback_used"] and not personalized_present:
                contribution = {"popularity_fallback": scores["popularity"]} if "popularity" in scores else {}
                score = contribution.get("popularity_fallback", 0.0)
                labels = ["popularity_fallback"] if contribution else []
            else:
                if not any(self.weights[name] > 0 for name in scores):
                    continue
                score = sum(self.weights[name] * scores[name] for name in scores)
                labels = [name for name in SCORE_COLUMNS if name in scores]
            output.append({
                "parent_asin": item["parent_asin"], "title": item["title"], "hybrid_score": float(score),
                "popularity_score": scores.get("popularity", np.nan),
                "content_score": scores.get("content_based", np.nan),
                "collaborative_score": scores.get("collaborative", np.nan),
                "svd_score": scores.get("svd", np.nan),
                "contributing_models": labels,
            })
        result = pd.DataFrame(output)
        if result.empty:
            result = pd.DataFrame(columns=RESULT_COLUMNS[1:])
        else:
            result = result.sort_values(["hybrid_score", "parent_asin"], ascending=[False, True], kind="mergesort").head(n).reset_index(drop=True)
            result.insert(0, "rank", range(1, len(result) + 1))
        self.last_recommendation_diagnostics_ = diagnostics
        return result.reindex(columns=RESULT_COLUMNS)
