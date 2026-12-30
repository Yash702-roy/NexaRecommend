"""Model lifecycle and API-facing recommender operations."""

from __future__ import annotations

import json
import logging
import math
import os
from time import perf_counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from nexarecommend.api.exceptions import ResourceNotFoundError
from nexarecommend.recommenders.collaborative import CollaborativeFilteringRecommender
from nexarecommend.recommenders.content_based import ContentBasedRecommender
from nexarecommend.recommenders.hybrid import HybridRecommender
from nexarecommend.recommenders.popularity import PopularityRecommender
from nexarecommend.recommenders.svd import SVDRecommender

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class APISettings:
    root: Path
    reviews_path: Path
    metadata_path: Path
    popularity_config: Path
    content_config: Path
    collaborative_config: Path
    svd_config: Path
    hybrid_config: Path

    @classmethod
    def from_environment(cls) -> "APISettings":
        root = Path(os.getenv("NEXARECOMM_PROJECT_ROOT", Path(__file__).resolve().parents[3])).resolve()

        def resolve(env_name: str, default: str) -> Path:
            value = Path(os.getenv(env_name, default))
            return value.resolve() if value.is_absolute() else (root / value).resolve()

        return cls(
            root=root,
            reviews_path=resolve("NEXARECOMM_REVIEWS_PATH", "data/processed/reviews.parquet"),
            metadata_path=resolve("NEXARECOMM_METADATA_PATH", "data/processed/metadata.parquet"),
            popularity_config=resolve("NEXARECOMM_POPULARITY_CONFIG", "configs/popularity.json"),
            content_config=resolve("NEXARECOMM_CONTENT_CONFIG", "configs/content_based.json"),
            collaborative_config=resolve("NEXARECOMM_COLLABORATIVE_CONFIG", "configs/collaborative.json"),
            svd_config=resolve("NEXARECOMM_SVD_CONFIG", "configs/svd.json"),
            hybrid_config=resolve("NEXARECOMM_HYBRID_CONFIG", "configs/hybrid.json"),
        )


class RecommendationService:
    """Hold fitted models and expose small, typed operations to HTTP routes."""

    def __init__(
        self,
        *,
        popularity: Any = None,
        content: Any = None,
        collaborative: Any = None,
        svd: Any = None,
        hybrid: Any = None,
        known_user_ids: set[str] | None = None,
        startup_message: str | None = None,
        startup_timings: dict[str, float] | None = None,
    ) -> None:
        self.popularity = popularity
        self.content = content
        self.collaborative = collaborative
        self.svd = svd
        self.hybrid = hybrid
        self.known_user_ids = known_user_ids or set()
        self.startup_message = startup_message
        self.startup_timings_: dict[str, float] = dict(startup_timings or {})

    @property
    def models_loaded(self) -> bool:
        return all(
            model is not None and bool(getattr(model, "is_fitted", False))
            for model in (self.popularity, self.content, self.collaborative, self.svd, self.hybrid)
        )

    def load(self, settings: APISettings | None = None) -> "RecommendationService":
        """Read local processed files once and fit each model exactly once."""
        total_started = perf_counter()
        self.startup_timings_.clear()
        active_stage = "settings"
        try:
            settings = settings or APISettings.from_environment()
            missing = [str(path) for path in (settings.reviews_path, settings.metadata_path) if not path.is_file()]
            if missing:
                raise FileNotFoundError("Configured processed dataset files are missing")

            active_stage = "dataset loading"
            logger.info("Startup stage started: %s", active_stage)
            stage_started = perf_counter()
            try:
                reviews = pd.read_parquet(settings.reviews_path)
                metadata = pd.read_parquet(settings.metadata_path)
            except Exception:
                logger.exception("Startup stage failed: %s", active_stage)
                raise
            self._record_startup_stage(active_stage, stage_started)
            logger.info(
                "Loaded startup datasets: review_rows=%d metadata_rows=%d",
                len(reviews), len(metadata),
            )

            popularity = self._run_startup_stage(
                "popularity model fitting",
                lambda: PopularityRecommender.from_config(settings.popularity_config).fit(reviews, metadata),
            )
            content = self._run_startup_stage(
                "content-based model fitting",
                lambda: ContentBasedRecommender.from_config(settings.content_config).fit(metadata),
            )
            collaborative = self._run_startup_stage(
                "collaborative filtering fitting",
                lambda: CollaborativeFilteringRecommender.from_config(settings.collaborative_config).fit(reviews, metadata),
            )
            svd = self._run_startup_stage(
                "SVD model fitting",
                lambda: SVDRecommender.from_config(settings.svd_config).fit(reviews, metadata),
            )

            def initialize_hybrid() -> HybridRecommender:
                model = HybridRecommender.from_config(settings.hybrid_config)
                model.components = {
                    "popularity": popularity,
                    "content_based": content,
                    "collaborative": collaborative,
                    "svd": svd,
                }
                return model.fit(reviews, metadata)

            hybrid = self._run_startup_stage("hybrid initialization", initialize_hybrid)
            self.popularity = popularity
            self.content = content
            self.collaborative = collaborative
            self.svd = svd
            self.hybrid = hybrid
            self.known_user_ids = set(reviews["user_id"].dropna().astype(str).tolist())
            self.startup_message = None
            if not self.models_loaded:
                raise RuntimeError("A recommender did not enter its fitted state")
            return self
        except Exception:
            if active_stage == "settings":
                logger.exception("Startup stage failed: %s", active_stage)
            raise
        finally:
            total = perf_counter() - total_started
            self.startup_timings_["total"] = total
            logger.info("Startup timing: total duration %.3f seconds", total)

    def _run_startup_stage(self, name: str, operation: Any) -> Any:
        logger.info("Startup stage started: %s", name)
        started = perf_counter()
        try:
            result = operation()
        except Exception:
            logger.exception("Startup stage failed: %s", name)
            raise
        self._record_startup_stage(name, started)
        return result

    def _record_startup_stage(self, name: str, started: float) -> None:
        duration = perf_counter() - started
        self.startup_timings_[name] = duration
        logger.info("Startup stage completed: %s (%.3f seconds)", name, duration)

    def popular(self, limit: int) -> list[dict[str, Any]]:
        result = self.popularity.recommend(n=limit)
        return [
            {
                "product_id": str(row.parent_asin),
                "title": _optional_text(row.title),
                "score": _finite_float(row.popularity_score),
                "rank": int(row.rank),
            }
            for row in result.itertuples(index=False)
        ]

    def similar(self, parent_asin: str, limit: int) -> list[dict[str, Any]]:
        try:
            result = self.content.recommend_similar(parent_asin, n=limit)
        except KeyError as error:
            raise _not_found("Product not found") from error
        return [
            {
                "product_id": str(row.parent_asin),
                "title": _optional_text(row.title),
                "similarity": _finite_float(row.similarity),
                "rank": int(row.rank),
            }
            for row in result.itertuples(index=False)
        ]

    def personalized(self, user_id: str, limit: int) -> list[dict[str, Any]]:
        if user_id not in self.known_user_ids:
            raise _not_found("User not found")
        try:
            result = self.hybrid.recommend(user_id, n=limit, exclude_rated=True)
        except (KeyError, ValueError) as error:
            raise _not_found("User has no usable recommendation history") from error
        return [
            {
                "product_id": str(row.parent_asin),
                "title": _optional_text(row.title),
                "hybrid_score": _finite_float(row.hybrid_score),
                "rank": int(row.rank),
                "contributing_models": list(row.contributing_models),
            }
            for row in result.itertuples(index=False)
        ]

    def predict(self, user_id: str, parent_asin: str) -> dict[str, Any]:
        try:
            rating = float(self.svd.predict_rating(user_id, parent_asin))
        except (KeyError, ValueError) as error:
            raise _not_found("Prediction is unsupported for this user-product pair") from error
        if not math.isfinite(rating) or not 1.0 <= rating <= 5.0:
            raise RuntimeError("SVD returned a rating outside the valid 1-5 range")
        return {"user_id": user_id, "product_id": parent_asin, "predicted_rating": rating}


def _optional_text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)


def _finite_float(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError("A recommender returned a non-finite score")
    return result


def _not_found(detail: str) -> ResourceNotFoundError:
    return ResourceNotFoundError(detail)


def load_recommendation_service() -> RecommendationService:
    """Factory used by app lifespan; data files and model fitting are not import-time work."""
    return RecommendationService().load()
