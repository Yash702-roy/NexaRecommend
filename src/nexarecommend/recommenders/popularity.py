"""A deterministic Bayesian popularity recommender.

Pass training interactions to :meth:`PopularityRecommender.fit`. In an offline
evaluation, fit this model on the training partition only. Metadata aggregate
ratings are intentionally ignored because they may include held-out reviews.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import json

import numpy as np
import pandas as pd


class PopularityRecommender:
    """Rank products by a smoothed rating score and expose its evidence.

    The score is ``v / (v + m) * R + m / (v + m) * C``, where ``R`` is the
    product's mean training rating, ``v`` its training review count, ``C`` the
    global training rating mean, and ``m`` the configurable prior weight.
    Products are keyed by ``parent_asin``. Products without training reviews
    are not recommendable because this baseline has no interaction evidence.
    """

    def __init__(self, prior_weight: float = 10.0) -> None:
        if isinstance(prior_weight, bool):
            raise ValueError("prior_weight must be a finite number greater than zero")
        try:
            prior_weight = float(prior_weight)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "prior_weight must be a finite number greater than zero"
            ) from error
        if not np.isfinite(prior_weight) or prior_weight <= 0:
            raise ValueError("prior_weight must be a finite number greater than zero")
        self.prior_weight = float(prior_weight)
        self._catalog: pd.DataFrame | None = None
        self.global_mean_: float | None = None
        self.fit_diagnostics_: dict[str, int] | None = None

    @classmethod
    def from_config(cls, config_path: str | Path) -> "PopularityRecommender":
        """Create a model from a JSON configuration containing `prior_weight`."""
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if "prior_weight" not in config:
            raise ValueError("Popularity config must define prior_weight")
        return cls(prior_weight=config["prior_weight"])

    @property
    def is_fitted(self) -> bool:
        return self._catalog is not None

    def fit(
        self,
        training_reviews: pd.DataFrame,
        metadata: pd.DataFrame,
    ) -> "PopularityRecommender":
        """Fit only from supplied training reviews and attach catalog titles.

        `training_reviews` must contain `parent_asin` and `rating`. `metadata`
        must have one row per `parent_asin`; its aggregate rating fields are not
        read or used. Rows with missing keys or ratings are rejected so counts
        and scores have explicit meaning. Null ratings are excluded and counted
        in `fit_diagnostics_`; non-null non-numeric or out-of-range ratings are
        rejected. If every rating is null, fitting fails with the excluded count.
        """
        review_required = {"parent_asin", "rating"}
        metadata_required = {"parent_asin"}
        missing_reviews = sorted(review_required - set(training_reviews.columns))
        missing_metadata = sorted(metadata_required - set(metadata.columns))
        if missing_reviews:
            raise ValueError(f"Training reviews missing columns: {missing_reviews}")
        if missing_metadata:
            raise ValueError(f"Metadata missing columns: {missing_metadata}")
        if training_reviews.empty:
            raise ValueError("training_reviews must contain at least one interaction")
        missing_parent_count = int(training_reviews["parent_asin"].isna().sum())
        if missing_parent_count:
            raise ValueError("Training reviews contain null parent_asin values")
        missing_metadata_key_count = int(metadata["parent_asin"].isna().sum())
        if missing_metadata_key_count:
            raise ValueError("Metadata contains null parent_asin values")
        duplicate_metadata_key_count = int(metadata["parent_asin"].duplicated(keep=False).sum())
        if duplicate_metadata_key_count:
            raise ValueError("Metadata parent_asin values must be unique")

        missing_rating_mask = training_reviews["rating"].isna()
        missing_rating_count = int(missing_rating_mask.sum())
        rated_reviews = training_reviews.loc[~missing_rating_mask]
        if rated_reviews.empty:
            raise ValueError(
                "All training ratings are null; excluded missing-rating count="
                f"{missing_rating_count}"
            )
        numeric_ratings = pd.to_numeric(rated_reviews["rating"], errors="coerce")
        if numeric_ratings.isna().any() or not np.isfinite(numeric_ratings).all():
            raise ValueError("Training ratings must be finite numeric values")
        if not numeric_ratings.between(1.0, 5.0).all():
            raise ValueError("Training ratings must be between 1 and 5 inclusive")

        train = pd.DataFrame(
            {
                "parent_asin": rated_reviews["parent_asin"].to_numpy(),
                "rating": numeric_ratings.to_numpy(dtype=float),
            }
        )
        self.global_mean_ = float(train["rating"].mean())
        aggregates = (
            train.groupby("parent_asin", as_index=False, sort=False)
            .agg(average_rating=("rating", "mean"), interaction_count=("rating", "size"))
        )
        count = aggregates["interaction_count"].astype(float)
        aggregates["popularity_score"] = (
            count * aggregates["average_rating"] + self.prior_weight * self.global_mean_
        ) / (count + self.prior_weight)

        title_columns = ["parent_asin"]
        if "title" in metadata.columns:
            title_columns.append("title")
        catalog = aggregates.merge(
            metadata[title_columns],
            on="parent_asin",
            how="left",
            validate="one_to_one",
            sort=False,
        )
        if len(catalog) != len(aggregates):
            raise AssertionError("Metadata join changed the number of reviewed products")
        if "title" not in catalog.columns:
            catalog["title"] = pd.NA
        catalog = catalog.sort_values(
            ["popularity_score", "interaction_count", "parent_asin"],
            ascending=[False, False, True],
            kind="mergesort",
        ).reset_index(drop=True)
        self._catalog = catalog
        reviewed_parent_ids = set(aggregates["parent_asin"].tolist())
        metadata_parent_ids = set(metadata["parent_asin"].tolist())
        self.fit_diagnostics_ = {
            "training_review_rows_received": int(len(training_reviews)),
            "training_review_rows_used": int(len(rated_reviews)),
            "missing_rating_rows_excluded": missing_rating_count,
            "reviewed_product_count": int(len(reviewed_parent_ids)),
            "metadata_product_count": int(len(metadata_parent_ids)),
            "reviewed_products_without_metadata": int(
                len(reviewed_parent_ids - metadata_parent_ids)
            ),
            "metadata_products_without_training_reviews": int(
                len(metadata_parent_ids - reviewed_parent_ids)
            ),
            "recommendable_product_count": int(len(catalog)),
            "products_with_null_title_after_join": int(catalog["title"].isna().sum()),
            "metadata_null_parent_asin_rows": missing_metadata_key_count,
            "metadata_duplicate_parent_asin_rows": duplicate_metadata_key_count,
        }
        return self

    def recommend(
        self,
        n: int = 10,
        *,
        exclude_parent_asins: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Return the top ``n`` products, optionally excluding known products.

        Exclusion uses `parent_asin`, so callers should pass the user's known
        product history in that identifier space. The model itself is global
        and non-personalized; a new user receives the same popularity ranking.
        """
        if self._catalog is None:
            raise RuntimeError("Call fit(training_reviews, metadata) before recommend")
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        if isinstance(exclude_parent_asins, str):
            excluded = {exclude_parent_asins}
        else:
            excluded = set(exclude_parent_asins) if exclude_parent_asins is not None else set()
        result = self._catalog.loc[~self._catalog["parent_asin"].isin(excluded)].head(n).copy()
        result.insert(0, "rank", range(1, len(result) + 1))
        result["explanation"] = result.apply(
            lambda row: (
                f"Based on {int(row['interaction_count'])} training reviews, "
                f"with a {row['average_rating']:.1f}/5 average rating; "
                f"smoothed popularity score {row['popularity_score']:.2f}/5."
            ),
            axis=1,
        )
        return result[
            [
                "rank",
                "parent_asin",
                "title",
                "interaction_count",
                "average_rating",
                "popularity_score",
                "explanation",
            ]
        ].reset_index(drop=True)
