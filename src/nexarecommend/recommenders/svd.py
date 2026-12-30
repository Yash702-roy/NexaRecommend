"""Sparse-matrix TruncatedSVD rating prediction and recommendations."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


class SVDRecommender:
    """Personalized rating predictions from uncentered TruncatedSVD factors.

    The sparse user-item rating matrix ``R`` is approximated by
    ``U_k * V_k`` where ``U_k`` is returned by ``TruncatedSVD.transform`` and
    ``V_k`` is ``components_``. This is uncentered truncated factorization,
    not conventional mean-centered SVD and not Surprise's SVD algorithm. A
    scalar output offset can calibrate the mean reconstruction on observed
    training entries; it does not center the matrix supplied to TruncatedSVD.
    """

    def __init__(
        self,
        *,
        n_components: int = 32,
        random_state: int = 42,
        duplicate_policy: str = "mean",
        top_n: int = 10,
        clip_predictions: bool = True,
        calibrate_global_offset: bool = True,
        min_user_interactions: int = 1,
        min_product_interactions: int = 1,
        n_iter: int = 5,
    ) -> None:
        if isinstance(n_components, bool) or not isinstance(n_components, int) or n_components < 1:
            raise ValueError("n_components must be a positive integer")
        if isinstance(random_state, bool) or not isinstance(random_state, int):
            raise ValueError("random_state must be an integer")
        if duplicate_policy not in {"mean", "median"}:
            raise ValueError("duplicate_policy must be 'mean' or 'median'")
        for name, value in (
            ("top_n", top_n),
            ("min_user_interactions", min_user_interactions),
            ("min_product_interactions", min_product_interactions),
            ("n_iter", n_iter),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(clip_predictions, bool):
            raise ValueError("clip_predictions must be a boolean")
        if not isinstance(calibrate_global_offset, bool):
            raise ValueError("calibrate_global_offset must be a boolean")

        self.n_components = n_components
        self.random_state = random_state
        self.duplicate_policy = duplicate_policy
        self.top_n = top_n
        self.clip_predictions = clip_predictions
        self.calibrate_global_offset = calibrate_global_offset
        self.min_user_interactions = min_user_interactions
        self.min_product_interactions = min_product_interactions
        self.n_iter = n_iter
        self.svd_: TruncatedSVD | None = None
        self.user_item_matrix_: csr_matrix | None = None
        self.user_factors_: np.ndarray | None = None
        self.fit_diagnostics_: dict[str, Any] | None = None
        self._user_ids: list[str] = []
        self._product_ids: list[str] = []
        self._user_to_row: dict[str, int] = {}
        self._product_to_col: dict[str, int] = {}
        self._known_user_ids: set[str] = set()
        self._catalog: pd.DataFrame | None = None
        self._user_interaction_counts: np.ndarray | None = None
        self._product_interaction_counts: np.ndarray | None = None

    @classmethod
    def from_config(cls, config_path: str | Path) -> "SVDRecommender":
        """Create an SVD model from the `model` section of JSON config."""
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        settings = config["model"]
        return cls(**settings)

    @property
    def is_fitted(self) -> bool:
        return (
            self.svd_ is not None
            and self.user_item_matrix_ is not None
            and self.user_factors_ is not None
            and self._catalog is not None
        )

    def fit(self, reviews: pd.DataFrame, metadata: pd.DataFrame) -> "SVDRecommender":
        """Aggregate, validate, and factorize a sparse user-item rating matrix."""
        self._clear_fitted_state()
        required = {"user_id", "parent_asin", "rating"}
        missing = sorted(required - set(reviews.columns))
        if missing:
            raise ValueError(f"Reviews are missing required columns: {missing}")
        if "parent_asin" not in metadata.columns:
            raise ValueError("Metadata is missing required identifier column 'parent_asin'")

        metadata_null_key_rows = int(metadata["parent_asin"].isna().sum())
        metadata_valid = metadata.loc[metadata["parent_asin"].notna()]
        metadata_duplicate_rows = int(
            metadata_valid["parent_asin"].duplicated(keep=False).sum()
        )
        if metadata_duplicate_rows:
            raise ValueError(
                f"Metadata contains {metadata_duplicate_rows} rows with duplicate parent_asin values"
            )

        row_count = len(reviews)
        null_user_rows = int(reviews["user_id"].isna().sum())
        null_product_rows = int(reviews["parent_asin"].isna().sum())
        null_rating_rows = int(reviews["rating"].isna().sum())
        null_rows_excluded = int(
            (
                reviews["user_id"].isna()
                | reviews["parent_asin"].isna()
                | reviews["rating"].isna()
            ).sum()
        )
        all_users = sorted(reviews.loc[reviews["user_id"].notna(), "user_id"].unique().tolist())
        all_products = sorted(
            reviews.loc[reviews["parent_asin"].notna(), "parent_asin"].unique().tolist()
        )
        self._known_user_ids = set(all_users)

        pair_rows = reviews.loc[
            reviews["user_id"].notna() & reviews["parent_asin"].notna(),
            ["user_id", "parent_asin"],
        ]
        unique_pair_count = int(pair_rows.drop_duplicates().shape[0])
        duplicate_pair_rows = int(len(pair_rows) - unique_pair_count)

        numeric_ratings = pd.to_numeric(reviews["rating"], errors="coerce")
        finite = np.isfinite(numeric_ratings.fillna(0).to_numpy(dtype=float))
        in_range = numeric_ratings.between(1.0, 5.0).fillna(False).to_numpy()
        invalid_mask = reviews["rating"].notna().to_numpy() & ~(finite & in_range)
        invalid_rating_rows = int(np.count_nonzero(invalid_mask))
        valid_rating_mask = reviews["rating"].notna().to_numpy() & ~invalid_mask
        distribution = numeric_ratings.loc[valid_rating_mask].value_counts().sort_index()
        rating_distribution = {
            str(float(rating)): int(count) for rating, count in distribution.items()
        }
        self.fit_diagnostics_ = {
            "input_review_rows": int(row_count),
            "unique_user_count": int(len(all_users)),
            "unique_product_count": int(len(all_products)),
            "unique_asin_count": int(reviews["asin"].nunique(dropna=True))
            if "asin" in reviews.columns
            else None,
            "unique_user_product_pair_count": unique_pair_count,
            "duplicate_user_product_rows": duplicate_pair_rows,
            "null_user_id_rows": null_user_rows,
            "null_parent_asin_rows": null_product_rows,
            "null_rating_rows": null_rating_rows,
            "null_rows_excluded": null_rows_excluded,
            "invalid_rating_rows": invalid_rating_rows,
            "rating_distribution": rating_distribution,
            "duplicate_policy": self.duplicate_policy,
        }
        if invalid_rating_rows:
            raise ValueError(
                f"Found {invalid_rating_rows} non-null ratings that are non-numeric, "
                "non-finite, or outside the valid 1-5 range"
            )

        usable_mask = (
            reviews["user_id"].notna()
            & reviews["parent_asin"].notna()
            & reviews["rating"].notna()
        )
        usable = pd.DataFrame(
            {
                "user_id": reviews.loc[usable_mask, "user_id"].to_numpy(),
                "parent_asin": reviews.loc[usable_mask, "parent_asin"].to_numpy(),
                "rating": numeric_ratings.loc[usable_mask].to_numpy(dtype=np.float32),
            }
        )
        if usable.empty:
            raise ValueError("No usable user-product ratings remain after null handling")

        grouped = usable.groupby(["user_id", "parent_asin"], sort=True)["rating"]
        interactions = (
            grouped.mean().reset_index()
            if self.duplicate_policy == "mean"
            else grouped.median().reset_index()
        )
        interactions["rating"] = interactions["rating"].astype(np.float32)
        self._user_ids = sorted(interactions["user_id"].unique().tolist())
        self._product_ids = sorted(interactions["parent_asin"].unique().tolist())
        self._user_to_row = {value: index for index, value in enumerate(self._user_ids)}
        self._product_to_col = {value: index for index, value in enumerate(self._product_ids)}
        row_indices = interactions["user_id"].map(self._user_to_row).to_numpy(dtype=np.int32)
        col_indices = interactions["parent_asin"].map(self._product_to_col).to_numpy(dtype=np.int32)
        matrix = csr_matrix(
            (interactions["rating"].to_numpy(dtype=np.float32), (row_indices, col_indices)),
            shape=(len(self._user_ids), len(self._product_ids)),
            dtype=np.float32,
        )
        matrix.sort_indices()
        if matrix.nnz == 0:
            raise ValueError("No nonzero interactions are available for matrix factorization")
        max_components = min(matrix.shape) - 1
        if self.n_components > max_components:
            raise ValueError(
                f"n_components={self.n_components} is incompatible with matrix shape "
                f"{matrix.shape}; use a value from 1 to {max_components}"
            )

        started = perf_counter()
        svd = TruncatedSVD(
            n_components=self.n_components,
            algorithm="randomized",
            n_iter=self.n_iter,
            random_state=self.random_state,
        )
        user_factors = svd.fit_transform(matrix)
        raw_reconstruction_sum = 0.0
        matrix_coo = matrix.tocoo(copy=False)
        chunk_size = 65_536
        for start in range(0, matrix.nnz, chunk_size):
            stop = min(start + chunk_size, matrix.nnz)
            user_block = user_factors[matrix_coo.row[start:stop]]
            product_block = svd.components_[:, matrix_coo.col[start:stop]].T
            raw_reconstruction_sum += float(
                np.einsum("ij,ij->i", user_block, product_block, optimize=True).sum()
            )
        raw_observed_mean = raw_reconstruction_sum / matrix.nnz
        prediction_offset = (
            float(matrix.data.mean() - raw_observed_mean)
            if self.calibrate_global_offset
            else 0.0
        )
        training_duration = perf_counter() - started

        user_counts = np.diff(matrix.indptr).astype(np.int64, copy=False)
        product_counts = np.asarray(matrix.getnnz(axis=0)).ravel().astype(np.int64, copy=False)
        title_map = (
            dict(zip(metadata_valid["parent_asin"], metadata_valid["title"]))
            if "title" in metadata_valid.columns
            else {}
        )
        catalog = pd.DataFrame(
            {
                "parent_asin": self._product_ids,
                "title": [title_map.get(product_id, pd.NA) for product_id in self._product_ids],
            }
        )

        matrix_bytes = int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
        factor_bytes = int(user_factors.nbytes + svd.components_.nbytes)
        predictable_users = int(np.count_nonzero(user_counts >= self.min_user_interactions))
        predictable_products = int(
            np.count_nonzero(product_counts >= self.min_product_interactions)
        )
        self.svd_ = svd
        self.user_item_matrix_ = matrix
        self.user_factors_ = user_factors
        self._catalog = catalog
        self._user_interaction_counts = user_counts
        self._product_interaction_counts = product_counts
        self.prediction_offset_ = prediction_offset
        self.fit_diagnostics_.update(
            {
                "valid_interaction_rows_before_aggregation": int(len(usable)),
                "aggregated_interaction_count": int(matrix.nnz),
                "duplicate_rows_aggregated": int(len(usable) - matrix.nnz),
                "users_with_usable_interactions": int(matrix.shape[0]),
                "products_with_usable_interactions": int(matrix.shape[1]),
                "users_without_usable_interactions": int(len(all_users) - matrix.shape[0]),
                "products_without_metadata": int(
                    len(set(self._product_ids) - set(metadata_valid["parent_asin"].tolist()))
                ),
                "matrix_shape": [int(matrix.shape[0]), int(matrix.shape[1])],
                "matrix_nnz": int(matrix.nnz),
                "matrix_sparsity_percent": float(
                    100 * (1 - matrix.nnz / (matrix.shape[0] * matrix.shape[1]))
                ),
                "matrix_sparse_storage_bytes": matrix_bytes,
                "requested_components": int(self.n_components),
                "actual_components": int(svd.components_.shape[0]),
                "explained_variance": svd.explained_variance_.astype(float).tolist(),
                "explained_variance_ratio": svd.explained_variance_ratio_.astype(float).tolist(),
                "explained_variance_ratio_sum": float(
                    np.sum(svd.explained_variance_ratio_)
                ),
                "training_duration_seconds": float(training_duration),
                "user_factors_shape": [int(user_factors.shape[0]), int(user_factors.shape[1])],
                "product_factors_shape": [
                    int(svd.components_.shape[0]), int(svd.components_.shape[1])
                ],
                "factor_storage_bytes": factor_bytes,
                "users_with_prediction_support": predictable_users,
                "products_with_prediction_support": predictable_products,
                "supported_user_product_prediction_pairs": int(
                    predictable_users * predictable_products
                ),
                "prediction_clipping_enabled": self.clip_predictions,
                "prediction_clip_range": [1.0, 5.0] if self.clip_predictions else None,
                "global_prediction_offset_calibration": self.calibrate_global_offset,
                "global_prediction_offset": float(prediction_offset),
                "min_user_interactions": self.min_user_interactions,
                "min_product_interactions": self.min_product_interactions,
                "metadata_null_parent_asin_rows": metadata_null_key_rows,
                "metadata_duplicate_parent_asin_rows": metadata_duplicate_rows,
            }
        )
        return self

    def _require_prediction_support(self, user_id: str, parent_asin: str) -> tuple[int, int]:
        if not self.is_fitted:
            raise RuntimeError("Call fit(reviews, metadata) before prediction")
        if user_id not in self._known_user_ids:
            raise KeyError(f"Unknown user_id: {user_id}")
        if user_id not in self._user_to_row:
            raise ValueError(f"User {user_id!r} has no usable interactions")
        if parent_asin not in self._product_to_col:
            raise KeyError(f"Unknown parent_asin: {parent_asin}")
        user_row = self._user_to_row[user_id]
        product_col = self._product_to_col[parent_asin]
        if self._user_interaction_counts[user_row] < self.min_user_interactions:
            raise ValueError(
                f"User {user_id!r} has insufficient interactions; minimum is "
                f"{self.min_user_interactions}"
            )
        if self._product_interaction_counts[product_col] < self.min_product_interactions:
            raise ValueError(
                f"Product {parent_asin!r} has insufficient interactions; minimum is "
                f"{self.min_product_interactions}"
            )
        return user_row, product_col

    def predict_rating(self, user_id: str, parent_asin: str) -> float:
        """Predict one rating from latent factors, optionally clipping to [1, 5]."""
        user_row, product_col = self._require_prediction_support(user_id, parent_asin)
        estimate = float(
            self.user_factors_[user_row] @ self.svd_.components_[:, product_col]
        )
        estimate += self.prediction_offset_
        if self.clip_predictions:
            estimate = float(np.clip(estimate, 1.0, 5.0))
        return estimate

    def recommend(
        self,
        user_id: str,
        n: int | None = None,
        exclude_rated: bool = True,
    ) -> pd.DataFrame:
        """Return products with the highest reconstructed ratings for a user."""
        if not self.is_fitted:
            raise RuntimeError("Call fit(reviews, metadata) before recommend")
        if n is None:
            n = self.top_n
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        if not isinstance(exclude_rated, bool):
            raise ValueError("exclude_rated must be a boolean")
        if user_id not in self._known_user_ids:
            raise KeyError(f"Unknown user_id: {user_id}")
        if user_id not in self._user_to_row:
            raise ValueError(f"User {user_id!r} has no usable interactions")
        user_row = self._user_to_row[user_id]
        if self._user_interaction_counts[user_row] < self.min_user_interactions:
            raise ValueError(
                f"User {user_id!r} has insufficient interactions; minimum is "
                f"{self.min_user_interactions}"
            )

        predictions = np.asarray(
            self.user_factors_[user_row] @ self.svd_.components_, dtype=float
        ).ravel()
        predictions += self.prediction_offset_
        if self.clip_predictions:
            predictions = np.clip(predictions, 1.0, 5.0)
        eligible = self._product_interaction_counts >= self.min_product_interactions
        if exclude_rated:
            rated = self.user_item_matrix_.getrow(user_row).indices
            eligible[rated] = False
        candidate_indices = np.flatnonzero(eligible)
        if candidate_indices.size == 0:
            return pd.DataFrame(
                columns=["rank", "parent_asin", "predicted_rating", "title"]
            )
        result = pd.DataFrame(
            {
                "parent_asin": [self._product_ids[index] for index in candidate_indices],
                "predicted_rating": predictions[candidate_indices],
                "title": self._catalog.iloc[candidate_indices]["title"].to_numpy(),
            }
        ).sort_values(
            ["predicted_rating", "parent_asin"],
            ascending=[False, True],
            kind="mergesort",
        ).head(n).reset_index(drop=True)
        result.insert(0, "rank", range(1, len(result) + 1))
        return result[["rank", "parent_asin", "predicted_rating", "title"]]

    def _clear_fitted_state(self) -> None:
        self.svd_ = None
        self.user_item_matrix_ = None
        self.user_factors_ = None
        self.fit_diagnostics_ = None
        self._user_ids = []
        self._product_ids = []
        self._user_to_row = {}
        self._product_to_col = {}
        self._known_user_ids = set()
        self._catalog = None
        self._user_interaction_counts = None
        self._product_interaction_counts = None
        self.prediction_offset_ = 0.0
