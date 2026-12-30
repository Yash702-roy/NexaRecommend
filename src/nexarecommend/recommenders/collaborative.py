"""Personalized item-based collaborative filtering over sparse rating data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


class CollaborativeFilteringRecommender:
    """Recommend items from other users' rating co-behaviour.

    Item similarities are cosine similarities between sparse item-by-user
    rating vectors. Similarities are multiplied by ``common_users / (common_users
    + similarity_shrinkage)`` and pruned to the configured top neighbours for
    each product. Personalized candidate scores are similarity-weighted means
    of the target user's ratings for neighbouring products:

    ``score(u, j) = sum(sim(i, j) * rating(u, i)) / sum(sim(i, j))``.

    Similarities are computed in sparse row blocks. A dense user-item or full
    item-item matrix is never constructed. Catalog ratings and review text are
    not used; only user_id, parent_asin, and rating from reviews are consumed.
    """

    _SPARSE_PRODUCT_MEMORY_BUDGET_BYTES = 256 * 1024 * 1024

    def __init__(
        self,
        *,
        duplicate_policy: str = "mean",
        max_neighbors: int = 50,
        min_common_users: int = 2,
        similarity_shrinkage: float = 10.0,
        top_n: int = 10,
        min_user_history: int = 1,
        similarity_block_size: int = 64,
    ) -> None:
        if duplicate_policy not in {"mean", "median"}:
            raise ValueError("duplicate_policy must be 'mean' or 'median'")
        for name, value in (
            ("max_neighbors", max_neighbors),
            ("min_common_users", min_common_users),
            ("top_n", top_n),
            ("min_user_history", min_user_history),
            ("similarity_block_size", similarity_block_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(similarity_shrinkage, bool):
            raise ValueError("similarity_shrinkage must be a finite non-negative number")
        try:
            similarity_shrinkage = float(similarity_shrinkage)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "similarity_shrinkage must be a finite non-negative number"
            ) from error
        if not np.isfinite(similarity_shrinkage) or similarity_shrinkage < 0:
            raise ValueError("similarity_shrinkage must be a finite non-negative number")

        self.duplicate_policy = duplicate_policy
        self.max_neighbors = max_neighbors
        self.min_common_users = min_common_users
        self.similarity_shrinkage = float(similarity_shrinkage)
        self.top_n = top_n
        self.min_user_history = min_user_history
        self.similarity_block_size = similarity_block_size
        self.user_item_matrix_: csr_matrix | None = None
        self.item_similarity_: csr_matrix | None = None
        self.fit_diagnostics_: dict[str, Any] | None = None
        self._user_ids: list[str] = []
        self._product_ids: list[str] = []
        self._user_to_row: dict[str, int] = {}
        self._product_to_col: dict[str, int] = {}
        self._known_user_ids: set[str] = set()
        self._catalog: pd.DataFrame | None = None

    @classmethod
    def from_config(cls, config_path: str | Path) -> "CollaborativeFilteringRecommender":
        """Build the model from the model settings in a JSON configuration."""
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        settings = config["model"]
        return cls(
            duplicate_policy=settings["duplicate_policy"],
            max_neighbors=settings["max_neighbors"],
            min_common_users=settings["min_common_users"],
            similarity_shrinkage=settings["similarity_shrinkage"],
            top_n=settings["top_n"],
            min_user_history=settings["min_user_history"],
            similarity_block_size=settings["similarity_block_size"],
        )

    @property
    def is_fitted(self) -> bool:
        return self.user_item_matrix_ is not None and self.item_similarity_ is not None

    def fit(self, reviews: pd.DataFrame, metadata: pd.DataFrame) -> "CollaborativeFilteringRecommender":
        """Validate interactions, build sparse ratings, and retain top item neighbours."""
        self.user_item_matrix_ = None
        self.item_similarity_ = None
        self._user_ids = []
        self._product_ids = []
        self._user_to_row = {}
        self._product_to_col = {}
        self._known_user_ids = set()
        self._catalog = None
        self.fit_diagnostics_ = None

        required_reviews = {"user_id", "parent_asin", "rating"}
        missing = sorted(required_reviews - set(reviews.columns))
        if missing:
            raise ValueError(f"Reviews are missing required columns: {missing}")
        if "parent_asin" not in metadata.columns:
            raise ValueError("Metadata is missing required identifier column 'parent_asin'")
        metadata_null_id_rows = int(metadata["parent_asin"].isna().sum())
        valid_metadata = metadata.loc[metadata["parent_asin"].notna()]
        metadata_duplicate_rows = int(
            valid_metadata["parent_asin"].duplicated(keep=False).sum()
        )
        if metadata_duplicate_rows:
            raise ValueError(
                f"Metadata contains {metadata_duplicate_rows} rows with duplicate parent_asin values"
            )

        total_rows = len(reviews)
        null_user_rows = int(reviews["user_id"].isna().sum())
        null_product_rows = int(reviews["parent_asin"].isna().sum())
        null_rating_rows = int(reviews["rating"].isna().sum())
        users_all = sorted(reviews.loc[reviews["user_id"].notna(), "user_id"].unique().tolist())
        products_all = sorted(
            reviews.loc[reviews["parent_asin"].notna(), "parent_asin"].unique().tolist()
        )
        self._known_user_ids = set(users_all)

        pair_rows = reviews.loc[
            reviews["user_id"].notna() & reviews["parent_asin"].notna(),
            ["user_id", "parent_asin"],
        ]
        unique_pair_count = int(pair_rows.drop_duplicates().shape[0])
        duplicate_pair_rows = int(len(pair_rows) - unique_pair_count)

        numeric_ratings = pd.to_numeric(reviews["rating"], errors="coerce")
        finite = np.isfinite(numeric_ratings.fillna(0).to_numpy(dtype=float))
        valid_range = numeric_ratings.between(1.0, 5.0).fillna(False).to_numpy()
        invalid_mask = reviews["rating"].notna().to_numpy() & ~(finite & valid_range)
        invalid_rating_rows = int(np.count_nonzero(invalid_mask))
        rating_counts = (
            numeric_ratings.loc[reviews["rating"].notna() & ~invalid_mask]
            .value_counts()
            .sort_index()
        )
        rating_distribution = {str(float(key)): int(value) for key, value in rating_counts.items()}

        self.fit_diagnostics_ = {
            "review_rows": int(total_rows),
            "unique_user_count": int(len(users_all)),
            "unique_product_count": int(len(products_all)),
            "unique_user_product_pair_count": unique_pair_count,
            "duplicate_user_product_rows": duplicate_pair_rows,
            "null_user_id_rows": null_user_rows,
            "null_product_id_rows": null_product_rows,
            "null_rating_rows": null_rating_rows,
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
        if self.duplicate_policy == "mean":
            interactions = grouped.mean().reset_index()
        else:
            interactions = grouped.median().reset_index()
        interactions["rating"] = interactions["rating"].astype(np.float32)
        self._user_ids = sorted(interactions["user_id"].unique().tolist())
        self._product_ids = sorted(interactions["parent_asin"].unique().tolist())
        self._user_to_row = {user_id: index for index, user_id in enumerate(self._user_ids)}
        self._product_to_col = {
            product_id: index for index, product_id in enumerate(self._product_ids)
        }
        row_indices = interactions["user_id"].map(self._user_to_row).to_numpy(dtype=np.int32)
        col_indices = interactions["parent_asin"].map(self._product_to_col).to_numpy(dtype=np.int32)
        user_item = csr_matrix(
            (interactions["rating"].to_numpy(dtype=np.float32), (row_indices, col_indices)),
            shape=(len(self._user_ids), len(self._product_ids)),
            dtype=np.float32,
        )
        user_item.sort_indices()

        user_degrees = np.diff(user_item.indptr).astype(np.int64, copy=False)
        pair_contributions = int(np.sum(user_degrees * (user_degrees - 1) // 2))
        directed_pair_upper = 2 * pair_contributions
        product_count = len(self._product_ids)
        block_rows = min(self.similarity_block_size, product_count)
        block_dense_upper_bytes_per_matrix = block_rows * product_count * 8
        sparse_pair_nnz_upper = min(
            product_count * product_count, directed_pair_upper + product_count
        )
        sparse_product_storage_upper = (
            sparse_pair_nnz_upper * 8 + (product_count + 1) * 4
        )
        estimate = {
            "user_item_dense_float32_bytes": int(
                len(self._user_ids) * product_count * np.dtype(np.float32).itemsize
            ),
            "full_item_item_dense_float32_bytes": int(
                product_count * product_count * np.dtype(np.float32).itemsize
            ),
            "undirected_common_product_pair_contributions": pair_contributions,
            "directed_pair_nnz_upper_bound_including_diagonal": int(
                directed_pair_upper + product_count
            ),
            "two_full_sparse_products_bytes_upper": int(2 * sparse_product_storage_upper),
            "full_sparse_products_memory_budget_bytes": self._SPARSE_PRODUCT_MEMORY_BUDGET_BYTES,
            "block_size": self.similarity_block_size,
            "block_dense_upper_bytes_per_sparse_product": int(
                block_dense_upper_bytes_per_matrix
            ),
            "two_block_products_dense_upper_bytes": int(
                2 * block_dense_upper_bytes_per_matrix
            ),
        }

        item_user = user_item.transpose().tocsr()
        binary_item_user = item_user.astype(np.int32)
        binary_item_user.data.fill(1)
        norms = np.sqrt(np.asarray(item_user.multiply(item_user).sum(axis=1)).ravel())
        product_id_array = np.asarray(self._product_ids, dtype=object)
        item_user_transpose = item_user.transpose().tocsr()
        binary_item_user_transpose = binary_item_user.transpose().tocsr()
        use_full_sparse_products = (
            2 * sparse_product_storage_upper <= self._SPARSE_PRODUCT_MEMORY_BUDGET_BYTES
        )
        if use_full_sparse_products:
            dot_all = (item_user @ item_user_transpose).tocsr()
            common_all = (binary_item_user @ binary_item_user_transpose).tocsr()
        else:
            dot_all = None
            common_all = None
        graph_indptr = [0]
        graph_indices: list[int] = []
        graph_data: list[float] = []
        retained_edges = 0

        for start in range(0, product_count, self.similarity_block_size):
            stop = min(start + self.similarity_block_size, product_count)
            if use_full_sparse_products:
                dot_block = dot_all[start:stop]
                common_block = common_all[start:stop]
            else:
                rating_products = item_user[start:stop]
                binary_products = binary_item_user[start:stop]
                dot_block = (rating_products @ item_user_transpose).tocsr()
                common_block = (binary_products @ binary_item_user_transpose).tocsr()
            for local_row in range(stop - start):
                product_index = start + local_row
                dot_row = dot_block.getrow(local_row)
                common_row = common_block.getrow(local_row)
                if not np.array_equal(dot_row.indices, common_row.indices):
                    raise AssertionError("Rating and common-user sparse product patterns differ")
                candidates = dot_row.indices
                common_users = common_row.data.astype(np.float32, copy=False)
                keep = (candidates != product_index) & (
                    common_users >= self.min_common_users
                )
                if np.any(keep):
                    candidate_indices = candidates[keep]
                    counts = common_users[keep]
                    cosine = dot_row.data[keep] / (norms[product_index] * norms[candidate_indices])
                    shrunk = cosine * counts / (counts + self.similarity_shrinkage)
                    positive = shrunk > 0
                    candidate_indices = candidate_indices[positive]
                    shrunk = shrunk[positive]
                    order = np.lexsort(
                        (product_id_array[candidate_indices], -shrunk)
                    )[: self.max_neighbors]
                    graph_indices.extend(candidate_indices[order].tolist())
                    graph_data.extend(shrunk[order].astype(np.float32).tolist())
                    retained_edges += len(order)
                graph_indptr.append(len(graph_indices))

        item_similarity = csr_matrix(
            (
                np.asarray(graph_data, dtype=np.float32),
                np.asarray(graph_indices, dtype=np.int32),
                np.asarray(graph_indptr, dtype=np.int32),
            ),
            shape=(product_count, product_count),
            dtype=np.float32,
        )
        item_similarity.sort_indices()

        title_by_product: dict[str, Any] = {}
        if "title" in valid_metadata.columns:
            title_by_product = dict(
                zip(valid_metadata["parent_asin"], valid_metadata["title"])
            )
        self._catalog = pd.DataFrame(
            {
                "parent_asin": self._product_ids,
                "title": [title_by_product.get(product_id, pd.NA) for product_id in self._product_ids],
            }
        )
        self.user_item_matrix_ = user_item
        self.item_similarity_ = item_similarity
        represented_users = set(self._user_ids)
        interactions_per_user = np.diff(user_item.indptr)
        sufficient_users = int(np.count_nonzero(interactions_per_user >= self.min_user_history))
        sparse_matrix_bytes = int(
            user_item.data.nbytes + user_item.indices.nbytes + user_item.indptr.nbytes
        )
        graph_bytes = int(
            item_similarity.data.nbytes
            + item_similarity.indices.nbytes
            + item_similarity.indptr.nbytes
        )
        matrix_cells = len(self._user_ids) * len(self._product_ids)
        sparsity = 100.0 * (1.0 - user_item.nnz / matrix_cells) if matrix_cells else 100.0
        self.fit_diagnostics_.update(
            {
                "users_with_usable_interactions": int(len(represented_users)),
                "users_without_usable_interactions": int(len(self._known_user_ids - represented_users)),
                "users_with_sufficient_history": sufficient_users,
                "usable_interaction_rows_before_aggregation": int(len(usable)),
                "aggregated_interaction_count": int(len(interactions)),
                "duplicate_rows_aggregated": int(len(usable) - len(interactions)),
                "matrix_shape": [int(user_item.shape[0]), int(user_item.shape[1])],
                "matrix_nnz": int(user_item.nnz),
                "matrix_sparsity_percent": float(sparsity),
                "user_item_sparse_storage_bytes": sparse_matrix_bytes,
                "metadata_product_count": int(valid_metadata["parent_asin"].nunique()),
                "metadata_null_parent_asin_rows": metadata_null_id_rows,
                "products_without_metadata": int(
                    len(set(self._product_ids) - set(valid_metadata["parent_asin"].tolist()))
                ),
                "similarity_config": {
                    "max_neighbors": self.max_neighbors,
                    "min_common_users": self.min_common_users,
                    "similarity_shrinkage": self.similarity_shrinkage,
                    "top_n": self.top_n,
                    "min_user_history": self.min_user_history,
                    "similarity_block_size": self.similarity_block_size,
                },
                "similarity_computation_strategy": (
                    "full sparse products after memory preflight"
                    if use_full_sparse_products
                    else "blockwise sparse products after memory preflight"
                ),
                "similarity_memory_preflight": estimate,
                "item_neighbour_relationships_retained": int(retained_edges),
                "item_similarity_matrix_shape": [
                    int(item_similarity.shape[0]), int(item_similarity.shape[1])
                ],
                "item_similarity_matrix_nnz": int(item_similarity.nnz),
                "item_similarity_sparse_storage_bytes": graph_bytes,
            }
        )
        return self

    def recommend_for_user(self, user_id: str, n: int | None = None) -> pd.DataFrame:
        """Recommend unseen products using this user's weighted neighbour ratings."""
        if not self.is_fitted:
            raise RuntimeError("Call fit(reviews, metadata) before recommend_for_user")
        if n is None:
            n = self.top_n
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        if user_id not in self._known_user_ids:
            raise KeyError(f"Unknown user_id: {user_id}")
        user_row_index = self._user_to_row.get(user_id)
        if user_row_index is None:
            raise ValueError(f"User {user_id!r} has no usable interactions")
        user_row = self.user_item_matrix_.getrow(user_row_index)
        if user_row.nnz < self.min_user_history:
            raise ValueError(
                f"User {user_id!r} has insufficient history: {user_row.nnz} usable interactions; "
                f"minimum is {self.min_user_history}"
            )

        rated_products = set(user_row.indices.tolist())
        numerator: dict[int, float] = {}
        denominator: dict[int, float] = {}
        for product_index, rating in zip(user_row.indices, user_row.data):
            neighbours = self.item_similarity_.getrow(int(product_index))
            for candidate_index, similarity in zip(neighbours.indices, neighbours.data):
                candidate_index = int(candidate_index)
                if candidate_index in rated_products:
                    continue
                numerator[candidate_index] = numerator.get(candidate_index, 0.0) + (
                    float(similarity) * float(rating)
                )
                denominator[candidate_index] = denominator.get(candidate_index, 0.0) + float(
                    similarity
                )

        candidates = [
            (index, numerator[index] / denominator[index])
            for index in numerator
            if denominator[index] > 0
        ]
        if not candidates:
            return pd.DataFrame(columns=["rank", "parent_asin", "title", "recommendation_score"])
        rows = [
            {
                "parent_asin": self._product_ids[index],
                "title": self._catalog.iloc[index]["title"],
                "recommendation_score": float(score),
            }
            for index, score in candidates
        ]
        result = pd.DataFrame(rows).sort_values(
            ["recommendation_score", "parent_asin"],
            ascending=[False, True],
            kind="mergesort",
        ).head(n).reset_index(drop=True)
        result.insert(0, "rank", range(1, len(result) + 1))
        return result[["rank", "parent_asin", "title", "recommendation_score"]]
