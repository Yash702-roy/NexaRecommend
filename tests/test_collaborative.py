import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse

from nexarecommend.recommenders.collaborative import (
    CollaborativeFilteringRecommender,
)


def related_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    reviews = pd.DataFrame(
        {
            "user_id": ["target", "peer-1", "peer-1", "peer-2", "peer-2", "peer-3", "peer-3"],
            "asin": ["child-a", "child-a", "child-b", "child-a", "child-b", "child-c", "child-d"],
            "parent_asin": ["item-a", "item-a", "item-b", "item-a", "item-b", "item-c", "item-d"],
            "rating": [5.0, 5.0, 5.0, 4.0, 4.0, 5.0, 5.0],
            "text": ["private review text"] * 7,
        }
    )
    metadata = pd.DataFrame(
        {
            "parent_asin": ["item-a", "item-c", "item-d", "catalog-only"],
            "title": ["A", "C", "D", "Never interacted"],
            "average_rating": [1.0, 5.0, 5.0, 5.0],
            "rating_number": [0, 500, 500, 999],
        }
    )
    return reviews, metadata


def make_model(**overrides: object) -> CollaborativeFilteringRecommender:
    settings: dict[str, object] = {
        "max_neighbors": 10,
        "min_common_users": 2,
        "similarity_shrinkage": 0.0,
        "top_n": 10,
    }
    settings.update(overrides)
    return CollaborativeFilteringRecommender(**settings)


class CollaborativeFilteringTests(unittest.TestCase):
    def test_personalized_recommendation_uses_rated_item_neighbours(self) -> None:
        reviews, metadata = related_data()
        model = make_model().fit(reviews, metadata)
        result = model.recommend_for_user("target")
        self.assertEqual(result["parent_asin"].tolist(), ["item-b"])
        self.assertAlmostEqual(result.iloc[0]["recommendation_score"], 5.0, places=6)
        self.assertTrue(pd.isna(result.iloc[0]["title"]))

    def test_products_already_rated_by_user_are_excluded(self) -> None:
        reviews, metadata = related_data()
        reviews = pd.concat(
            [reviews, pd.DataFrame({"user_id": ["target"], "parent_asin": ["item-b"], "rating": [3.0]})],
            ignore_index=True,
        )
        result = make_model().fit(reviews, metadata).recommend_for_user("target")
        self.assertNotIn("item-a", result["parent_asin"].tolist())
        self.assertNotIn("item-b", result["parent_asin"].tolist())

    def test_unknown_user_raises_clear_error(self) -> None:
        reviews, metadata = related_data()
        model = make_model().fit(reviews, metadata)
        with self.assertRaisesRegex(KeyError, "Unknown user_id"):
            model.recommend_for_user("does-not-exist")

    def test_insufficient_user_history_is_handled(self) -> None:
        reviews, metadata = related_data()
        model = make_model(min_user_history=2).fit(reviews, metadata)
        with self.assertRaisesRegex(ValueError, "insufficient history"):
            model.recommend_for_user("target")

    def test_duplicate_user_product_interactions_use_mean(self) -> None:
        reviews, metadata = related_data()
        reviews = pd.concat(
            [reviews, pd.DataFrame({"user_id": ["peer-1"], "parent_asin": ["item-a"], "rating": [3.0]})],
            ignore_index=True,
        )
        model = make_model(duplicate_policy="mean").fit(reviews, metadata)
        row = model.user_item_matrix_[
            model._user_to_row["peer-1"], model._product_to_col["item-a"]
        ]
        self.assertAlmostEqual(float(row), 4.0)
        self.assertEqual(model.fit_diagnostics_["duplicate_user_product_rows"], 1)
        self.assertEqual(model.fit_diagnostics_["duplicate_rows_aggregated"], 1)

    def test_median_duplicate_policy_is_configurable(self) -> None:
        reviews = pd.DataFrame(
            {
                "user_id": ["u", "u", "u"],
                "parent_asin": ["a", "a", "a"],
                "rating": [1.0, 4.0, 5.0],
            }
        )
        model = make_model(duplicate_policy="median").fit(
            reviews, pd.DataFrame({"parent_asin": ["a"]})
        )
        self.assertAlmostEqual(
            float(model.user_item_matrix_[0, 0]), 4.0
        )
        self.assertEqual(model.fit_diagnostics_["duplicate_policy"], "median")

    def test_null_ratings_are_excluded_and_counted(self) -> None:
        reviews, metadata = related_data()
        reviews = pd.concat(
            [reviews, pd.DataFrame({"user_id": ["null-user"], "parent_asin": ["item-a"], "rating": [np.nan]})],
            ignore_index=True,
        )
        model = make_model().fit(reviews, metadata)
        self.assertEqual(model.fit_diagnostics_["null_rating_rows"], 1)
        self.assertEqual(model.fit_diagnostics_["users_without_usable_interactions"], 1)
        with self.assertRaisesRegex(ValueError, "no usable interactions"):
            model.recommend_for_user("null-user")

    def test_invalid_non_null_rating_is_rejected_and_counted(self) -> None:
        reviews, metadata = related_data()
        reviews.loc[0, "rating"] = 6
        model = make_model()
        with self.assertRaisesRegex(ValueError, "outside the valid 1-5 range"):
            model.fit(reviews, metadata)
        self.assertEqual(model.fit_diagnostics_["invalid_rating_rows"], 1)
        self.assertFalse(model.is_fitted)

    def test_missing_user_and_product_identifiers_are_excluded_and_counted(self) -> None:
        reviews, metadata = related_data()
        reviews = pd.concat(
            [
                reviews,
                pd.DataFrame(
                    {
                        "user_id": [None, "no-product"],
                        "parent_asin": ["item-a", None],
                        "rating": [4.0, 3.0],
                    }
                ),
            ],
            ignore_index=True,
        )
        model = make_model().fit(reviews, metadata)
        self.assertEqual(model.fit_diagnostics_["null_user_id_rows"], 1)
        self.assertEqual(model.fit_diagnostics_["null_product_id_rows"], 1)
        self.assertEqual(model.fit_diagnostics_["usable_interaction_rows_before_aggregation"], 7)

    def test_products_without_metadata_remain_valid_candidates(self) -> None:
        reviews, metadata = related_data()
        model = make_model().fit(reviews, metadata)
        result = model.recommend_for_user("target")
        item_b = result.loc[result["parent_asin"] == "item-b"]
        self.assertEqual(len(item_b), 1)
        self.assertTrue(pd.isna(item_b.iloc[0]["title"]))
        self.assertEqual(model.fit_diagnostics_["products_without_metadata"], 1)

    def test_deterministic_tie_breaking_by_parent_asin(self) -> None:
        rows = []
        for user_id, rating in (("peer-1", 4.0), ("peer-2", 5.0)):
            rows.extend(
                [
                    {"user_id": user_id, "parent_asin": "source", "rating": rating},
                    {"user_id": user_id, "parent_asin": "z-item", "rating": rating},
                    {"user_id": user_id, "parent_asin": "a-item", "rating": rating},
                ]
            )
        rows.append({"user_id": "target", "parent_asin": "source", "rating": 4.0})
        reviews = pd.DataFrame(rows)
        metadata = pd.DataFrame({"parent_asin": ["source", "z-item", "a-item"]})
        result = make_model().fit(reviews, metadata).recommend_for_user("target", n=2)
        self.assertEqual(result["parent_asin"].tolist(), ["a-item", "z-item"])
        self.assertEqual(result["recommendation_score"].tolist(), [4.0, 4.0])

    def test_configurable_top_n(self) -> None:
        reviews, metadata = related_data()
        model = make_model(top_n=1).fit(reviews, metadata)
        self.assertEqual(len(model.recommend_for_user("target")), 1)
        self.assertEqual(len(model.recommend_for_user("target", n=5)), 1)

    def test_config_loading(self) -> None:
        config = {
            "model": {
                "duplicate_policy": "median",
                "max_neighbors": 7,
                "min_common_users": 3,
                "similarity_shrinkage": 4,
                "top_n": 2,
                "min_user_history": 1,
                "similarity_block_size": 8,
            }
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            model = CollaborativeFilteringRecommender.from_config(path)
        self.assertEqual(model.duplicate_policy, "median")
        self.assertEqual(model.max_neighbors, 7)
        self.assertEqual(model.min_common_users, 3)
        self.assertEqual(model.similarity_shrinkage, 4.0)
        self.assertEqual(model.top_n, 2)

    def test_fitted_state_validation(self) -> None:
        model = make_model()
        with self.assertRaisesRegex(RuntimeError, "Call fit"):
            model.recommend_for_user("target")

    def test_user_item_and_neighbour_matrices_are_sparse(self) -> None:
        reviews, metadata = related_data()
        model = make_model().fit(reviews, metadata)
        self.assertTrue(issparse(model.user_item_matrix_))
        self.assertTrue(issparse(model.item_similarity_))
        self.assertEqual(model.user_item_matrix_.shape, (4, 4))
        self.assertLessEqual(
            np.diff(model.item_similarity_.indptr).max(), model.max_neighbors
        )

    def test_max_neighbors_is_enforced_per_product(self) -> None:
        reviews = pd.DataFrame(
            [
                {"user_id": user, "parent_asin": item, "rating": 4.0}
                for user in ["p1", "p2", "p3"]
                for item in ["a", "b", "c", "d"]
            ]
        )
        model = make_model(max_neighbors=1, min_common_users=2).fit(
            reviews, pd.DataFrame({"parent_asin": ["a", "b", "c", "d"]})
        )
        self.assertLessEqual(np.diff(model.item_similarity_.indptr).max(), 1)

    def test_minimum_common_users_and_similarity_shrinkage(self) -> None:
        reviews = pd.DataFrame(
            {
                "user_id": ["u1", "u1", "u1", "u2", "u2"],
                "parent_asin": ["a", "b", "c", "a", "c"],
                "rating": [5, 5, 5, 4, 4],
            }
        )
        metadata = pd.DataFrame({"parent_asin": ["a", "b", "c"]})
        filtered = make_model(min_common_users=2, similarity_shrinkage=0).fit(reviews, metadata)
        row_a = filtered.item_similarity_.getrow(filtered._product_to_col["a"])
        self.assertNotIn(filtered._product_to_col["b"], row_a.indices.tolist())
        self.assertIn(filtered._product_to_col["c"], row_a.indices.tolist())

        unshrunk = make_model(min_common_users=2, similarity_shrinkage=0).fit(reviews, metadata)
        shrunk = make_model(min_common_users=2, similarity_shrinkage=10).fit(reviews, metadata)
        a_col = shrunk._product_to_col["a"]
        c_col = shrunk._product_to_col["c"]
        similarity_unshrunk = float(
            unshrunk.item_similarity_[a_col, unshrunk._product_to_col["c"]]
        )
        similarity_shrunk = float(shrunk.item_similarity_[a_col, c_col])
        self.assertLess(similarity_shrunk, similarity_unshrunk)

    def test_catalog_rating_aggregates_and_review_text_do_not_change_results(self) -> None:
        reviews, metadata = related_data()
        first = make_model().fit(reviews, metadata).recommend_for_user("target")
        changed = metadata.copy()
        changed["average_rating"] = np.arange(len(changed), dtype=float)
        changed["rating_number"] = np.arange(len(changed), dtype=int) * 1000
        changed["review_text"] = ["different review wording"] * len(changed)
        second = make_model().fit(reviews, changed).recommend_for_user("target")
        pd.testing.assert_frame_equal(first, second)


if __name__ == "__main__":
    unittest.main()
