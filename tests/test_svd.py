import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse

from nexarecommend.recommenders.svd import SVDRecommender


def sample_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    reviews = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2", "u2", "u3", "u3", "u4", "u4"],
            "asin": ["child-a", "child-b", "child-a", "child-b", "child-c", "child-b", "child-c", "child-c", "child-d"],
            "parent_asin": ["a", "b", "a", "b", "c", "b", "c", "c", "d"],
            "rating": [5.0, 4.0, 4.0, 5.0, 2.0, 1.0, 5.0, 4.0, 5.0],
            "text": ["review words should not be used"] * 9,
        }
    )
    metadata = pd.DataFrame(
        {
            "parent_asin": ["a", "b", "c", "catalog-only"],
            "title": ["Alpha", "Beta", "Gamma", "Catalog only"],
            "average_rating": [1.0, 5.0, 2.0, 5.0],
            "rating_number": [0, 999, 2, 999],
            "review_text": ["irrelevant"] * 4,
        }
    )
    return reviews, metadata


def fitted_model(**overrides: object) -> SVDRecommender:
    settings: dict[str, object] = {
        "n_components": 2,
        "random_state": 11,
        "top_n": 5,
    }
    settings.update(overrides)
    reviews, metadata = sample_data()
    return SVDRecommender(**settings).fit(reviews, metadata)


class SVDRecommenderTests(unittest.TestCase):
    def test_successful_fit_and_sparse_matrix_construction(self) -> None:
        model = fitted_model()
        self.assertTrue(model.is_fitted)
        self.assertTrue(issparse(model.user_item_matrix_))
        self.assertEqual(model.user_item_matrix_.shape, (4, 4))
        self.assertEqual(model.fit_diagnostics_["matrix_nnz"], 9)
        self.assertEqual(model.fit_diagnostics_["actual_components"], 2)
        self.assertGreaterEqual(model.fit_diagnostics_["explained_variance_ratio_sum"], 0)

    def test_duplicate_interactions_aggregate_by_mean_and_median(self) -> None:
        reviews, metadata = sample_data()
        extra = pd.DataFrame(
            {"user_id": ["u1", "u1"], "parent_asin": ["a", "a"], "rating": [1.0, 4.0]}
        )
        reviews = pd.concat([reviews, extra], ignore_index=True)
        mean_model = SVDRecommender(n_components=2, duplicate_policy="mean").fit(
            reviews, metadata
        )
        median_model = SVDRecommender(n_components=2, duplicate_policy="median").fit(
            reviews, metadata
        )
        row = mean_model._user_to_row["u1"]
        col = mean_model._product_to_col["a"]
        self.assertAlmostEqual(float(mean_model.user_item_matrix_[row, col]), 10 / 3, places=6)
        self.assertAlmostEqual(float(median_model.user_item_matrix_[row, col]), 4.0)
        self.assertEqual(mean_model.fit_diagnostics_["duplicate_user_product_rows"], 2)

    def test_null_identifiers_and_ratings_are_counted_and_excluded(self) -> None:
        reviews, metadata = sample_data()
        extras = pd.DataFrame(
            {
                "user_id": [None, "no-product", "null-rating-user"],
                "parent_asin": ["a", None, "b"],
                "rating": [4.0, 3.0, None],
            }
        )
        reviews = pd.concat([reviews, extras], ignore_index=True)
        model = SVDRecommender(n_components=2).fit(reviews, metadata)
        diagnostics = model.fit_diagnostics_
        self.assertEqual(diagnostics["null_user_id_rows"], 1)
        self.assertEqual(diagnostics["null_parent_asin_rows"], 1)
        self.assertEqual(diagnostics["null_rating_rows"], 1)
        self.assertEqual(diagnostics["users_without_usable_interactions"], 2)
        with self.assertRaisesRegex(ValueError, "no usable interactions"):
            model.predict_rating("null-rating-user", "b")

    def test_invalid_non_null_ratings_are_rejected(self) -> None:
        reviews, metadata = sample_data()
        reviews.loc[0, "rating"] = 6.0
        model = SVDRecommender(n_components=2)
        with self.assertRaisesRegex(ValueError, "outside the valid 1-5 range"):
            model.fit(reviews, metadata)
        self.assertEqual(model.fit_diagnostics_["invalid_rating_rows"], 1)
        self.assertFalse(model.is_fitted)

    def test_deterministic_sorted_user_and_product_index_mappings(self) -> None:
        reviews, metadata = sample_data()
        model = SVDRecommender(n_components=2).fit(reviews, metadata)
        self.assertEqual(model._user_ids, sorted(model._user_ids))
        self.assertEqual(model._product_ids, sorted(model._product_ids))
        self.assertEqual(model._user_to_row, {value: i for i, value in enumerate(model._user_ids)})
        self.assertEqual(model._product_to_col, {value: i for i, value in enumerate(model._product_ids)})

    def test_config_loading(self) -> None:
        config = {
            "model": {
                "n_components": 2,
                "random_state": 7,
                "duplicate_policy": "median",
                "top_n": 3,
                "clip_predictions": False,
                "calibrate_global_offset": False,
                "min_user_interactions": 2,
                "min_product_interactions": 3,
                "n_iter": 4,
            }
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "svd.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            model = SVDRecommender.from_config(config_path)
        self.assertEqual(model.n_components, 2)
        self.assertEqual(model.random_state, 7)
        self.assertEqual(model.duplicate_policy, "median")
        self.assertEqual(model.top_n, 3)
        self.assertFalse(model.clip_predictions)
        self.assertFalse(model.calibrate_global_offset)
        self.assertEqual(model.min_user_interactions, 2)

    def test_prediction_returns_factor_reconstruction(self) -> None:
        model = fitted_model()
        prediction = model.predict_rating("u1", "c")
        row = model._user_to_row["u1"]
        col = model._product_to_col["c"]
        expected = float(model.user_factors_[row] @ model.svd_.components_[:, col])
        expected += model.prediction_offset_
        self.assertAlmostEqual(prediction, float(np.clip(expected, 1, 5)), places=6)

    def test_global_offset_calibrates_mean_observed_reconstruction(self) -> None:
        model = fitted_model(clip_predictions=False)
        predictions = []
        ratings = []
        for user_id, row in model._user_to_row.items():
            for product_col in model.user_item_matrix_.getrow(row).indices:
                predictions.append(model.predict_rating(user_id, model._product_ids[product_col]))
                ratings.append(float(model.user_item_matrix_[row, product_col]))
        self.assertAlmostEqual(float(np.mean(predictions)), float(np.mean(ratings)), places=5)

    def test_prediction_clipping_is_configurable(self) -> None:
        clipped = fitted_model(clip_predictions=True)
        raw = fitted_model(clip_predictions=False)
        for model in (clipped, raw):
            model.user_factors_[model._user_to_row["u1"]] = 10.0
            model.svd_.components_[:, model._product_to_col["c"]] = 10.0
        self.assertEqual(clipped.predict_rating("u1", "c"), 5.0)
        self.assertGreater(raw.predict_rating("u1", "c"), 5.0)

    def test_unknown_user_and_product_raise_clear_errors(self) -> None:
        model = fitted_model()
        with self.assertRaisesRegex(KeyError, "Unknown user_id"):
            model.predict_rating("unknown", "a")
        with self.assertRaisesRegex(KeyError, "Unknown parent_asin"):
            model.predict_rating("u1", "unknown")

    def test_recommendation_generation_and_exclude_rated_default(self) -> None:
        model = fitted_model()
        result = model.recommend("u1", n=5)
        rated = set(model.user_item_matrix_.getrow(model._user_to_row["u1"]).indices)
        result_cols = {model._product_to_col[value] for value in result["parent_asin"]}
        self.assertTrue(rated.isdisjoint(result_cols))
        self.assertTrue({"rank", "parent_asin", "predicted_rating", "title"}.issubset(result.columns))

    def test_exclude_rated_can_be_disabled(self) -> None:
        model = fitted_model()
        result = model.recommend("u1", n=10, exclude_rated=False)
        self.assertIn("a", result["parent_asin"].tolist())

    def test_top_n_validation_and_configuration(self) -> None:
        model = fitted_model(top_n=1)
        self.assertEqual(len(model.recommend("u1")), 1)
        for value in (0, -1, 1.5, True):
            with self.subTest(n=value), self.assertRaisesRegex(ValueError, "positive integer"):
                model.recommend("u1", n=value)

    def test_deterministic_recommendation_tie_breaking(self) -> None:
        model = fitted_model()
        user_row = model._user_to_row["u1"]
        model.user_factors_[user_row] = 1.0
        model.svd_.components_.fill(0.0)
        for parent_asin in model._product_ids:
            model.svd_.components_[0, model._product_to_col[parent_asin]] = 4.0
        first = model.recommend("u1", n=10)
        second = model.recommend("u1", n=10)
        self.assertEqual(first["parent_asin"].tolist(), second["parent_asin"].tolist())
        self.assertEqual(first["parent_asin"].tolist(), sorted(first["parent_asin"].tolist()))

    def test_missing_product_metadata_does_not_drop_product(self) -> None:
        reviews, metadata = sample_data()
        model = SVDRecommender(n_components=2).fit(reviews, metadata)
        self.assertIn("d", model._product_to_col)
        result = model.recommend("u1", n=10)
        product = result.loc[result["parent_asin"] == "d"]
        self.assertEqual(len(product), 1)
        self.assertTrue(pd.isna(product.iloc[0]["title"]))

    def test_empty_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "No usable"):
            SVDRecommender(n_components=1).fit(
                pd.DataFrame(columns=["user_id", "parent_asin", "rating"]),
                pd.DataFrame(columns=["parent_asin"]),
            )

    def test_invalid_component_count_is_rejected(self) -> None:
        reviews, metadata = sample_data()
        with self.assertRaisesRegex(ValueError, "incompatible with matrix shape"):
            SVDRecommender(n_components=4).fit(reviews, metadata)

    def test_fitted_state_validation(self) -> None:
        model = SVDRecommender(n_components=2)
        with self.assertRaisesRegex(RuntimeError, "Call fit"):
            model.predict_rating("u1", "a")
        with self.assertRaisesRegex(RuntimeError, "Call fit"):
            model.recommend("u1")

    def test_fixed_random_state_reproduces_predictions(self) -> None:
        first = fitted_model(random_state=23)
        second = fitted_model(random_state=23)
        for user_id, parent_asin in (("u1", "c"), ("u2", "d")):
            self.assertAlmostEqual(
                first.predict_rating(user_id, parent_asin),
                second.predict_rating(user_id, parent_asin),
                places=6,
            )

    def test_insufficient_history_is_reported(self) -> None:
        model = fitted_model(min_user_interactions=3)
        with self.assertRaisesRegex(ValueError, "insufficient interactions"):
            model.predict_rating("u1", "c")
        self.assertGreater(model.fit_diagnostics_["users_with_prediction_support"], 0)

    def test_catalog_rating_aggregates_and_review_text_do_not_change_predictions(self) -> None:
        reviews, metadata = sample_data()
        first = SVDRecommender(n_components=2, random_state=4).fit(reviews, metadata)
        changed = metadata.copy()
        changed["average_rating"] = [5.0, 1.0, 5.0, 1.0]
        changed["rating_number"] = [99999, 0, 99999, 0]
        changed["review_text"] = ["very different review"] * len(changed)
        second = SVDRecommender(n_components=2, random_state=4).fit(reviews, changed)
        self.assertAlmostEqual(
            first.predict_rating("u1", "c"), second.predict_rating("u1", "c"), places=6
        )


if __name__ == "__main__":
    unittest.main()
