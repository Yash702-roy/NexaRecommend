import unittest
import json
import tempfile
from pathlib import Path

import pandas as pd

from nexarecommend.recommenders.popularity import PopularityRecommender


class PopularityRecommenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.training_reviews = pd.DataFrame(
            {
                "parent_asin": ["parent-a", "parent-a", "parent-a", "parent-b", "parent-c"],
                "rating": [5.0, 5.0, 5.0, 4.0, 1.0],
            }
        )
        self.metadata = pd.DataFrame(
            {
                "parent_asin": ["parent-a", "parent-b", "parent-c", "no-reviews"],
                "title": ["Alpha", "Beta", "Gamma", "No reviews"],
                # These are catalog aggregates and must not affect fitted scores.
                "average_rating": [1.0, 5.0, 5.0, 5.0],
                "rating_number": [0, 999_999, 999_999, 999_999],
            }
        )

    def test_bayesian_scores_use_training_reviews_not_metadata_aggregates(self) -> None:
        model = PopularityRecommender(prior_weight=2).fit(
            self.training_reviews, self.metadata
        )
        result = model.recommend(10)

        self.assertEqual(result["parent_asin"].tolist(), ["parent-a", "parent-b", "parent-c"])
        self.assertAlmostEqual(model.global_mean_, 4.0)
        self.assertEqual(result.loc[0, "interaction_count"], 3)
        self.assertAlmostEqual(result.loc[0, "average_rating"], 5.0)
        self.assertAlmostEqual(result.loc[0, "popularity_score"], 4.6)
        self.assertNotIn("no-reviews", result["parent_asin"].tolist())
        self.assertIn("3 training reviews", result.loc[0, "explanation"])
        self.assertEqual(result["rank"].tolist(), [1, 2, 3])

        changed_aggregates = self.metadata.copy()
        changed_aggregates["average_rating"] = [5.0, 1.0, 1.0, 1.0]
        changed_aggregates["rating_number"] = [999_999, 0, 0, 0]
        changed_scores = PopularityRecommender(prior_weight=2).fit(
            self.training_reviews, changed_aggregates
        ).recommend(10)["popularity_score"]
        pd.testing.assert_series_equal(
            result["popularity_score"], changed_scores, check_names=False
        )

    def test_top_n_returns_only_requested_number_in_rank_order(self) -> None:
        model = PopularityRecommender(prior_weight=2).fit(
            self.training_reviews, self.metadata
        )
        result = model.recommend(2)
        self.assertEqual(len(result), 2)
        self.assertEqual(result["rank"].tolist(), [1, 2])
        self.assertEqual(result["parent_asin"].tolist(), ["parent-a", "parent-b"])

    def test_exclusion_uses_parent_asin_and_reassigns_ranks(self) -> None:
        model = PopularityRecommender(prior_weight=2).fit(
            self.training_reviews, self.metadata
        )
        result = model.recommend(2, exclude_parent_asins={"parent-a"})
        self.assertEqual(result["parent_asin"].tolist(), ["parent-b", "parent-c"])
        self.assertEqual(result["rank"].tolist(), [1, 2])

    def test_ties_have_deterministic_parent_asin_order(self) -> None:
        reviews = pd.DataFrame(
            {"parent_asin": ["z-item", "a-item"], "rating": [4.0, 4.0]}
        )
        metadata = pd.DataFrame({"parent_asin": ["z-item", "a-item"]})
        model = PopularityRecommender().fit(reviews, metadata)
        self.assertEqual(model.recommend(2)["parent_asin"].tolist(), ["a-item", "z-item"])

    def test_identical_scores_are_stable_across_training_row_order(self) -> None:
        reviews = pd.DataFrame(
            {
                "parent_asin": ["z-item", "a-item", "z-item", "a-item"],
                "rating": [4.0, 4.0, 4.0, 4.0],
            }
        )
        metadata = pd.DataFrame(
            {"parent_asin": ["a-item", "z-item"], "title": ["A", "Z"]}
        )
        forward = PopularityRecommender().fit(reviews, metadata).recommend(2)
        reverse = PopularityRecommender().fit(
            reviews.iloc[::-1].reset_index(drop=True), metadata
        ).recommend(2)
        self.assertEqual(forward["parent_asin"].tolist(), ["a-item", "z-item"])
        self.assertEqual(reverse["parent_asin"].tolist(), forward["parent_asin"].tolist())
        self.assertEqual(forward["popularity_score"].tolist(), reverse["popularity_score"].tolist())

    def test_empty_training_reviews_are_rejected(self) -> None:
        empty = pd.DataFrame(columns=["parent_asin", "rating"])
        with self.assertRaisesRegex(ValueError, "at least one interaction"):
            PopularityRecommender().fit(empty, self.metadata)

    def test_null_ratings_are_excluded_and_counted(self) -> None:
        reviews = pd.concat(
            [self.training_reviews, pd.DataFrame({"parent_asin": ["parent-c"], "rating": [None]})],
            ignore_index=True,
        )
        model = PopularityRecommender(prior_weight=2).fit(reviews, self.metadata)
        self.assertEqual(model.fit_diagnostics_["training_review_rows_received"], 6)
        self.assertEqual(model.fit_diagnostics_["training_review_rows_used"], 5)
        self.assertEqual(model.fit_diagnostics_["missing_rating_rows_excluded"], 1)

        all_missing = pd.DataFrame({"parent_asin": ["parent-a", "parent-b"], "rating": [None, None]})
        with self.assertRaisesRegex(ValueError, "excluded missing-rating count=2"):
            PopularityRecommender().fit(all_missing, self.metadata)

    def test_missing_metadata_key_column_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, r"Metadata missing columns: \['parent_asin'\]"):
            PopularityRecommender().fit(
                self.training_reviews, pd.DataFrame({"title": ["No key"]})
            )

    def test_products_without_metadata_remain_once_with_null_title(self) -> None:
        reviews = pd.concat(
            [
                self.training_reviews,
                pd.DataFrame({"parent_asin": ["review-only"], "rating": [5.0]}),
            ],
            ignore_index=True,
        )
        model = PopularityRecommender(prior_weight=2).fit(reviews, self.metadata)
        result = model.recommend(10)
        row = result.loc[result["parent_asin"] == "review-only"]
        self.assertEqual(len(row), 1)
        self.assertTrue(pd.isna(row.iloc[0]["title"]))
        self.assertEqual(row.iloc[0]["interaction_count"], 1)
        self.assertEqual(model.fit_diagnostics_["reviewed_products_without_metadata"], 1)
        self.assertEqual(model.fit_diagnostics_["products_with_null_title_after_join"], 1)
        self.assertEqual(model.fit_diagnostics_["recommendable_product_count"], 4)

    def test_recommend_requires_fit_and_valid_positive_n(self) -> None:
        model = PopularityRecommender()
        with self.assertRaisesRegex(RuntimeError, "Call fit"):
            model.recommend()
        model.fit(self.training_reviews, self.metadata)
        for invalid in (0, -1, 1.5, True):
            with self.subTest(n=invalid), self.assertRaisesRegex(ValueError, "positive integer"):
                model.recommend(invalid)

    def test_fit_rejects_invalid_keys_ratings_and_duplicate_metadata(self) -> None:
        bad_reviews = self.training_reviews.copy()
        bad_reviews.loc[0, "rating"] = 6.0
        with self.assertRaisesRegex(ValueError, "between 1 and 5"):
            PopularityRecommender().fit(bad_reviews, self.metadata)

        duplicate_metadata = pd.concat(
            [self.metadata, self.metadata.iloc[[0]]], ignore_index=True
        )
        with self.assertRaisesRegex(ValueError, "must be unique"):
            PopularityRecommender().fit(self.training_reviews, duplicate_metadata)

    def test_prior_weight_must_be_positive_and_finite(self) -> None:
        for value in (0, -1, float("inf"), "invalid", True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "prior_weight"):
                PopularityRecommender(value)

    def test_prior_weight_loads_from_json_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "popularity.json"
            config_path.write_text(json.dumps({"prior_weight": 7.5}), encoding="utf-8")
            model = PopularityRecommender.from_config(config_path)
        self.assertEqual(model.prior_weight, 7.5)


if __name__ == "__main__":
    unittest.main()
