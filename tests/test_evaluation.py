import unittest

import pandas as pd
import numpy as np

from nexarecommend.evaluation.offline import (
    chronological_split,
    ranking_metrics,
    rating_prediction_metrics,
    select_weights_on_validation,
    validate_weight_grid,
)
from nexarecommend.evaluation.runner import _batch_content_candidates, _user_candidate_diagnostics
from nexarecommend.recommenders.content_based import ContentBasedRecommender


def reviews_fixture():
    return pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u1", "u1", "u2", "u2", "u2", "short", "short"],
            "parent_asin": ["a", "b", "b", "c", "d", "a", "b", "c", "x", "y"],
            "rating": [3, 4, 5, 5, 1, 4, 4, 2, 5, 4],
            "timestamp": [1, 2, 3, 3, 4, 1, 2, 3, 1, 2],
        }
    )


class EvaluationTests(unittest.TestCase):
    def test_batched_content_candidates_match_existing_recommender_outputs(self):
        metadata = pd.DataFrame({
            "parent_asin": ["a", "b", "c"],
            "title": ["soft rose cream", "soft rose lotion", "mint shampoo"],
        })
        model = ContentBasedRecommender(
            text_fields=["title"],
            vectorizer_params={"min_df": 1, "max_df": 1.0},
        ).fit(metadata)
        cached = _batch_content_candidates(model, ["a", "b"], 2, block_size=2)
        pd.testing.assert_frame_equal(cached["a"], model.recommend_similar("a", n=2))
        pd.testing.assert_frame_equal(cached["b"], model.recommend_similar("b", n=2))

    def test_per_user_candidate_diagnostics_separate_availability_from_top_k_hits(self):
        rows = []
        for index in range(19):
            rows.append({
                "parent_asin": f"p{index:02d}",
                "hybrid_score": 1.0 - index / 30,
                "popularity_score": 1.0 - index / 30,
                "content_score": 1.0 - index / 30,
                "collaborative_score": 1.0 - index / 30,
                "svd_score": 1.0 - index / 30,
            })
        rows.append({
            "parent_asin": "relevant",
            "hybrid_score": 0.01,
            "popularity_score": np.nan,
            "content_score": 0.01,
            "collaborative_score": np.nan,
            "svd_score": np.nan,
        })
        details = _user_candidate_diagnostics(
            "u", pd.DataFrame(rows), {"relevant"},
            {"popularity": .15, "content_based": .25, "collaborative": .3, "svd": .3},
            False, 2,
        )
        content = details["models"]["content_based"]
        self.assertEqual(content["generated_candidate_count"], 20)
        self.assertEqual(content["relevant_products_available_to_candidate_generator"], ["relevant"])
        self.assertFalse(content["has_relevant_hit_in_top_k"]["10"])
        self.assertTrue(content["has_relevant_hit_in_top_k"]["20"])

    def test_chronological_split_and_pair_leakage_prevention(self):
        train, validation, test, report = chronological_split(reviews_fixture())
        self.assertFalse(report["pair_leakage_detected"])
        train_pairs = set(map(tuple, train[["user_id", "parent_asin"]].itertuples(index=False, name=None)))
        validation_pairs = set(map(tuple, validation[["user_id", "parent_asin"]].itertuples(index=False, name=None)))
        test_pairs = set(map(tuple, test[["user_id", "parent_asin"]].itertuples(index=False, name=None)))
        self.assertFalse(train_pairs & validation_pairs)
        self.assertFalse(train_pairs & test_pairs)
        self.assertFalse(validation_pairs & test_pairs)
        self.assertEqual(report["users_excluded_insufficient_history"], 1)
        self.assertEqual(set(train.user_id), {"u1", "u2"})

    def test_duplicate_pairs_are_aggregated_before_split(self):
        train, validation, test, report = chronological_split(reviews_fixture())
        joined = pd.concat([train, validation, test])
        self.assertEqual(report["duplicate_rows_aggregated"], 1)
        duplicate = joined.loc[(joined.user_id == "u1") & (joined.parent_asin == "b")].iloc[0]
        self.assertEqual(duplicate.rating, 4.5)
        self.assertEqual(duplicate.timestamp, 3)

    def test_tied_timestamps_use_parent_asin_deterministically(self):
        first = reviews_fixture()
        train_a, valid_a, test_a, _ = chronological_split(first)
        train_b, valid_b, test_b, _ = chronological_split(first.sample(frac=1, random_state=8))
        self.assertEqual(train_a.parent_asin.tolist(), train_b.parent_asin.tolist())
        self.assertEqual(valid_a.parent_asin.tolist(), valid_b.parent_asin.tolist())
        self.assertEqual(test_a.parent_asin.tolist(), test_b.parent_asin.tolist())

    def test_invalid_split_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing required"):
            chronological_split(pd.DataFrame({"user_id": ["u"]}))
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            chronological_split(reviews_fixture(), train_fraction=.7, validation_fraction=.1, test_fraction=.1)

    def test_precision_recall_ndcg_and_map_definitions(self):
        metrics = ranking_metrics({"u": ["a", "b", "c"]}, {"u": {"a", "c"}}, 10, ks=(2,))
        self.assertAlmostEqual(metrics["precision@2"], .5)
        self.assertAlmostEqual(metrics["recall@2"], .5)
        self.assertAlmostEqual(metrics["ndcg@2"], 1 / (1 + 1 / __import__("math").log2(3)))
        self.assertAlmostEqual(metrics["map@2"], .5)

    def test_empty_recommendation_lists_and_no_relevant_users(self):
        metrics = ranking_metrics({"u": []}, {"u": {"a"}, "no_relevant": set()}, 5, ks=(5,))
        self.assertEqual(metrics["precision@5"], 0.0)
        self.assertEqual(metrics["recall@5"], 0.0)
        self.assertEqual(metrics["users_without_relevant_test_items_excluded"], 1)
        self.assertEqual(metrics["catalog_coverage"], 0.0)

    def test_catalog_coverage_is_distinct_recommended_products_over_catalog(self):
        metrics = ranking_metrics({"u1": ["a", "b"], "u2": ["b", "c"]}, {"u1": {"a"}, "u2": {"c"}}, 10, ks=(1,))
        self.assertEqual(metrics["unique_recommended_products"], 3)
        self.assertAlmostEqual(metrics["catalog_coverage"], .3)

    def test_rating_prediction_metrics_and_empty_case(self):
        result = rating_prediction_metrics([3, 5], [4, 4])
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["mae"], 1.0)
        self.assertEqual(result["rmse"], 1.0)
        self.assertEqual(rating_prediction_metrics([], []), {"count": 0, "mae": 0.0, "rmse": 0.0})
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            rating_prediction_metrics([1], [])

    def test_weight_grid_validation(self):
        valid = {"base": {"p": .5, "s": .5}}
        self.assertEqual(validate_weight_grid(valid, ["p", "s"]), valid)
        for weights in (
            {"base": {"p": .5, "s": .4}},
            {"base": {"p": -.1, "s": 1.1}},
            {"base": {"p": .5, "other": .5}},
        ):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                validate_weight_grid(weights, ["p", "s"])

    def test_validation_only_weight_selection_uses_validation_relevance(self):
        candidates = {
            "candidate_a": {"u": ["relevant", "other"]},
            "candidate_b": {"u": ["other", "relevant"]},
        }
        selected, details, scores = select_weights_on_validation(candidates, {"u": {"relevant"}}, 5)
        self.assertEqual(selected, "candidate_a")
        self.assertEqual(details["selection_metric"], "ndcg@10")
        self.assertGreater(scores["candidate_a"]["ndcg@10"], scores["candidate_b"]["ndcg@10"])
        none, details, _ = select_weights_on_validation(candidates, {"u": set()}, 5)
        self.assertIsNone(none)


if __name__ == "__main__":
    unittest.main()
