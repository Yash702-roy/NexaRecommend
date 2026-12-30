import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from nexarecommend.recommenders.hybrid import HybridRecommender


class StubModel:
    def __init__(self, frame=None, *, fitted=True, error=None):
        self.frame = pd.DataFrame() if frame is None else frame.copy()
        self.is_fitted = fitted
        self.error = error
        self.calls = 0

    def recommend(self, user_id=None, n=10, exclude_rated=True, *, exclude_parent_asins=None):
        self.calls += 1
        if self.error:
            raise self.error
        frame = self.frame.copy()
        if exclude_parent_asins:
            frame = frame.loc[~frame.parent_asin.isin(exclude_parent_asins)]
        return frame.head(n)

    def recommend_similar(self, parent_asin, n=10):
        self.calls += 1
        if self.error:
            raise self.error
        return self.frame.head(n).copy()

    def recommend_for_user(self, user_id, n=10):
        self.calls += 1
        if self.error:
            raise self.error
        return self.frame.head(n).copy()

    def fit(self, *args):
        self.is_fitted = True
        return self


def frame(rows, score):
    return pd.DataFrame(rows, columns=["parent_asin", "title", score])


def all_models(*, content=None, cf=None, svd=None, popularity=None):
    return {
        "popularity": popularity or StubModel(frame([("a", "Alpha", 2), ("b", "Beta", 4)], "popularity_score")),
        "content_based": content or StubModel(frame([("a", "Alpha", 0.2), ("b", "Beta", 0.8)], "similarity")),
        "collaborative": cf or StubModel(frame([("a", "Alpha", 2), ("b", "Beta", 4)], "recommendation_score")),
        "svd": svd or StubModel(frame([("a", "Alpha", 2), ("b", "Beta", 4)], "predicted_rating")),
    }


def fitted_hybrid(components=None, **kwargs):
    model = HybridRecommender(components or all_models(), **kwargs)
    reviews = pd.DataFrame({"user_id": ["u1"], "parent_asin": ["seen"], "rating": [5]})
    metadata = pd.DataFrame({"parent_asin": ["seen", "a", "b"], "title": ["Seen", "Alpha", "Beta"]})
    model.fit(reviews, metadata)
    return model


class HybridRecommenderTests(unittest.TestCase):
    def test_fit_history_preserves_first_occurrence_order_and_deduplicates(self):
        model = HybridRecommender(all_models())
        reviews = pd.DataFrame(
            {
                "user_id": ["u2", "u1", "u2", None, "u1", "u1"],
                "parent_asin": ["b", "x", "a", "ignored", None, "x"],
                "rating": [4, 5, 3, 2, 1, 5],
            }
        )
        metadata = pd.DataFrame({"parent_asin": ["a", "b", "x"]})

        model.fit(reviews, metadata)

        self.assertEqual(model._user_history, {"u2": ["b", "a"], "u1": ["x"]})

    def test_successful_initialization_and_weights(self):
        model = HybridRecommender(all_models())
        self.assertEqual(sum(model.weights.values()), 1.0)
        self.assertFalse(model.is_fitted)

    def test_all_four_models_contribute_candidates(self):
        model = fitted_hybrid()
        result = model.recommend("u1", n=10)
        self.assertTrue(set(result.parent_asin) == {"a", "b"})
        self.assertTrue(all(len(values) == 4 for values in result.contributing_models))
        self.assertEqual(set(model.last_recommendation_diagnostics_["candidate_counts"]), set(model.weights))

    def test_correct_weighted_score_from_normalized_components(self):
        model = fitted_hybrid()
        result = model.recommend("u1", n=10).set_index("parent_asin")
        # a is low and b high in every two-candidate list; list normalization maps to 0 and 1.
        self.assertAlmostEqual(result.loc["a", "hybrid_score"], 0.0)
        self.assertAlmostEqual(result.loc["b", "hybrid_score"], 1.0)
        self.assertEqual(result.loc["b", "contributing_models"], list(model.weights))

    def test_missing_component_scores_keep_configured_weight(self):
        models = all_models()
        models["content_based"] = StubModel(frame([("c", "C", 1)], "similarity"))
        for name in ("collaborative", "svd"):
            score = {"collaborative": "recommendation_score", "svd": "predicted_rating"}[name]
            models[name] = StubModel(frame([], score))
        model = fitted_hybrid(models)
        result = model.recommend("u1")
        # The highest popularity candidate has normalized score 1, weighted by 0.15.
        pop_item = result.loc[result.parent_asin == "b"].iloc[0]
        self.assertAlmostEqual(float(pop_item.hybrid_score), 0.15)
        self.assertEqual(pop_item.contributing_models, ["popularity"])

    def test_constant_score_list_maps_to_neutral_half(self):
        models = all_models()
        models["popularity"] = StubModel(frame([("a", "A", 3), ("b", "B", 3)], "popularity_score"))
        model = fitted_hybrid(models)
        result = model.recommend("u1", n=10).set_index("parent_asin")
        self.assertAlmostEqual(result.loc["a", "popularity_score"], 0.5)
        self.assertAlmostEqual(result.loc["b", "popularity_score"], 0.5)

    def test_empty_component_output_is_distinct_from_unavailable(self):
        models = all_models()
        models["content_based"] = StubModel(frame([], "similarity"))
        model = fitted_hybrid(models)
        model.recommend("u1")
        self.assertEqual(model.last_recommendation_diagnostics_["component_status"]["content_based"], "available_no_candidates")

    def test_missing_model_output_is_recorded_as_error(self):
        models = all_models()
        models["svd"] = StubModel(pd.DataFrame({"wrong": ["x"]}))
        model = fitted_hybrid(models)
        model.recommend("u1")
        self.assertEqual(model.last_recommendation_diagnostics_["component_status"]["svd"], "error")
        self.assertIn("must contain", model.last_recommendation_diagnostics_["component_errors"]["svd"])

    def test_duplicate_products_merge_and_missing_titles_survive(self):
        models = all_models()
        for name, score in (("popularity", "popularity_score"), ("content_based", "similarity"), ("collaborative", "recommendation_score"), ("svd", "predicted_rating")):
            models[name] = StubModel(frame([("orphan", None, 1), ("x", "X", 2)], score))
        result = fitted_hybrid(models).recommend("u1", n=10)
        self.assertEqual(result.parent_asin.tolist().count("orphan"), 1)
        self.assertTrue(pd.isna(result.loc[result.parent_asin == "orphan", "title"].iloc[0]))

    def test_deterministic_ranking_and_top_n(self):
        models = all_models()
        for name, score in (("popularity", "popularity_score"), ("content_based", "similarity"), ("collaborative", "recommendation_score"), ("svd", "predicted_rating")):
            models[name] = StubModel(frame([("z", "Z", 1), ("a", "A", 1), ("m", "M", 1)], score))
        model = fitted_hybrid(models, top_n=2)
        self.assertEqual(model.recommend("u1").parent_asin.tolist(), ["a", "m"])

    def test_excludes_rated_products_by_default(self):
        models = all_models()
        models["popularity"] = StubModel(frame([("seen", "Seen", 5), ("a", "Alpha", 4)], "popularity_score"))
        model = fitted_hybrid(models)
        self.assertNotIn("seen", model.recommend("u1").parent_asin.tolist())

    def test_nan_and_infinite_scores_are_counted_and_excluded(self):
        models = all_models()
        models["popularity"] = StubModel(frame([("a", "A", np.nan), ("b", "B", np.inf), ("c", "C", 2)], "popularity_score"))
        model = fitted_hybrid(models)
        result = model.recommend("u1")
        self.assertEqual(model.last_recommendation_diagnostics_["invalid_score_counts"]["popularity"], 2)
        self.assertTrue(pd.isna(result.set_index("parent_asin").loc["a", "popularity_score"]))

    def test_content_nan_and_positive_negative_infinity_count_once_and_are_excluded(self):
        models = all_models()
        models["content_based"] = StubModel(
            frame(
                [
                    ("bad-nan", "NaN", np.nan),
                    ("bad-positive-inf", "Positive infinity", np.inf),
                    ("bad-negative-inf", "Negative infinity", -np.inf),
                    ("good", "Good", 0.4),
                ],
                "similarity",
            )
        )
        model = fitted_hybrid(models)
        result = model.recommend("u1")
        self.assertEqual(
            model.last_recommendation_diagnostics_["invalid_score_counts"]["content_based"],
            3,
        )
        self.assertIn("good", result.parent_asin.tolist())
        self.assertTrue(
            {"bad-nan", "bad-positive-inf", "bad-negative-inf"}.isdisjoint(
                result.parent_asin.tolist()
            )
        )

    def test_unknown_user_uses_labeled_popularity_fallback(self):
        models = all_models()
        models["content_based"] = StubModel(frame([], "similarity"))
        models["collaborative"] = StubModel(error=KeyError("Unknown user_id"))
        models["svd"] = StubModel(error=KeyError("Unknown user_id"))
        result_model = fitted_hybrid(models)
        result = result_model.recommend("unknown")
        self.assertFalse(result.empty)
        self.assertTrue(result_model.last_recommendation_diagnostics_["fallback_used"])
        self.assertEqual(result.iloc[0].contributing_models, ["popularity_fallback"])

    def test_unfitted_components_are_unavailable_and_others_continue(self):
        models = all_models()
        models["collaborative"] = StubModel(fitted=False)
        model = fitted_hybrid(models)
        # fit() attempts to train the stub; simulate runtime unavailability afterward.
        models["collaborative"].is_fitted = False
        result = model.recommend("u1")
        self.assertFalse(result.empty)
        self.assertEqual(model.last_recommendation_diagnostics_["component_status"]["collaborative"], "unavailable")

    def test_config_loading_and_weight_validation(self):
        config = {"component_configs": {}, "hybrid": {"weights": {"popularity": .15, "content_based": .25, "collaborative": .30, "svd": .30}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            model = HybridRecommender.from_config(path)
        self.assertAlmostEqual(model.weights["svd"], .30)
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            HybridRecommender(weights={"popularity": .1, "content_based": .2, "collaborative": .3, "svd": .3})
        with self.assertRaisesRegex(ValueError, "finite non-negative"):
            HybridRecommender(weights={"popularity": np.nan, "content_based": .25, "collaborative": .3, "svd": .3})

    def test_invalid_top_n_and_fitted_state(self):
        model = HybridRecommender(all_models())
        with self.assertRaisesRegex(RuntimeError, "Call fit"):
            model.recommend("u1")
        model = fitted_hybrid()
        for n in (0, -1, 2.0, True):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                model.recommend("u1", n=n)

    def test_popularity_only_fallback_with_absent_personalized_models(self):
        models = all_models()
        for name in ("content_based", "collaborative", "svd"):
            models[name] = StubModel(fitted=False)
        model = fitted_hybrid(models)
        for name in ("content_based", "collaborative", "svd"):
            models[name].is_fitted = False
        result = model.recommend("new-user")
        self.assertFalse(result.empty)
        self.assertEqual(result.iloc[0].contributing_models, ["popularity_fallback"])

    def test_real_four_recommender_integration(self):
        from nexarecommend.recommenders.collaborative import CollaborativeFilteringRecommender
        from nexarecommend.recommenders.content_based import ContentBasedRecommender
        from nexarecommend.recommenders.popularity import PopularityRecommender
        from nexarecommend.recommenders.svd import SVDRecommender

        reviews = pd.DataFrame({
            "user_id": ["u1", "u1", "u2", "u2", "u3", "u3", "u4", "u4"],
            "parent_asin": ["a", "b", "a", "c", "b", "c", "a", "d"],
            "rating": [5, 4, 4, 3, 5, 4, 2, 5],
        })
        metadata = pd.DataFrame({
            "parent_asin": ["a", "b", "c", "d"],
            "title": ["alpha cream", "alpha lotion", "blue shampoo", "blue hair oil"],
        })
        components = {
            "popularity": PopularityRecommender(2),
            "content_based": ContentBasedRecommender(text_fields=["title"], vectorizer_params={"min_df": 1, "max_df": 1.0}),
            "collaborative": CollaborativeFilteringRecommender(max_neighbors=3, min_common_users=1, min_user_history=1),
            "svd": SVDRecommender(n_components=2, min_user_interactions=1),
        }
        model = HybridRecommender(components, candidate_limits={k: 4 for k in components}, content_sources_per_user=2)
        model.fit(reviews, metadata)
        result = model.recommend("u1", n=3)
        self.assertFalse(result.empty)
        self.assertTrue(set(result.parent_asin).isdisjoint({"a", "b"}))
        self.assertLessEqual(len(result), 3)


if __name__ == "__main__":
    unittest.main()
