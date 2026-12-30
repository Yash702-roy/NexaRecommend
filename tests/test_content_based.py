import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse

from nexarecommend.recommenders.content_based import ContentBasedRecommender


def sample_metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "parent_asin": ["product-a", "product-b", "product-c", "product-empty"],
            "title": [
                "Hydrating aloe face cream",
                "Aloe face moisturizer",
                "Electric guitar amplifier",
                None,
            ],
            "description": [
                np.array(["daily moisturizer", "soothing aloe"], dtype=object),
                ["soothing hydrating cream"],
                ["loud music equipment"],
                [],
            ],
            "features": [
                ["aloe", "dry skin"],
                ["aloe", "face care"],
                ["speaker", "music"],
                None,
            ],
            "store": ["SkinCo", "SkinCo", "Sound Store", "None"],
            "categories": [[], [], [], []],
            "average_rating": [1.0, 5.0, 2.0, 5.0],
            "rating_number": [0, 999, 2, 999],
            "review_text": ["not content", "also not content", "not content", ""],
        }
    )


class ContentBasedRecommenderTests(unittest.TestCase):
    def test_similar_product_ranks_above_unrelated_and_self_is_excluded(self) -> None:
        model = ContentBasedRecommender(
            vectorizer_params={"min_df": 1, "stop_words": "english", "ngram_range": (1, 2)}
        )
        model.fit(sample_metadata())
        result = model.recommend_similar("product-a", n=3)
        self.assertEqual(result.iloc[0]["parent_asin"], "product-b")
        self.assertNotIn("product-a", result["parent_asin"].tolist())
        self.assertNotIn("product-c", result["parent_asin"].tolist())
        self.assertTrue((result["similarity"] > 0).all())
        self.assertEqual(result["rank"].tolist(), list(range(1, len(result) + 1)))

    def test_unknown_source_id_raises_clear_error(self) -> None:
        model = ContentBasedRecommender(vectorizer_params={"min_df": 1}).fit(sample_metadata())
        with self.assertRaisesRegex(KeyError, "Unknown parent_asin"):
            model.recommend_similar("unknown")

    def test_empty_null_and_literal_missing_text_are_handled(self) -> None:
        metadata = sample_metadata()
        metadata.loc[3, "description"] = np.nan
        metadata.at[3, "features"] = []
        model = ContentBasedRecommender(vectorizer_params={"min_df": 1}).fit(metadata)
        result = model.recommend_similar("product-empty")
        self.assertTrue(result.empty)
        self.assertEqual(model.diagnostics_["products_without_usable_text"], 1)
        self.assertEqual(model.diagnostics_["field_quality"]["store"]["literal_missing_string"], 1)

    def test_list_valued_features_and_descriptions_are_used_safely(self) -> None:
        model = ContentBasedRecommender(vectorizer_params={"min_df": 1}).fit(sample_metadata())
        result = model.recommend_similar("product-a", n=1)
        self.assertEqual(result.iloc[0]["parent_asin"], "product-b")
        self.assertGreater(model.diagnostics_["field_quality"]["features"]["usable_value"], 0)
        self.assertGreater(model.diagnostics_["field_quality"]["description"]["usable_value"], 0)

    def test_duplicate_parent_ids_and_missing_identifier_column_are_rejected(self) -> None:
        metadata = sample_metadata()
        duplicate = pd.concat([metadata, metadata.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            ContentBasedRecommender().fit(duplicate)
        with self.assertRaisesRegex(ValueError, "parent_asin"):
            ContentBasedRecommender().fit(pd.DataFrame({"title": ["A"]}))

    def test_deterministic_tie_breaking_by_parent_asin(self) -> None:
        metadata = pd.DataFrame(
            {
                "parent_asin": ["source", "z-item", "a-item"],
                "title": ["alpha", "alpha beta", "alpha gamma"],
            }
        )
        model = ContentBasedRecommender(
            text_fields=["title"],
            vectorizer_params={"min_df": 1, "stop_words": None, "ngram_range": (1, 1)},
        ).fit(metadata)
        result = model.recommend_similar("source", n=2)
        self.assertEqual(result["parent_asin"].tolist(), ["a-item", "z-item"])
        self.assertAlmostEqual(result.iloc[0]["similarity"], result.iloc[1]["similarity"])

    def test_configurable_top_n_and_fitted_state(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Call fit"):
            ContentBasedRecommender().recommend_similar("product-a")
        with tempfile.TemporaryDirectory() as temp_dir:
            config = {
                "text_fields": ["title", "missing_optional_field"],
                "tfidf": {"min_df": 1, "stop_words": "english", "ngram_range": [1, 1]},
                "top_n": 1,
            }
            config_path = Path(temp_dir) / "content.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            model = ContentBasedRecommender.from_config(config_path).fit(sample_metadata())
        result = model.recommend_similar("product-a")
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["parent_asin"], "product-b")
        self.assertEqual(
            model.diagnostics_["configured_text_fields_absent_from_metadata"],
            ["missing_optional_field"],
        )

    def test_tfidf_matrix_remains_sparse(self) -> None:
        model = ContentBasedRecommender(vectorizer_params={"min_df": 1}).fit(sample_metadata())
        self.assertTrue(issparse(model.tfidf_matrix_))
        self.assertEqual(model.diagnostics_["matrix_shape"][0], len(sample_metadata()))
        self.assertGreater(model.diagnostics_["matrix_nnz"], 0)
        self.assertEqual(
            model.diagnostics_["field_quality"]["categories"]["empty_list"], 4
        )
        self.assertIn("brand", model.diagnostics_["candidate_text_fields_absent_from_metadata"])

    def test_catalog_rating_aggregates_and_review_text_do_not_change_scores(self) -> None:
        metadata = sample_metadata()
        model_a = ContentBasedRecommender(vectorizer_params={"min_df": 1}).fit(metadata)
        changed = metadata.copy()
        changed["average_rating"] = [5, 1, 5, 1]
        changed["rating_number"] = [999999, 0, 999999, 0]
        changed["review_text"] = ["entirely unrelated words"] * len(changed)
        model_b = ContentBasedRecommender(vectorizer_params={"min_df": 1}).fit(changed)
        pd.testing.assert_frame_equal(
            model_a.recommend_similar("product-a"),
            model_b.recommend_similar("product-a"),
        )
        with self.assertRaisesRegex(ValueError, "cannot be content inputs"):
            ContentBasedRecommender(text_fields=["title", "average_rating"])
        with self.assertRaisesRegex(ValueError, "cannot be content inputs"):
            ContentBasedRecommender(text_fields=["title", "review_text"])

    def test_empty_vocabulary_keeps_a_valid_sparse_model(self) -> None:
        metadata = pd.DataFrame(
            {"parent_asin": ["one", "two"], "title": ["the", "and"]}
        )
        model = ContentBasedRecommender(
            text_fields=["title"],
            vectorizer_params={"min_df": 1, "stop_words": "english"},
        ).fit(metadata)
        self.assertTrue(issparse(model.tfidf_matrix_))
        self.assertEqual(model.diagnostics_["vocabulary_size"], 0)
        self.assertTrue(model.recommend_similar("one").empty)


if __name__ == "__main__":
    unittest.main()
