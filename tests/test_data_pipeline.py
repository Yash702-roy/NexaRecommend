import unittest

import pandas as pd

from nexarecommend.data.inspection import _column_quality, inspect_frames
from nexarecommend.data.preprocessing import preprocess_frames


def sample_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    reviews = pd.DataFrame(
        {
            "asin": ["variant-a", "variant-b", "orphan-asin"],
            "parent_asin": ["parent-a", "parent-a", "missing-parent"],
            "user_id": ["user-1", "user-2", "user-3"],
            "rating": [5.0, 4.0, 3.0],
            "timestamp": [1_600_000_000_000, 1_600_000_001_000, 1_600_000_002_000],
            "text": ["good", "", None],
        }
    )
    metadata = pd.DataFrame(
        {
            "parent_asin": ["parent-a", "no-reviews"],
            "title": ["Product A", "Product B"],
            "price": ["None", "12.99"],
            "categories": [[], []],
        }
    )
    return reviews, metadata


class DataInspectionTests(unittest.TestCase):
    def test_missing_representations_are_counted_separately(self) -> None:
        result = _column_quality(
            pd.Series([None, "", "  ", [], pd.array([], dtype=object).to_numpy(), "None", "none", "x"], dtype=object)
        )
        self.assertEqual(
            result,
            {
                "null": 1,
                "blank_string": 2,
                "empty_list": 2,
                "literal_none_string": 1,
            },
        )

    def test_inspection_validates_join_and_empty_categories(self) -> None:
        reviews, metadata = sample_frames()
        report = inspect_frames(reviews, metadata)
        relation = report["parent_asin_relationship"]
        self.assertTrue(relation["all_review_rows_preserved"])
        self.assertEqual(relation["review_rows_after_left_join"], 3)
        self.assertEqual(relation["review_parent_ids_without_metadata"], 1)
        self.assertEqual(relation["metadata_parent_ids_without_reviews"], 1)
        self.assertEqual(report["metadata"]["quality_by_column"]["categories"]["empty_list"], 2)
        self.assertNotEqual(
            report["review_identifier_distinction"]["asin_distinct_non_null_count"],
            report["review_identifier_distinction"]["parent_asin_distinct_non_null_count"],
        )

    def test_inspection_rejects_duplicate_metadata_keys(self) -> None:
        reviews, metadata = sample_frames()
        metadata = pd.concat([metadata, metadata.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            inspect_frames(reviews, metadata)


class PreprocessingTests(unittest.TestCase):
    def test_preprocessing_preserves_rows_ids_empty_categories_and_orphans(self) -> None:
        reviews, metadata = sample_frames()
        clean_reviews, clean_metadata, summary = preprocess_frames(reviews, metadata)

        self.assertEqual(len(clean_reviews), len(reviews))
        self.assertEqual(len(clean_metadata), len(metadata))
        self.assertTrue(summary["review_rows_preserved"])
        self.assertEqual(summary["join"]["matched_review_rows"], 2)
        self.assertEqual(summary["join"]["unmatched_review_rows"], 1)
        self.assertEqual(summary["join"]["metadata_products_without_reviews"], 1)
        self.assertEqual(summary["transformations"]["review_rows_dropped"], 0)
        self.assertEqual(clean_reviews["asin"].tolist(), reviews["asin"].tolist())
        self.assertEqual(clean_reviews["parent_asin"].tolist(), reviews["parent_asin"].tolist())
        self.assertTrue(clean_metadata["categories"].map(lambda value: value == []).all())
        self.assertTrue(pd.isna(clean_metadata.loc[0, "price"]))
        self.assertEqual(summary["transformations"]["metadata_price_literal_none_to_null_count"], 1)
        self.assertEqual(clean_reviews["timestamp"].tolist(), reviews["timestamp"].tolist())
        self.assertIsInstance(clean_reviews["review_datetime"].dtype, pd.DatetimeTZDtype)
        self.assertEqual(str(clean_reviews["review_datetime"].dt.tz), "UTC")

    def test_preprocessing_rejects_duplicate_metadata_keys(self) -> None:
        reviews, metadata = sample_frames()
        metadata = pd.concat([metadata, metadata.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            preprocess_frames(reviews, metadata)


if __name__ == "__main__":
    unittest.main()
