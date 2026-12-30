import unittest

import pandas as pd

from nexarecommend.data.validate_processed import validate_frames


class ProcessedValidationTests(unittest.TestCase):
    def test_valid_many_to_one_join_preserves_every_review_row(self):
        reviews = pd.DataFrame(
            {
                "asin": ["a1", "a2", "a3"],
                "parent_asin": ["p1", "p1", "p2"],
                "user_id": ["u1", "u2", "u3"],
                "rating": [5.0, 4.0, 3.0],
                "timestamp": [1, 2, 3],
            }
        )
        metadata = pd.DataFrame({"parent_asin": ["p1", "p2", "p3"], "title": ["one", "two", "unused"]})
        result = validate_frames(reviews, metadata, expected_review_rows=3, expected_metadata_rows=3)
        self.assertTrue(result["valid"])
        self.assertTrue(result["review_metadata_join"]["all_review_rows_preserved"])
        self.assertEqual(result["review_metadata_join"]["unmatched_review_rows"], 0)
        self.assertEqual(result["metadata"]["rows"], 3)
        self.assertEqual(result["reviews"]["unique_asin"], 3)

    def test_unmatched_reviews_are_counted_not_dropped(self):
        reviews = pd.DataFrame({"asin": ["a1"], "parent_asin": ["missing"], "user_id": ["u"], "rating": [4], "timestamp": [1]})
        metadata = pd.DataFrame({"parent_asin": ["p1"]})
        result = validate_frames(reviews, metadata)
        self.assertEqual(result["review_metadata_join"]["review_rows_after"], 1)
        self.assertEqual(result["review_metadata_join"]["unmatched_review_rows"], 1)

    def test_duplicate_metadata_key_is_rejected(self):
        reviews = pd.DataFrame({"asin": ["a1"], "parent_asin": ["p1"], "user_id": ["u"], "rating": [4], "timestamp": [1]})
        metadata = pd.DataFrame({"parent_asin": ["p1", "p1"]})
        with self.assertRaisesRegex(ValueError, "must be unique"):
            validate_frames(reviews, metadata)

    def test_report_row_count_mismatch_is_rejected(self):
        reviews = pd.DataFrame({"asin": ["a1"], "parent_asin": ["p1"], "user_id": ["u"], "rating": [4], "timestamp": [1]})
        metadata = pd.DataFrame({"parent_asin": ["p1"]})
        with self.assertRaisesRegex(ValueError, "differs from preprocessing report"):
            validate_frames(reviews, metadata, expected_review_rows=2)


if __name__ == "__main__":
    unittest.main()
