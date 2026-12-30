import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


class DvcPipelineTests(unittest.TestCase):
    def test_pipeline_uses_inspection_preprocessing_and_validation(self):
        pipeline = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))
        self.assertEqual(set(pipeline["stages"]), {"inspect", "preprocess", "validate_processed"})
        self.assertIn("nexarecommend.data.inspect_dataset", pipeline["stages"]["inspect"]["cmd"])
        self.assertIn("nexarecommend.data.preprocess_dataset", pipeline["stages"]["preprocess"]["cmd"])
        self.assertIn("nexarecommend.data.validate_processed", pipeline["stages"]["validate_processed"]["cmd"])
        for stage in pipeline["stages"].values():
            self.assertFalse(any("evaluation_report" in str(path) for path in stage.get("outs", [])))

    def test_raw_pointer_files_track_only_configured_parquet_sources(self):
        expected = (
            ROOT / "data/raw/raw_review_All_Beauty/full-00000-of-00001.parquet.dvc",
            ROOT / "data/raw/raw_meta_All_Beauty/full-00000-of-00001.parquet.dvc",
        )
        for pointer in expected:
            self.assertTrue(pointer.is_file(), str(pointer))
            self.assertIn("full-00000-of-00001.parquet", pointer.read_text(encoding="utf-8"))
        config = (ROOT / ".dvc/config").read_text(encoding="utf-8")
        self.assertIn('url = ../.dvc-storage', config)


if __name__ == "__main__":
    unittest.main()
