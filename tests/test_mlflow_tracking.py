import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from nexarecommend.evaluation.mlflow_tracking import log_evaluation_runs


def _report():
    return {
        "reproducibility": {"reviews_sha256": "review-hash", "metadata_sha256": "meta-hash", "seed": 42},
        "metrics": {
            "validation": {
                "hybrid_baseline": {"ndcg@10": 0.1, "catalog_coverage": 0.2},
                "hybrid_content_emphasis": {"ndcg@10": 0.3},
            },
            "test": {
                "hybrid_baseline": {"ndcg@10": 0.11, "recall@10": 0.21, "map@10": 0.31},
                "hybrid_tuned": {"ndcg@10": 0.22},
            },
        },
        "rating_prediction": {"metrics": {"mae": 0.5, "rmse": 0.7, "count": 10, "unsupported_heldout_pairs": 0}},
        "hybrid_tuning": {
            "baseline_weights": {"popularity": 0.15, "content_based": 0.25, "collaborative": 0.3, "svd": 0.3},
            "baseline_test_metrics": {"ndcg@10": 0.11, "recall@10": 0.21, "map@10": 0.31},
            "selected_test_metrics": {"ndcg@10": 0.22, "recall@10": 0.32, "map@10": 0.42},
            "tuning": {
                "status": "selected_on_validation",
                "selected_candidate": "content_emphasis",
                "selected_weights": {"popularity": 0.1, "content_based": 0.4, "collaborative": 0.25, "svd": 0.25},
                "candidate_validation_ndcg@10": {"hybrid_content_emphasis": 0.3},
                "selection_metric": "ndcg@10",
                "validation_relevant_users": 20,
                "test_used_for_selection": False,
            },
        },
    }


class MlflowTrackingTests(unittest.TestCase):
    def setUp(self):
        self.mlflow = MagicMock()
        self.mlflow.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="1")
        self.runs = []
        for run_id in ("run-baseline", "run-tuned"):
            context = MagicMock()
            context.__enter__.return_value = SimpleNamespace(info=SimpleNamespace(run_id=run_id))
            context.__exit__.return_value = False
            self.runs.append(context)
        self.mlflow.start_run.side_effect = self.runs

    def test_logs_distinct_baseline_and_validation_tuned_runs(self):
        paths = {"json_report": "missing.json", "markdown_report": "missing.md", "metrics_csv": "missing.csv", "effective_config": "missing-config.json"}
        with patch("nexarecommend.evaluation.mlflow_tracking._git_commit", return_value="abc123"):
            ids = log_evaluation_runs(_report(), {"split": {"seed": 42}}, paths, root=Path.cwd(), mlflow_module=self.mlflow)
        self.assertEqual(ids, ["run-baseline", "run-tuned"])
        self.assertEqual(self.mlflow.start_run.call_args_list[0].kwargs["run_name"], "hybrid-baseline-new-evaluation")
        self.assertEqual(self.mlflow.start_run.call_args_list[1].kwargs["run_name"], "hybrid-tuned-new-evaluation")
        logged_params = [call.args[0] for call in self.mlflow.log_params.call_args_list]
        self.assertEqual(logged_params[0]["hybrid.weight.popularity"], "0.15")
        self.assertEqual(logged_params[1]["hybrid.weight.content_based"], "0.4")
        self.assertEqual(logged_params[1]["hybrid.test_used_for_selection"], "false")
        self.assertTrue(any("evaluation.split.seed" in p for p in logged_params))
        self.assertEqual(self.mlflow.set_tag.call_count, 8)
        metric_calls = [call.args[0] for call in self.mlflow.log_metrics.call_args_list]
        self.assertEqual(metric_calls[0]["hybrid.test_ndcg_at_10"], 0.11)
        self.assertEqual(metric_calls[1]["hybrid.validation_ndcg_at_10"], 0.3)
        self.assertEqual(metric_calls[1]["hybrid.test_map_at_10"], 0.42)
        self.assertEqual(metric_calls[1]["rating_prediction.mae"], 0.5)

    def test_missing_git_and_optional_fields_are_supported(self):
        report = {"metrics": {"test": {"popularity": {"ndcg@10": 0.0}}}, "hybrid_tuning": {"tuning": {"status": "not_selected"}}}
        with patch("nexarecommend.evaluation.mlflow_tracking._git_commit", return_value=None):
            ids = log_evaluation_runs(report, {}, {}, root=Path.cwd(), origin="historical_import", mlflow_module=self.mlflow)
        self.assertEqual(ids, ["run-baseline"])
        params = self.mlflow.log_params.call_args.args[0]
        self.assertNotIn("git.commit", params)
        self.assertEqual(params["experiment.origin"], "historical_import")

    def test_logs_existing_artifacts_without_logging_data(self):
        with self.subTest("artifact"):
            artifact = Path(__file__)
            with patch("nexarecommend.evaluation.mlflow_tracking._git_commit", return_value=None):
                log_evaluation_runs(_report(), {}, {"report": artifact}, root=Path.cwd(), mlflow_module=self.mlflow)
        self.assertEqual(self.mlflow.log_artifact.call_count, 2)
        self.assertTrue(all(call.kwargs["artifact_path"] == "evaluation" for call in self.mlflow.log_artifact.call_args_list))

    def test_mlflow_failures_propagate_to_caller(self):
        self.mlflow.set_experiment.side_effect = RuntimeError("tracker unavailable")
        with self.assertRaisesRegex(RuntimeError, "tracker unavailable"):
            log_evaluation_runs(_report(), {}, {}, root=Path.cwd(), mlflow_module=self.mlflow)


if __name__ == "__main__":
    unittest.main()
