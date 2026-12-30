"""Log existing or newly measured NexaRecommend evaluations to MLflow."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from contextlib import nullcontext
from pathlib import Path
from typing import Any


def _flatten(value: Any, prefix: str = "") -> dict[str, str]:
    """Flatten nested configuration into MLflow-safe scalar parameters."""
    result: dict[str, str] = {}
    if isinstance(value, dict):
        for key in sorted(value):
            name = f"{prefix}.{key}" if prefix else str(key)
            result.update(_flatten(value[key], name))
    elif isinstance(value, list):
        result[prefix] = json.dumps(value, sort_keys=True, separators=(",", ":"))
    elif value is not None:
        result[prefix] = str(value).lower() if isinstance(value, bool) else str(value)
    return result


def _git_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True,
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit or None


def _finite_metrics(values: dict[str, Any], prefix: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for key, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if math.isfinite(number):
            metric_name = key.replace("@", "_at_").replace("-", "_")
            result[f"{prefix}.{metric_name}"] = number
    return result


def _metric_set(report: dict[str, Any], variant: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for split in ("validation", "test"):
        for model, values in report.get("metrics", {}).get(split, {}).items():
            metrics.update(_finite_metrics(values, f"{split}.{model}"))
    rating = report.get("rating_prediction", {}).get("metrics", {})
    metrics.update(_finite_metrics(rating, "rating_prediction"))

    hybrid = report.get("hybrid_tuning", {})
    tuning = hybrid.get("tuning", {})
    candidates = tuning.get("candidate_validation_ndcg@10", {})
    if variant == "baseline":
        validation_ndcg = report.get("metrics", {}).get("validation", {}).get("hybrid_baseline", {}).get("ndcg@10")
        selected_test = hybrid.get("baseline_test_metrics") or {}
    else:
        candidate = tuning.get("selected_candidate")
        validation_ndcg = candidates.get(f"hybrid_{candidate}") if candidate else None
        if candidate == "baseline":
            validation_ndcg = candidates.get("hybrid_baseline")
        selected_test = hybrid.get("selected_test_metrics") or {}
    if isinstance(validation_ndcg, (int, float)) and math.isfinite(float(validation_ndcg)):
        metrics["hybrid.validation_ndcg_at_10"] = float(validation_ndcg)
    for key in ("ndcg@10", "recall@10", "map@10"):
        value = selected_test.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            metrics[f"hybrid.test_{key.replace('@', '_at_')}"] = float(value)
    return metrics


def _run_parameters(
    report: dict[str, Any],
    config: dict[str, Any],
    config_root: Path,
    variant: str,
    origin: str,
    commit: str | None,
) -> dict[str, str]:
    params = _flatten(config, "evaluation")
    for key, value in report.get("reproducibility", {}).items():
        if value is not None:
            params[f"dataset.{key}"] = str(value)
    params["experiment.origin"] = origin
    params["hybrid.variant"] = variant
    params["hybrid.test_used_for_selection"] = "false"
    if commit:
        params["git.commit"] = commit
    hybrid = report.get("hybrid_tuning", {})
    weights = hybrid.get("baseline_weights" if variant == "baseline" else "tuning", {})
    if variant != "baseline" and isinstance(weights, dict):
        weights = weights.get("selected_weights", {})
    if isinstance(weights, dict):
        for name, value in weights.items():
            if isinstance(value, (int, float)):
                params[f"hybrid.weight.{name}"] = str(value)
    if variant != "baseline":
        tuning = hybrid.get("tuning", {})
        params["hybrid.selected_candidate"] = str(tuning.get("selected_candidate", "unavailable"))
        params["hybrid.selection_metric"] = str(tuning.get("selection_metric", "ndcg@10"))
        params["hybrid.validation_users"] = str(tuning.get("validation_relevant_users", "unknown"))
    params["evaluation.test_used_for_fitting_or_selection"] = "false"

    # Capture the configured recommender JSON files in addition to the evaluation config.
    for key, value in config.get("inputs", {}).items():
        if not key.endswith("_config") or not isinstance(value, str):
            continue
        path = Path(value)
        path = path if path.is_absolute() else config_root / path
        if path.is_file():
            try:
                params.update(_flatten(json.loads(path.read_text(encoding="utf-8")), key))
            except (OSError, json.JSONDecodeError):
                params[f"{key}.read_error"] = "true"
    return {key[:250]: value[:500] for key, value in params.items()}


def log_evaluation_runs(
    report: dict[str, Any],
    config: dict[str, Any],
    artifact_paths: dict[str, str | Path],
    *,
    root: str | Path,
    experiment_name: str | None = None,
    origin: str = "new_evaluation",
    mlflow_module: Any | None = None,
) -> list[str]:
    """Log separate baseline/tuned runs and return their MLflow run IDs.

    ``origin='historical_import'`` identifies a pre-existing report that was not
    produced by the current call. It never executes evaluation code itself.
    """
    if origin not in {"new_evaluation", "historical_import"}:
        raise ValueError("origin must be 'new_evaluation' or 'historical_import'")
    if mlflow_module is None:
        import mlflow as mlflow_module  # optional development dependency

    root_path = Path(root).resolve()
    uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow_module.set_tracking_uri(uri)
    name = experiment_name or os.getenv("NEXARECOMM_MLFLOW_EXPERIMENT", "NexaRecommend Evaluation")
    artifact_root = os.getenv("NEXARECOMM_MLFLOW_ARTIFACT_ROOT")
    experiment = mlflow_module.get_experiment_by_name(name)
    if experiment is None and artifact_root:
        mlflow_module.create_experiment(name, artifact_location=artifact_root)
    mlflow_module.set_experiment(name)

    tuning = report.get("hybrid_tuning", {}).get("tuning", {})
    has_tuned_selection = (
        tuning.get("status") == "selected_on_validation"
        and bool(tuning.get("selected_weights"))
        and report.get("hybrid_tuning", {}).get("selected_test_metrics") is not None
    )
    variants = ["baseline"] + (["tuned"] if has_tuned_selection else [])
    commit = _git_commit(root_path)
    config_root = root_path
    run_ids: list[str] = []
    for variant in variants:
        run_name = f"hybrid-{variant}-{origin.replace('_', '-')}"
        context = mlflow_module.start_run(run_name=run_name)
        with context as active_run:
            mlflow_module.set_tag("experiment.origin", origin)
            mlflow_module.set_tag("hybrid.variant", variant)
            mlflow_module.set_tag("evaluation.test_used_for_selection", "false")
            if commit:
                mlflow_module.set_tag("git.commit", commit)
            params = _run_parameters(report, config, config_root, variant, origin, commit)
            if hasattr(mlflow_module, "log_params"):
                mlflow_module.log_params(params)
            else:  # useful for minimal MLflow-compatible clients
                for key, value in params.items():
                    mlflow_module.log_param(key, value)
            values = _metric_set(report, variant)
            if values:
                mlflow_module.log_metrics(values)
            for label, path_value in artifact_paths.items():
                path = Path(path_value)
                if not path.is_absolute():
                    path = root_path / path
                if path.is_file():
                    mlflow_module.log_artifact(str(path), artifact_path="evaluation")
            run = getattr(active_run, "info", None)
            run_id = getattr(run, "run_id", None)
            if not run_id:
                run_id = getattr(active_run, "run_id", None)
            if run_id:
                run_ids.append(str(run_id))
    return run_ids


def _load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact_paths(root: Path, config: dict[str, Any]) -> dict[str, Path]:
    return {
        label: (Path(value) if Path(value).is_absolute() else root / value)
        for label, value in config.get("outputs", {}).items()
        if label in {"json_report", "markdown_report", "metrics_csv", "effective_config"}
    }


def import_existing(config_path: str | Path, experiment_name: str | None = None) -> list[str]:
    """Import current report files as historical MLflow runs without evaluation."""
    config_file = Path(config_path).resolve()
    root = config_file.parent.parent
    config = _load_config(config_file)
    paths = _artifact_paths(root, config)
    report_path = paths.get("json_report")
    if report_path is None or not report_path.is_file():
        raise FileNotFoundError("Configured historical evaluation JSON report does not exist")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return log_evaluation_runs(
        report, config, paths, root=root, experiment_name=experiment_name,
        origin="historical_import",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/evaluation.json")
    parser.add_argument("--experiment-name")
    parser.add_argument("--import-existing", action="store_true")
    args = parser.parse_args()
    run_ids = import_existing(args.config, args.experiment_name)
    print(f"Imported historical evaluation as {len(run_ids)} MLflow run(s): {', '.join(run_ids)}")


if __name__ == "__main__":
    main()
