"""Train the configured hybrid on processed data and save examples/diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from nexarecommend.recommenders.hybrid import HybridRecommender


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if hasattr(value, "item"):
        return _clean(value.item())
    if pd.isna(value):
        return None
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sample_ids(reviews: pd.DataFrame) -> list[dict[str, Any]]:
    counts = reviews.loc[reviews.user_id.notna() & reviews.parent_asin.notna()].groupby("user_id").parent_asin.nunique()
    samples = []
    for label, predicate in (
        ("single_interaction", lambda x: x == 1),
        ("two_to_four_interactions", lambda x: 2 <= x <= 4),
        ("five_or_more_interactions", lambda x: x >= 5),
    ):
        eligible = counts.loc[counts.map(predicate)].sort_index()
        if len(eligible):
            user_id = eligible.index[0]
            samples.append({"history_group": label, "user_id": user_id, "history_size": int(eligible.iloc[0])})
    return samples


def generate_report(config_path: str | Path = "configs/hybrid.json") -> dict[str, Any]:
    path = Path(config_path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    root = path.parent.parent

    def resolve(value: str) -> Path:
        target = Path(value)
        return target if target.is_absolute() else root / target

    reviews_path = resolve(config["inputs"]["reviews"])
    metadata_path = resolve(config["inputs"]["metadata"])
    reviews = pd.read_parquet(reviews_path, columns=["user_id", "asin", "parent_asin", "rating"])
    metadata = pd.read_parquet(metadata_path)
    model = HybridRecommender.from_config(path).fit(reviews, metadata)
    samples = []
    for sample in _sample_ids(reviews):
        recommendations = model.recommend(sample["user_id"])
        diagnostics = dict(model.last_recommendation_diagnostics_)
        sample["recommendations"] = [
            {key: _clean(value) for key, value in row.items()}
            for row in recommendations.to_dict(orient="records")
        ]
        sample["diagnostics"] = diagnostics
        # User IDs are only used to query the model and are not written to reports.
        sample.pop("user_id")
        samples.append(sample)

    component_fit = {}
    for name, component in model.components.items():
        component_fit[name] = _clean(
            getattr(component, "fit_diagnostics_", None)
            or getattr(component, "diagnostics_", None)
        )
    unique_user_counts = reviews.loc[reviews.user_id.notna()].groupby("user_id").parent_asin.nunique()
    one_interaction_users = int((unique_user_counts == 1).sum())
    warnings = []
    for field in ("user_id", "parent_asin", "rating"):
        count = int(reviews[field].isna().sum())
        if count:
            warnings.append(f"{count} review rows have null {field}; affected models may exclude them.")
    if one_interaction_users:
        warnings.append(f"{one_interaction_users} users have only one distinct observed product; personalized predictions for them have limited history.")
    pop_diag = component_fit.get("popularity") or {}
    if pop_diag.get("reviewed_products_without_metadata", 0):
        warnings.append(f"{pop_diag['reviewed_products_without_metadata']} reviewed products lack metadata titles.")
    warnings.append("Candidate-list min-max normalization is request-relative and not probability calibration.")
    report = {
        "report_version": 1,
        "model": "weighted_candidate_normalized_hybrid",
        "result_type": "model outputs, not evaluation results",
        "score_formula": "sum(weight_m * normalized_score_m) over available component scores; missing component scores are omitted, not imputed",
        "normalization": {
            "method": model.normalization,
            "formula": "(score - candidate_min) / (candidate_max - candidate_min)",
            "constant_candidate_list_value": 0.5,
            "non_finite_policy": "exclude that model candidate score and record invalid count",
            "limitation": "Candidate-list min-max values depend on each request's candidate set and are not calibrated probabilities; changing candidate limits can change normalized scores.",
        },
        "weights": model.weights,
        "candidate_limits": model.candidate_limits,
        "component_names": list(model.components),
        "component_fit_status": model.fit_diagnostics_["component_status"],
        "component_fit_errors": model.fit_diagnostics_["component_fit_errors"],
        "component_fit_diagnostics": component_fit,
        "dataset_quality": {
            "review_rows": int(len(reviews)),
            "unique_users": int(reviews.user_id.nunique(dropna=True)),
            "unique_parent_asin_products": int(reviews.parent_asin.nunique(dropna=True)),
            "null_user_id_rows": int(reviews.user_id.isna().sum()),
            "null_parent_asin_rows": int(reviews.parent_asin.isna().sum()),
            "null_rating_rows": int(reviews.rating.isna().sum()),
            "metadata_rows": int(len(metadata)),
            "users_with_one_distinct_interaction": one_interaction_users,
        },
        "warnings": warnings,
        "sample_recommendations": samples,
        "fallback_policy": "If no candidate is returned by any personalized model, return normalized popularity candidates labeled popularity_fallback; fallback scores are not represented as personalized model scores.",
        "reproducibility": {
            "reviews_path": str(reviews_path),
            "metadata_path": str(metadata_path),
            "config_path": str(path),
            "reviews_sha256": _sha256(reviews_path),
            "metadata_sha256": _sha256(metadata_path),
            "config_sha256": _sha256(path),
            "component_config_sha256": {
                name: _sha256(resolve(value))
                for name, value in config["component_configs"].items()
            },
            "content_history_selection": model.fit_diagnostics_["content_history_selection"],
        },
        "outputs": {
            "json_report": str(config["outputs"]["json_report"]),
            "markdown_report": str(config["outputs"]["markdown_report"]),
        },
    }
    json_path = resolve(config["outputs"]["json_report"])
    markdown_path = resolve(config["outputs"]["markdown_report"])
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(_clean(report), indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return report


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Hybrid recommendation report", "",
        "These are model outputs, not evaluation results.", "",
        f"- Weights: `{json.dumps(report['weights'], sort_keys=True)}`.",
        f"- Normalization: `{report['normalization']['method']}`; constant lists map to 0.5.",
        f"- Candidate limits: `{json.dumps(report['candidate_limits'], sort_keys=True)}`.",
        f"- Review rows: {report['dataset_quality']['review_rows']:,}; users: {report['dataset_quality']['unique_users']:,}; `parent_asin` products: {report['dataset_quality']['unique_parent_asin_products']:,}.",
        "- Per-product hybrid score is the weighted sum of available component scores; missing component scores are omitted, not imputed. A one-model candidate therefore keeps only that model's configured weight.",
        "- Candidate-list min-max scores are request-relative, not calibrated probabilities; candidate limits can change them.",
        f"- Data/availability warnings: `{json.dumps(report['warnings'], ensure_ascii=False)}`.",
        "", "## Sample recommendations", "",
    ]
    for sample in report["sample_recommendations"]:
        lines.extend([f"### {sample['history_group']} (history size {sample['history_size']})", ""])
        counts = sample["diagnostics"]["candidate_counts"]
        lines.append(f"Candidate counts: `{json.dumps(counts, sort_keys=True)}`; merged unique: {sample['diagnostics']['merged_unique_candidate_count']}; fallback used: {sample['diagnostics']['fallback_used']}.")
        lines.extend(["", "| Rank | parent_asin | Title | Hybrid | Popularity | Content | Collaborative | SVD | Contributing models |", "|---:|---|---|---:|---:|---:|---:|---:|---|"])
        for item in sample["recommendations"]:
            def display(key: str) -> str:
                value = item[key]
                return "—" if value is None else f"{value:.6f}"
            title = item["title"] or "(missing title)"
            lines.append(f"| {item['rank']} | `{item['parent_asin']}` | {title} | {display('hybrid_score')} | {display('popularity_score')} | {display('content_score')} | {display('collaborative_score')} | {display('svd_score')} | {', '.join(item['contributing_models'])} |")
        lines.append("")
    lines.extend(["## Availability and limitations", "", f"- Component fit status: `{json.dumps(report['component_fit_status'], sort_keys=True)}`.", f"- Component fit errors: `{json.dumps(report['component_fit_errors'], sort_keys=True)}`.", f"- Fallback: {report['fallback_policy']}", "- The initial weights are engineering defaults, not optimized through evaluation.", "- Candidate-list normalization can make relative scores sensitive to candidate limits and does not establish that recommendations outperform component models.", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/hybrid.json")
    args = parser.parse_args()
    report = generate_report(args.config)
    print(f"JSON report: {report['outputs']['json_report']}")
    for sample in report["sample_recommendations"]:
        counts = sample["diagnostics"]["candidate_counts"]
        print(f"{sample['history_group']}: candidates={counts}; merged={sample['diagnostics']['merged_unique_candidate_count']}; fallback={sample['diagnostics']['fallback_used']}")


if __name__ == "__main__":
    main()
