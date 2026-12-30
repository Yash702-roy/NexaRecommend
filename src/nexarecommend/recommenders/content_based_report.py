"""Generate reproducible content-similarity diagnostics and examples."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nexarecommend.recommenders.content_based import ContentBasedRecommender


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def generate_report(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = config_path.resolve().parent.parent

    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else root / path

    metadata_path = resolve(config["metadata_input"])
    metadata = pd.read_parquet(metadata_path)
    model = ContentBasedRecommender.from_config(config_path).fit(metadata)
    assert model.diagnostics_ is not None
    assert model.tfidf_matrix_ is not None

    candidate_indices = np.flatnonzero(model.tfidf_matrix_.getnnz(axis=1))
    candidate_indices = sorted(
        candidate_indices.tolist(),
        key=lambda index: metadata.iloc[index]["parent_asin"],
    )
    sample_count = int(config.get("sample_source_count", 3))
    samples: list[dict[str, Any]] = []
    candidates_checked = 0
    for source_index in candidate_indices:
        if len(samples) >= sample_count or candidates_checked >= max(100, sample_count * 50):
            break
        candidates_checked += 1
        source_id = metadata.iloc[source_index]["parent_asin"]
        recommendations = model.recommend_similar(source_id)
        if recommendations.empty:
            continue
        sample_rows = [
            {key: _json_value(value) for key, value in row.items()}
            for row in recommendations.to_dict(orient="records")
        ]
        samples.append(
            {
                "source_parent_asin": source_id,
                "source_title": _json_value(metadata.iloc[source_index].get("title", pd.NA)),
                "recommendations": sample_rows,
            }
        )

    diagnostics = model.diagnostics_
    json_path = resolve(config["outputs"]["json_report"])
    markdown_path = resolve(config["outputs"]["markdown_report"])
    report: dict[str, Any] = {
        "report_version": 1,
        "model": "tfidf_item_to_item",
        "result_type": "item-to-item similarity recommendations; not evaluation results",
        "similarity_method": "cosine similarity from one sparse L2-normalized TF-IDF row multiplied by the sparse catalog matrix",
        "source_file": {
            "path": str(metadata_path),
            "size_bytes": metadata_path.stat().st_size,
            "sha256": _sha256(metadata_path),
        },
        "configuration": {
            "path": str(config_path),
            "sha256": _sha256(config_path),
            "text_fields_configured": config["text_fields"],
            "tfidf": config["tfidf"],
            "top_n": int(config["top_n"]),
            "sample_source_count_requested": sample_count,
            "sample_source_count_with_matches": len(samples),
        },
        "diagnostics": diagnostics,
        "sample_similar_products": samples,
        "outputs": {
            "json_report": str(config["outputs"]["json_report"]),
            "markdown_report": str(config["outputs"]["markdown_report"]),
        },
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return report


def _markdown(report: dict[str, Any]) -> str:
    diagnostics = report["diagnostics"]
    lines = [
        "# Content-based recommendation report",
        "",
        "These are item-to-item similarity recommendations, not evaluation results and not personalized user recommendations.",
        "",
        "## Dataset and text diagnostics",
        "",
        f"- Metadata products: {diagnostics['product_count']:,}.",
        f"- Products with usable text: {diagnostics['products_with_usable_text']:,}.",
        f"- Products without usable text: {diagnostics['products_without_usable_text']:,}.",
        f"- Products with nonzero TF-IDF vectors: {diagnostics['products_with_nonzero_tfidf_vectors']:,}.",
        f"- Selected text fields: {', '.join(diagnostics['selected_text_fields']) or '(none present)'}.",
        f"- Configured fields absent from metadata: {', '.join(diagnostics['configured_text_fields_absent_from_metadata']) or '(none)'}.",
        f"- Candidate fields absent from metadata: {', '.join(diagnostics['candidate_text_fields_absent_from_metadata']) or '(none)'}.",
        "",
        "### Field quality counts",
        "",
        "| Field | Null | Blank string | Literal missing string | Empty list | Usable value |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for field, counts in diagnostics["field_quality"].items():
        lines.append(
            f"| `{field}` | {counts['null']:,} | {counts['blank_string']:,} | "
            f"{counts['literal_missing_string']:,} | {counts['empty_list']:,} | "
            f"{counts['usable_value']:,} |"
        )
    lines += [
        "",
        "## TF-IDF and sparse storage",
        "",
        f"- Vocabulary size: {diagnostics['vocabulary_size']:,}.",
        f"- Matrix shape: `{diagnostics['matrix_shape']}`.",
        f"- Nonzero entries: {diagnostics['matrix_nnz']:,}.",
        f"- CSR storage: {diagnostics['matrix_total_storage_bytes']:,} bytes "
        f"(data {diagnostics['matrix_data_bytes']:,}, indices {diagnostics['matrix_indices_bytes']:,}, "
        f"indptr {diagnostics['matrix_indptr_bytes']:,}).",
        f"- Vectorizer configuration: `{json.dumps(report['configuration']['tfidf'], sort_keys=True)}`.",
        "- Similarity is computed for one source row at a time; no dense all-pairs matrix is built.",
        "",
        "## Sample similar products",
        "",
    ]
    if not report["sample_similar_products"]:
        lines.append("No source products with positive catalog similarities were found in the bounded deterministic sample.")
    for sample in report["sample_similar_products"]:
        title = sample["source_title"] if sample["source_title"] is not None else "(missing title)"
        lines += [
            f"### `{sample['source_parent_asin']}` — {title}",
            "",
            "| Rank | parent_asin | Title | Cosine similarity |",
            "|---:|---|---|---:|",
        ]
        for item in sample["recommendations"]:
            item_title = item["title"] if item["title"] is not None else "(missing title)"
            lines.append(
                f"| {item['rank']} | `{item['parent_asin']}` | {item_title} | {item['similarity']:.6f} |"
            )
        lines.append("")
    lines += [
        "## Reproduction inputs",
        "",
        f"- Metadata input: `{report['source_file']['path']}` (SHA-256 `{report['source_file']['sha256']}`).",
        f"- Configuration: `{report['configuration']['path']}` (SHA-256 `{report['configuration']['sha256']}`).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/content_based.json")
    args = parser.parse_args()
    report = generate_report(args.config)
    diagnostics = report["diagnostics"]
    print(f"JSON report: {report['outputs']['json_report']}")
    print(
        f"products={diagnostics['product_count']:,}; "
        f"usable_text={diagnostics['products_with_usable_text']:,}; "
        f"vocabulary={diagnostics['vocabulary_size']:,}; "
        f"matrix={diagnostics['matrix_shape']}"
    )


if __name__ == "__main__":
    main()
