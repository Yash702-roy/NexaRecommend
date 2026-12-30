"""Command-line entry point for reproducible All_Beauty inspection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from nexarecommend.data.inspection import inspect_parquet_files, write_inspection_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dataset_inspection.json")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = config_path.resolve().parent.parent

    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else root / path

    report = inspect_parquet_files(
        resolve(config["inputs"]["reviews"]), resolve(config["inputs"]["metadata"])
    )
    report["configuration"] = {
        "path": str(config_path),
        "sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "values": config,
    }
    json_path = resolve(config["outputs"]["report_json"])
    markdown_path = resolve(config["outputs"]["report_markdown"])
    write_inspection_report(report, json_path, markdown_path)
    print(f"Inspection JSON: {json_path}")
    print(f"Inspection Markdown: {markdown_path}")
    print(
        "Rows: reviews={:,}, metadata={:,}; review rows preserved by join={}".format(
            report["reviews"]["row_count"],
            report["metadata"]["row_count"],
            report["parent_asin_relationship"]["all_review_rows_preserved"],
        )
    )


if __name__ == "__main__":
    main()
