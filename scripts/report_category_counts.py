"""Export per-category decisions from an existing recorded evaluation."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from download_resources import ROOT


def category_counts(data, route):
    scored = data[route]
    by_category = defaultdict(list)
    for row in scored["rows"]:
        by_category[row["actual_category"]].append(row)
    if set(by_category) != set(scored["categories"]):
        raise ValueError("Category records do not match the metric table.")
    result = []
    for category in data["classifier"]["categories"]:
        rows = by_category[category]
        if len(rows) != scored["categories"][category]["count"]:
            raise ValueError(f"Unexpected report sample count for {category}.")
        tp = sum(row["defect"] and row["prediction"] for row in rows)
        fn = sum(row["defect"] and not row["prediction"] for row in rows)
        fp = sum(not row["defect"] and row["prediction"] for row in rows)
        tn = sum(not row["defect"] and not row["prediction"] for row in rows)
        right = sum(row["predicted_category"] == category for row in rows)
        result.append({
            "category": category, "images": len(rows), "category_correct": right,
            "category_wrong": len(rows) - right, "defective": tp + fn, "detected": tp, "missed": fn,
            "normal": tn + fp, "normal_correct": tn, "false_alarm": fp,
            "defect_recall_pct": round(100 * tp / (tp + fn), 2),
            "image_auroc_pct": round(100 * scored["categories"][category]["image_auroc"], 2),
        })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--route", choices=["automatic", "oracle"], default="automatic")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.report.read_text("utf-8"))
    rows = category_counts(data, args.route)
    labels = {entry["id"]: entry["name_tr"] for entry in json.loads(
        (ROOT / "configs/categories.json").read_text("utf-8"))["categories"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["category_name", *rows[0]])
        writer.writeheader()
        writer.writerows({"category_name": labels[row["category"]], **row} for row in rows)
    print(f"{len(rows)} categories and {sum(row['images'] for row in rows)} images: {args.output}", flush=True)


if __name__ == "__main__":
    main()
