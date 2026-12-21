"""Explicit final-test entry point. Never invoked by training or the demo."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from download_resources import ROOT, digest, write_json
from prepare_splits import CONFIG, DATA, audit_test, load_split
from vqi_runtime import NORMALIZE, RESIZE, anomaly, load_checkpoint, open_image


def summarise(rows):
    actual = np.array([row["defect"] for row in rows])
    predicted = np.array([row["prediction"] for row in rows])
    scores = [row["score"] for row in rows]
    good = actual == 0
    return dict(count=len(rows), image_auroc=float(roc_auc_score(actual, scores)),
                image_f1=float(f1_score(actual, predicted, zero_division=0)),
                image_accuracy=float(accuracy_score(actual, predicted)),
                image_precision=float(precision_score(actual, predicted, zero_division=0)),
                image_recall=float(recall_score(actual, predicted, zero_division=0)),
                false_positive_rate=float(np.mean(predicted[good])),
                defect_map_dice=float(np.mean([row["dice"] for row in rows if row["defect"]])),
                defect_map_iou=float(np.mean([row["iou"] for row in rows if row["defect"]])))


def evaluate(args):
    torch.set_num_threads(4)
    split_file = ROOT / "data/splits" / f"{args.scope}.json"
    split = load_split(split_file)
    split_hash = digest(split_file)
    categories = split["categories"]
    root = ROOT / "models/checkpoints" / args.run_id
    paths = {category: root / f"{args.model}-{category}" / "model.pt" for category in categories}
    classifier_path = root / "classifier-classifier/model.pt"
    reference = args.report_reference_budget
    if reference:
        classifier_path = ROOT / "models/checkpoints/full-01/classifier-classifier/model.pt"
        baseline = json.loads((ROOT / "results/full-01-efficientad.json").read_text("utf-8"))
        baseline_hashes = {key.replace("\\", "/"): value for key, value in baseline["artifact_hashes"].items()}
        expected = baseline_hashes["classifier-classifier/model.pt"]
        if baseline["split_sha256"] != split_hash or digest(classifier_path) != expected:
            raise ValueError("The frozen full-01 classifier or split changed.")
    output = ROOT / "results" / f"{args.run_id}-{args.model}.json"
    if output.exists():
        raise FileExistsError(output)
    # Verify manifests and freeze artifact bytes before reading any test file.
    all_paths = [classifier_path, *paths.values()]
    hashes = {}
    for path in all_paths:
        run = json.loads((path.parent / "run.json").read_text("utf-8"))
        is_reference_artifact = reference and path != classifier_path
        profile = "reference-budget" if is_reference_artifact else "full"
        if run["status"] != "complete" or run["profile"] != profile or run["split_sha256"] != split_hash:
            raise ValueError(f"Evaluation requires a complete {profile} model and matching split: {path}")
        if is_reference_artifact and (
            run.get("step") != 70_000 or run.get("config") != CONFIG["reference-budget"]
            or run.get("seed") != CONFIG["seed"] or run.get("kind") != "efficientad"
            or run.get("categories") != [path.parent.name.removeprefix("efficientad-")]
        ):
            raise ValueError(f"Reference report requires the fixed 70,000-step experiment: {path}")
        name = ("full-01/classifier-classifier/model.pt" if reference and path == classifier_path
                else str(path.relative_to(root)))
        hashes[name] = digest(path)
    classifier, _ = load_checkpoint(classifier_path, args.device)
    # Audit integrity and exact decoded overlap before any model scores are produced.
    audit_id = args.run_id if reference else args.scope
    cases = audit_test(split_file, ROOT / f"results/{audit_id}-integrity.json")
    rows = {"oracle": [], "automatic": []}
    pixel_aurocs = {route: {} for route in rows}
    model_cache = {}
    with torch.inference_mode():
        for actual, items in cases.items():
            pixel_truth = []
            pixel_scores = {route: [] for route in rows}
            for path, mask_path in items:
                image = open_image(path)
                tensor = RESIZE(image)[None].to(args.device)
                category = categories[int(classifier(NORMALIZE(tensor)).argmax())]
                truth = (np.asarray(open_image(mask_path).convert("L").resize(
                    (256, 256), Image.Resampling.NEAREST)) > 0 if mask_path else
                    np.zeros((256, 256), dtype=bool))
                pixel_truth.append(truth.ravel())
                for route, routed in [("oracle", actual), ("automatic", category)]:
                    if routed not in model_cache:
                        # Keep all artifacts on CPU when not scoring, to bound the GPU working set.
                        model_cache[routed] = load_checkpoint(paths[routed], "cpu")
                    model, info = model_cache[routed]
                    model.to(args.device)
                    score, values = anomaly(model, args.model, tensor)
                    model.to("cpu")
                    pixel_scores[route].append(values.ravel())
                    mask = values > info["pixel_threshold"]
                    intersection = int(np.sum(truth & mask))
                    union = int(np.sum(truth | mask))
                    total = int(np.sum(truth) + np.sum(mask))
                    # Scores share the threshold reference for macro/micro ranking.
                    rows[route].append(dict(actual_category=actual, predicted_category=category,
                                            routed_category=routed, path=path.relative_to(DATA).as_posix(),
                                            defect=mask_path is not None, raw_score=score,
                                            score=score / max(info["image_threshold"], 1e-10),
                                            prediction=score > info["image_threshold"],
                                            dice=2 * intersection / total if total else 1.0,
                                            iou=intersection / union if union else 1.0))
            for route, values in pixel_scores.items():
                pixel_aurocs[route][actual] = float(roc_auc_score(
                    np.concatenate(pixel_truth), np.concatenate(values)))
    output_data = dict(split_sha256=split_hash, artifact_hashes=hashes)
    if reference:
        output_data.update(
            evaluation_role="secondary_fixed_budget_retest",
            frozen_classifier_run="full-01", steps_per_category=70_000,
        )
    oracle = rows["oracle"]
    actual = [row["actual_category"] for row in oracle]
    predicted = [row["predicted_category"] for row in oracle]
    output_data["classifier"] = dict(accuracy=accuracy_score(actual, predicted),
                                     macro_f1=f1_score(actual, predicted, average="macro"),
                                     confusion_matrix=confusion_matrix(actual, predicted, labels=categories).tolist(),
                                     categories=categories)
    for defect, name in [(False, "normal"), (True, "defective")]:
        subgroup = [row for row in oracle if row["defect"] == defect]
        subgroup_actual = [row["actual_category"] for row in subgroup]
        subgroup_predicted = [row["predicted_category"] for row in subgroup]
        output_data["classifier"][name] = dict(
            count=len(subgroup), accuracy=accuracy_score(subgroup_actual, subgroup_predicted),
            macro_f1=f1_score(subgroup_actual, subgroup_predicted, average="macro"))
    for route, items in rows.items():
        by_category = {category: summarise([row for row in items if row["actual_category"] == category])
                       for category in categories}
        macro = {key: float(np.mean([scores[key] for scores in by_category.values()]))
                 for key in next(iter(by_category.values())) if key != "count"}
        for category, scores in by_category.items():
            scores["pixel_auroc_256"] = pixel_aurocs[route][category]
        macro["pixel_auroc_256"] = float(np.mean(list(pixel_aurocs[route].values())))
        output_data[route] = dict(categories=by_category, micro=summarise(items), macro=macro, rows=items)
    write_json(output, output_data)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--scope", choices=["pilot", "all"], required=True)
    parser.add_argument("--model", choices=["efficientad", "patchcore"], required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--final-test", action="store_true", required=True)
    parser.add_argument("--report-reference-budget", action="store_true",
                        help="Report the fixed 70,000-step run on the reused official test. No model selection.")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("run-id must be a directory name")
    if args.report_reference_budget and (
        args.scope != "all" or args.model != "efficientad" or args.run_id == "full-01"
    ):
        parser.error("The reference report requires all categories and a separate EfficientAD run.")
    evaluate(args)
