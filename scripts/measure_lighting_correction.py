"""Compare a train-derived exposure correction with frozen anomaly thresholds."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import ImageEnhance
from sklearn.metrics import roc_auc_score

from download_resources import ROOT, digest, write_json
from lighting import correct, luminance
from prepare_splits import DATA, load_split
from vqi_runtime import RESIZE, anomaly, load_checkpoint, open_image


def training_references(split):
    references = {}
    for category in split["categories"]:
        fit = [row for row in split["rows"] if row["category"] == category and row["part"] == "train"][:48]
        references[category] = float(np.median([luminance(open_image(DATA / row["path"])) for row in fit]))
    return references


def copy_patch(image, sample_index):
    """Synthetic localized proxy with deterministic placement."""
    width, height = image.size
    edge = max(1, round(0.13 * min(width, height)))
    source_x = round(width * (0.1 if sample_index % 2 == 0 else 0.75))
    source_y = round(height * 0.16)
    center_x = (width - edge) // 2
    center_y = (height - edge) // 2
    altered = image.copy()
    patch = image.crop((source_x, source_y, source_x + edge, source_y + edge))
    altered.paste(patch, (center_x, center_y))
    return altered


def evaluate_scores(scores):
    # Each row pairs a normal image and its artificial counterpart.
    normal, proxy = np.asarray(scores).T
    return {"normal": len(normal), "synthetic": len(proxy),
            "false_positive_rate": float(np.mean(normal > 0)),
            "synthetic_recall": float(np.mean(proxy > 0)),
            "synthetic_auroc": float(roc_auc_score([0] * len(normal) + [1] * len(proxy),
                                                   np.concatenate([normal, proxy])))}


def measure(run, split, split_hash, device, references):
    by_model = {"efficientad": {}, "patchcore": {}}
    for category in split["categories"]:
        validation = [row for row in split["rows"] if row["category"] == category and row["part"] == "val"][3:11]
        if len(validation) != 8:
            raise ValueError(f"Missing reserved normal validation samples for {category}.")
        reference = references[category]
        for kind, measurements in by_model.items():
            model, info = load_checkpoint(run / f"{kind}-{category}/model.pt", device)
            if info["split_sha256"] != split_hash:
                raise ValueError(f"Split mismatch in {kind}/{category}.")
            threshold = info["image_threshold"]
            scores = {name: [] for name in ("original", "original_corrected", "dark", "dark_corrected")}
            for index, row in enumerate(validation):
                image = open_image(DATA / row["path"])
                pair = (image, copy_patch(image, index))
                dark = tuple(ImageEnhance.Brightness(value).enhance(0.7) for value in pair)
                for name, images in (("original", pair), ("original_corrected", pair),
                                     ("dark", dark), ("dark_corrected", dark)):
                    if name.endswith("_corrected"):
                        images = tuple(correct(value, reference)[0] for value in images)
                    scores[name].append([anomaly(model, kind, RESIZE(value)[None].to(device))[0] - threshold
                                         for value in images])
            measurements[category] = {key: evaluate_scores(value) for key, value in scores.items()}
            del model
        print(category, flush=True)
    macro = {kind: {variant: {stat: float(np.mean([entry[variant][stat] for entry in groups.values()]))
                              for stat in ("false_positive_rate", "synthetic_recall", "synthetic_auroc")}
                    for variant in next(iter(groups.values()))}
             for kind, groups in by_model.items()}
    return macro, by_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="full-01")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "results/lighting-correction.json")
    parser.add_argument("--calibrate-only", action="store_true",
                        help="Write TRAIN luminance references without running the experiment.")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("Use a run directory name.")
    if not args.calibrate_only and args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable, select --device cpu.")
    torch.set_num_threads(4)
    source = ROOT / "data/splits/all.json"
    split = load_split(source)
    split_hash = digest(source)
    run = ROOT / "models/checkpoints" / args.run_id
    if not run.is_dir():
        raise ValueError(f"Run directory unavailable: {run}")
    references = training_references(split)
    write_json(run / "lighting-calibration.json",
               {"schema": 1, "run_id": args.run_id, "split_sha256": split_hash, "luminance": references})
    if args.calibrate_only:
        print(run / "lighting-calibration.json", flush=True)
        return
    macro, categories = measure(run, split, split_hash, args.device, references)
    write_json(args.output, {"run_id": args.run_id, "split_sha256": split_hash,
                             "device": args.device, "torch": str(torch.__version__),
                             "evaluation": "120 reserved TRAIN-validation images; paired synthetic copy-patch proxy",
                             "correction": "first 48 fit images per category, median luminance; trigger below 85%; cap 1.5",
                             "threshold": "frozen full-01 image threshold",
                             "macro": macro, "categories": categories})
    print(macro, flush=True)


if __name__ == "__main__":
    main()
