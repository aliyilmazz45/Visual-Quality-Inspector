"""Assess experimental scope rejection without using the official test split."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from download_resources import ROOT, digest, write_json
from prepare_splits import DATA, load_split
from vqi_runtime import NORMALIZE, RESIZE, load_checkpoint, open_image


@torch.inference_mode()
def features(model, head, images, device):
    blocks = []
    confidence = []
    for offset in range(0, len(images), 16):
        batch = torch.stack([RESIZE(open_image(path)) for path in images[offset:offset + 16]])
        embedding = model(NORMALIZE(batch.to(device)))
        blocks.append(F.normalize(embedding, dim=1).cpu())
        confidence.append(head(embedding).softmax(dim=1).amax(dim=1).cpu())
    return torch.cat(blocks), torch.cat(confidence).numpy()


def distance(embedding, centers):
    return (1 - (embedding @ centers.T).amax(dim=1)).numpy()


def metric(calibration, normal, external):
    threshold = float(np.quantile(calibration, 0.95))
    return {
        "normal_calibration_threshold": threshold,
        "normal_false_rejection": float(np.mean(normal > threshold)),
        "out_of_scope_recall": float(np.mean(external > threshold)),
        "auroc": float(roc_auc_score([0] * len(normal) + [1] * len(external),
                                     np.concatenate([normal, external]))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="full-01")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "results/scope-rejection.json")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("Use a run directory name.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable, select --device cpu.")
    torch.set_num_threads(4)
    split_path = ROOT / "data/splits/all.json"
    split = load_split(split_path)
    groups = defaultdict(list)
    for row in split["rows"]:
        groups[row["category"], row["part"]].append(DATA / row["path"])
    checkpoint = ROOT / "models/checkpoints" / args.run_id / "classifier-classifier/model.pt"
    model, info = load_checkpoint(checkpoint, args.device)
    if info["split_sha256"] != digest(split_path):
        raise ValueError("The classifier and validation split do not match.")
    head = model.fc
    model.fc = torch.nn.Identity()
    centers = []
    calibration_paths = []
    normal_paths = []
    for label in split["categories"]:
        embedding, _ = features(model, head, groups[label, "train"][:48], args.device)
        centers.append(F.normalize(embedding.mean(dim=0), dim=0))
        known = groups[label, "val"]
        calibration_paths.extend(known[::2])
        normal_paths.extend(known[1::2])
    centers = torch.stack(centers)
    external_root = ROOT / "data/auxiliary/imagenette2/val"
    external_paths = []
    for directory in sorted(external_root.iterdir()):
        if not directory.is_dir():
            continue
        choices = sorted((p for p in directory.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"}),
                         key=lambda p: hashlib.sha256(f"417:{directory.name}/{p.name}".encode()).digest())
        external_paths.extend(choices[:40])
    if len(external_paths) != 400:
        raise ValueError("Expected 40 validation images from each of the 10 Imagenette classes.")
    calibration, normal, external = [features(model, head, paths, args.device) for paths in
                                     (calibration_paths, normal_paths, external_paths)]
    value = {
        "run": args.run_id, "split_sha256": digest(split_path), "classifier_sha256": digest(checkpoint),
        "normal_calibration_n": len(calibration_paths), "normal_holdout_n": len(normal_paths),
        "imagenette_validation_n": len(external_paths),
        "ood_data_note": "Imagenette2 validation. Imagenette TRAIN was used as an auxiliary loss source by EfficientAD.",
        "cosine_centroid": metric(*[distance(embedding, centers) for embedding, _ in
                                    (calibration, normal, external)]),
        "softmax_baseline": metric(*[1 - confidence for _, confidence in (calibration, normal, external)]),
    }
    write_json(args.output, value)
    print(value, flush=True)


if __name__ == "__main__":
    main()
