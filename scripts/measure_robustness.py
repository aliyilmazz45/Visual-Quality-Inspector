"""Measure threshold behavior under paired perturbations of normal validation images."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import ImageEnhance, ImageFilter

from download_resources import ROOT, digest, write_json
from prepare_splits import DATA, load_split
from vqi_runtime import RESIZE, anomaly, load_checkpoint, open_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="full-01")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "results/normal-robustness.json")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("Use a run directory name.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable, select --device cpu.")
    torch.set_num_threads(4)
    split_path = ROOT / "data/splits/all.json"
    split = load_split(split_path)
    split_hash = digest(split_path)
    run = ROOT / "models/checkpoints" / args.run_id
    report = {"split_sha256": split_hash, "scope": "normal TRAIN validation; Oracle category",
              "device": args.device, "torch": str(torch.__version__), "run_id": args.run_id, "models": {}}
    for kind in ("efficientad", "patchcore"):
        observations = []
        for label in split["categories"]:
            model, info = load_checkpoint(run / f"{kind}-{label}/model.pt", args.device)
            if info["split_sha256"] != split_hash:
                raise ValueError(f"Model split mismatch: {kind}/{label}")
            rows = [row for row in split["rows"] if row["category"] == label and row["part"] == "val"][:3]
            for row in rows:
                image = open_image(DATA / row["path"])
                variants = [image, image.filter(ImageFilter.GaussianBlur(3)),
                            ImageEnhance.Brightness(image).enhance(0.7)]
                observations.append([anomaly(model, kind, RESIZE(item)[None].to(args.device))[0]
                                     > info["image_threshold"] for item in variants])
            del model
        states = np.asarray(observations)
        report["models"][kind] = {
            name: {"false_positive_rate": float(states[:, i].mean()),
                   "changed_vs_original": int(np.count_nonzero(states[:, i] != states[:, 0])),
                   "samples": len(states)}
            for i, name in enumerate(("original", "gaussian_blur_radius_3", "brightness_factor_0_7"))
        }
    write_json(args.output, report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
