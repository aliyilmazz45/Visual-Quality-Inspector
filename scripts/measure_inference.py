"""Measure latency of frozen checkpoints on normal validation images."""

import argparse
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from download_resources import ROOT, digest, write_json
from prepare_splits import DATA, load_split
from vqi_runtime import NORMALIZE, RESIZE, anomaly, load_checkpoint, open_image, overlay


def time_ms(action, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    value = action()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return value, (perf_counter() - start) * 1000


def stats(samples):
    return {"n": len(samples), "median_ms": float(np.median(samples)),
            "p95_ms": float(np.percentile(samples, 95))}


def pipeline(path, model, kind, threshold, device):
    image = open_image(path)
    tensor = RESIZE(image)[None].to(device)
    score, values = anomaly(model, kind, tensor)
    overlay(image, values, threshold)
    Image.fromarray(np.uint8(values > threshold) * 255).resize(image.size, Image.Resampling.NEAREST)
    return score


@torch.inference_mode()
def measure(run, categories, rows, device, per_category, repetitions):
    classifier, _ = load_checkpoint(run / "classifier-classifier/model.pt", device)
    classification = []
    inference = {kind: {"first_with_load": [], "model_only": [], "manual_pipeline": []}
                 for kind in ("efficientad", "patchcore")}
    for category in categories:
        paths = [DATA / row["path"] for row in rows if row["category"] == category and row["part"] == "val"]
        paths = paths[:per_category]
        tensors = [RESIZE(open_image(path))[None].to(device) for path in paths]
        for tensor in tensors:
            classifier(NORMALIZE(tensor))
        for _ in range(repetitions):
            for tensor in tensors:
                _, duration = time_ms(lambda: classifier(NORMALIZE(tensor)), device)
                classification.append(duration)
        for kind, result in inference.items():
            artifact = run / f"{kind}-{category}/model.pt"

            def first():
                model, info = load_checkpoint(artifact, device)
                threshold = info["pixel_threshold"]
                pipeline(paths[0], model, kind, threshold, device)
                return model, threshold

            (model, threshold), duration = time_ms(first, device)
            result["first_with_load"].append(duration)
            for _ in range(3):
                pipeline(paths[0], model, kind, threshold, device)
            for _ in range(repetitions):
                for path, tensor in zip(paths, tensors):
                    _, duration = time_ms(lambda: anomaly(model, kind, tensor), device)
                    result["model_only"].append(duration)
                    _, duration = time_ms(lambda: pipeline(path, model, kind, threshold, device), device)
                    result["manual_pipeline"].append(duration)
            del model
        print(f"{device}: {category}", flush=True)
    return {"classifier_only": stats(classification),
            **{kind: {key: stats(values) for key, values in result.items()}
               for kind, result in inference.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="full-01")
    parser.add_argument("--devices", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    parser.add_argument("--per-category", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "results/inference-latency.json")
    args = parser.parse_args()
    if (Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}
            or min(args.per_category, args.repetitions) < 1):
        parser.error("Use a valid run id and positive sample counts.")
    if "cuda" in args.devices and not torch.cuda.is_available():
        parser.error("CUDA unavailable, select --devices cpu.")
    torch.set_num_threads(4)
    split_path = ROOT / "data/splits/all.json"
    split = load_split(split_path)
    run = ROOT / "models/checkpoints" / args.run_id
    report = {"run_id": args.run_id, "split_sha256": digest(split_path), "input_pixels": [256, 256],
              "warmup": 3, "cpu_threads": torch.get_num_threads(), "platform": platform.platform(),
              "processor": platform.processor(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
              "first_with_load_note": "Includes weights, model creation and first image with OS cache uncontrolled.",
              "model_only_note": "Includes model output and anomaly map transfer to CPU.",
              "manual_pipeline_note": "Includes file decode, resize, model, overlay and mask. Excludes browser.",
              "devices": {name: measure(run, split["categories"], split["rows"], torch.device(name),
                                        args.per_category, args.repetitions) for name in args.devices}}
    write_json(args.output, report)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
