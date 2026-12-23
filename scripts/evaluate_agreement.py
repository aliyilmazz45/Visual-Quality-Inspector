"""Paired descriptive retest of frozen binary masks. No parameter selection."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from download_resources import ROOT, digest, write_json
from fit_focus import CONFIG, SPLIT, RUNS, checkpoint, metrics
from mask_agreement import agreement
from mask_focus import focus_threshold
from region_layers import layers
from prepare_splits import DATA, test_cases, image_identity
from vqi_runtime import RESIZE, anomaly, load_checkpoint, open_image


def decode(pair):
    path, mask = pair
    truth = None
    if mask:
        truth = np.asarray(open_image(mask).convert("L").resize((256, 256), Image.Resampling.NEAREST)) > 0
        if not truth.any():
            raise ValueError(mask)
    return path, RESIZE(open_image(path))[None], truth, image_identity(path)


def main(layered=False):
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = ROOT / ("results/region-layers.json" if layered else "results/region-agreement.json")
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads(CONFIG.read_text("utf8"))
    split = json.loads(SPLIT.read_text("utf8"))
    if digest(SPLIT) != cfg["split"]:
        raise ValueError("Split mismatch")
    ids = {r["pixels_sha256"] for r in split["rows"]}
    names = ("efficientad", "patchcore", "intersection", "union")
    if layered:
        names = ("red","red_or_orange","all","orange_only","yellow_only")
    report = dict(pid=os.getpid(), device=device, role="paired_secondary_retest",
                  config=digest(CONFIG), rule=digest(ROOT/("scripts/region_layers.py" if layered else "scripts/mask_agreement.py")),
                  fields=["dice","iou","recall","precision"], names=names, categories={}, rows=[])
    print(report, flush=True)
    archived = {}
    for kind, run in RUNS.items():
        spec = cfg["models"][kind]
        old = json.loads((ROOT/f"results/{run}-{kind}.json").read_text("utf8"))
        if old["split_sha256"] != cfg["split"] or run != spec["run"]:
            raise ValueError(run)
        archived[kind] = {r["path"]: r for r in old["oracle"]["rows"]}
        for cat in split["categories"]:
            if digest(checkpoint(run, kind, cat)) != spec["hashes"][cat]:
                raise ValueError(cat)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for cat in split["categories"]:
            cases = test_cases(cat)
            images = list(pool.map(decode, cases))
            if any(identity in ids for _, _, _, identity in images):
                raise ValueError("TRAIN/TEST overlap")
            masks, focus = {}, {}
            for kind, run in RUNS.items():
                model, info = load_checkpoint(checkpoint(run, kind, cat), device)
                masks[kind] = []
                focus[kind] = []
                for path, tensor, truth, _ in images:
                    key = path.relative_to(DATA).as_posix()
                    old = archived[kind][key]
                    if old["defect"] != (truth is not None):
                        raise ValueError(key)
                    _, values = anomaly(model, kind, tensor.to(device))
                    masks[kind].append(values > info["pixel_threshold"])
                    if layered:
                        cutoff = focus_threshold(values, info["pixel_threshold"], cfg["models"][kind]["fraction"])
                        focus[kind].append(values > cutoff)
                del model
            scores, normal = [], []
            hits = np.zeros(len(names), dtype=np.int64)
            area = hits.copy()
            for i, (path, _, truth, _) in enumerate(images):
                a, b = masks["efficientad"][i], masks["patchcore"][i]
                combined = agreement(a, b)
                all_masks = (a, b, combined == 3, combined > 0)
                if layered:
                    level = layers(a,b,focus["efficientad"][i],focus["patchcore"][i])
                    all_masks = (level==3,level>=2,level>0,level==2,level==1)
                    area += [m.sum() for m in all_masks]
                    if truth is not None:
                        hits += [(m & truth).sum() for m in all_masks]
                if truth is None:
                    normal.append([float(m.mean()) for m in all_masks])
                else:
                    scores.append([metrics(truth, m) for m in all_masks])
                    report["rows"].append(dict(path=path.relative_to(DATA).as_posix(), scores=scores[-1]))
            report["categories"][cat] = dict(metrics=np.mean(scores, axis=0).tolist(),
                normal_area=np.mean(normal, axis=0).tolist(), normal=len(normal), defective=len(scores))
            if layered:
                report["categories"][cat].update(hits=hits.tolist(),area=area.tolist())
            write_json(ROOT / ("logs/layers-partial.json" if layered else "logs/region-partial.json"), report)
            print(cat, len(images), len(report["rows"]), flush=True)

    cats = list(report["categories"].values())
    if len(report["rows"]) != 1258 or sum(c["normal"] for c in cats) != 467:
        raise ValueError("Unexpected test inventory")
    report["macro"] = np.mean([c["metrics"] for c in cats], axis=0).tolist()
    report["normal_area_macro"] = np.mean([c["normal_area"] for c in cats], axis=0).tolist()
    report["missed"] = [sum(1 for r in report["rows"] if r["scores"][i][0] == 0) for i in range(len(names))]
    if layered:
        report["pixel_precision_all"] = (np.sum([c["hits"] for c in cats],0) /
                                         np.maximum(1,np.sum([c["area"] for c in cats],0))).tolist()
        print(report["pixel_precision_all"])
    print(report["macro"], report["normal_area_macro"], report["missed"])
    write_json(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layered", action="store_true")
    main(parser.parse_args().layered)
