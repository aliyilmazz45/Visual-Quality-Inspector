"""Paired secondary evaluation only. No fitting or parameter search here."""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from download_resources import ROOT, digest, write_json
from fit_focus import CONFIG, SPLIT, checkpoint, metrics, RUNS
from mask_focus import focus_threshold
from prepare_splits import DATA, test_cases, image_identity
from vqi_runtime import RESIZE, anomaly, load_checkpoint, open_image


def decode(pair):
    path, mask = pair
    truth = np.array(open_image(mask).convert("L").resize((256,256), Image.Resampling.NEAREST)) > 0
    if not truth.any():
        raise ValueError(mask)
    return path, RESIZE(open_image(path))[None], truth, image_identity(path)


def main():
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = ROOT/"results/focus-retest.json"
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads(CONFIG.read_text("utf8"))
    split = json.loads(SPLIT.read_text("utf8"))
    if cfg["split"] != digest(SPLIT) or cfg["rule"] != digest(ROOT/"scripts/mask_focus.py"):
        raise ValueError("Changed split or rule")
    train_ids = {r["pixels_sha256"] for r in split["rows"]}
    report = dict(config_sha256=digest(CONFIG), pid=os.getpid(), device=device,
                  role="secondary_fixed_mask_retest", fields=["dice","iou","pixel_recall","pixel_precision"],
                  models={})
    print(report,flush=True)
    for kind, run in RUNS.items():
        frozen = cfg["models"][kind]
        baseline = json.loads((ROOT/f"results/{run}-{kind}.json").read_text("utf8"))
        hashes = {k.replace(chr(92),"/"):v for k,v in baseline["artifact_hashes"].items()}
        for cat in split["categories"]:
            path = checkpoint(run,kind,cat)
            if not (frozen["run"] == run and baseline["split_sha256"] == cfg["split"]
                    and digest(path) == frozen["hashes"][cat] == hashes[f"{kind}-{cat}/model.pt"]):
                raise ValueError(path)
        report["models"][kind] = dict(fraction=frozen["fraction"], categories={}, rows=[])

    with ThreadPoolExecutor(max_workers=4) as pool:
        for cat in split["categories"]:
            cases = [(p,m) for p,m in test_cases(cat) if m is not None]
            items = list(pool.map(decode,cases))
            if any(identity in train_ids for _,_,_,identity in items):
                raise ValueError("TRAIN/TEST overlap")
            for kind, run in RUNS.items():
                entry = report["models"][kind]
                model,info = load_checkpoint(checkpoint(run,kind,cat),device)
                scores = []
                for path,tensor,truth,_ in items:
                    score,values = anomaly(model,kind,tensor.to(device))
                    t = info["pixel_threshold"]
                    new = focus_threshold(values,t,entry["fraction"])
                    pair = [metrics(truth,values>limit) for limit in (t,new)]
                    scores.append(pair)
                    entry["rows"].append(dict(path=path.relative_to(DATA).as_posix(),
                        base=pair[0], focus=pair[1], prediction=score>info["image_threshold"]))
                del model
                entry["categories"][cat] = np.mean(scores,axis=0).tolist()
                print(kind,cat,len(scores),flush=True)
            write_json(ROOT/"logs/focus-partial.json",report)
    finalize(report, output)


def finalize(report, output):
    if output.exists() or report["config_sha256"] != digest(CONFIG):
        raise ValueError("Existing report or mismatched frozen config")
    for kind,entry in report["models"].items():
        run = RUNS[kind]
        old = json.loads((ROOT/f"results/{run}-{kind}.json").read_text("utf8"))["oracle"]
        old_rows = {r["path"]:r for r in old["rows"] if r["defect"]}
        if len(entry["rows"]) != 1258 or {r["path"] for r in entry["rows"]} != set(old_rows):
            raise ValueError("Unexpected test inventory")
        entry["macro"] = np.mean(list(entry["categories"].values()),axis=0).tolist()
        entry["pooled"] = [np.mean([r[k] for r in entry["rows"]],axis=0).tolist() for k in ("base","focus")]
        entry["missed_masks"] = [sum(1 for r in entry["rows"] if r[k][0] == 0) for k in ("base","focus")]
        entry["decision_differences_vs_archive"] = sum(r["prediction"]!=old_rows[r["path"]]["prediction"] for r in entry["rows"])
        print(kind,entry["macro"],entry["missed_masks"],entry["decision_differences_vs_archive"])
    write_json(output,report)


if __name__ == "__main__":
    main()
