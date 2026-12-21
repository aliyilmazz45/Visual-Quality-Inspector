"""Fit a single mask rule per frozen model on TRAIN/val synthetic defects."""
import os

import numpy as np
import torch
from PIL import Image, ImageEnhance

from download_resources import ROOT, digest, write_json
from prepare_splits import DATA, load_split
from vqi_runtime import RESIZE, anomaly, load_checkpoint, open_image
from mask_focus import focus_threshold

SPLIT = ROOT / "data/splits/all.json"
CONFIG = ROOT / "configs/mask_focus.json"
RUNS = {"efficientad": "efficientad-70k-01", "patchcore": "full-01"}
GRID = [0, .25, .35, .45, .55, .65, .75]


def synthetic(image, index, rng):
    image = image.resize((256, 256), Image.Resampling.BILINEAR)
    w, h = [(20, 20), (48, 12), (36, 42), (60, 50)][index % 4]
    x, y = map(int, rng.integers(55, 186, size=2))
    i, j = map(int, rng.integers(0, 190, size=2))
    patch = image.crop((i, j, i+w, j+h)).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    patch = ImageEnhance.Brightness(patch).enhance(.65 if index % 3 == 0 else 1.35)
    if np.abs(np.array(patch, dtype=float) - np.array(image.crop((x,y,x+w,y+h)))).mean() < 10:
        patch = Image.fromarray(255 - np.array(patch))
    image.paste(patch, (x,y))
    truth = np.zeros((256,256), dtype=bool)
    truth[y:y+h,x:x+w] = True
    return image, truth


def metrics(truth, mask):
    hit = np.count_nonzero(truth & mask)
    total = np.count_nonzero(truth) + np.count_nonzero(mask)
    return (2*hit/total, hit/(total-hit), hit/np.count_nonzero(truth), hit/max(1,np.count_nonzero(mask)))


def checkpoint(run, kind, cat):
    return ROOT / "models/checkpoints" / run / f"{kind}-{cat}/model.pt"


def fit(device):
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    split = load_split(SPLIT)
    out = dict(split=digest(SPLIT), seed=417, candidates=GRID, models={}, rule=digest(ROOT/'scripts/mask_focus.py'))
    for kind, run in RUNS.items():
        rng = np.random.default_rng(417)
        scores = []
        hashes = {}
        for cat in split["categories"]:
            path = checkpoint(run,kind,cat)
            hashes[cat] = digest(path)
            model, info = load_checkpoint(path, device)
            if info["split_sha256"] != out["split"]:
                raise ValueError(cat)
            rows = [r for r in split["rows"] if r["part"]=="val" and r["category"]==cat][:12]
            assert len(rows)==12
            for i,row in enumerate(rows):
                image, truth = synthetic(open_image(DATA/row["path"]), i, rng)
                _, values = anomaly(model, kind, RESIZE(image)[None].to(device))
                scores.append([metrics(truth,values>focus_threshold(values,info["pixel_threshold"],f)) for f in GRID])
            print(kind, cat, len(scores), flush=True)
            del model
        scores = np.array(scores)
        dev = scores.reshape(15,12,len(GRID),4)[:,:8].mean(axis=(0,1))
        hold = scores.reshape(15,12,len(GRID),4)[:,8:].mean(axis=(0,1))
        best = int(dev[:,0].argmax())
        out["models"][kind] = dict(run=run, hashes=hashes, fraction=GRID[best], dev=dev.tolist(),
                                  holdout_base=hold[0].tolist(),holdout_focus=hold[best].tolist())
        print(kind,GRID[best],hold[0],hold[best],flush=True)
    write_json(CONFIG,out)


if __name__=="__main__":
    torch.set_num_threads(4)
    print("PID",os.getpid(),flush=True)
    fit("cuda" if torch.cuda.is_available() else "cpu")
