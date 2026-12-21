"""Shared TRAIN-only experiment inputs and frozen model interfaces."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from download_resources import ROOT, digest, write_json
from prepare_splits import DATA
from vqi_runtime import RESIZE, NORMALIZE, load_checkpoint, open_image

SPLIT = ROOT / "data/splits/all.json"
CACHE = ROOT / "results/nine"
CACHE.mkdir(exist_ok=True, parents=True)
SEED = 417
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPEC = json.loads((ROOT/"configs/mask_focus.json").read_text("utf8"))
if digest(SPLIT) != SPEC["split"]:
    raise ValueError("Split mismatch")
split = json.loads(SPLIT.read_text("utf8"))
cats = split["categories"]
torch.set_num_threads(4)
torch.manual_seed(SEED)


def paths(cat, part="val"):
    items = []
    for row in split["rows"]:
        if row["category"] == cat and row["part"] == part:
            path = DATA/row["path"]
            if path.resolve().parent != (DATA/cat/"train/good").resolve():
                raise ValueError(path)
            items.append(path)
    return items


def partition(i):
    return "cal" if i % 2 == 0 else "dev" if i % 4 == 1 else "hold"


def model_for(kind, cat):
    spec = SPEC["models"][kind]
    path = ROOT / "models/checkpoints" / spec["run"] / f"{kind}-{cat}/model.pt"
    if digest(path) != spec["hashes"][cat]:
        raise ValueError(path)
    model, info = load_checkpoint(path, DEVICE)
    assert info["split_sha256"] == SPEC["split"]
    return model, info


def proxy(image, seed):
    rng = np.random.default_rng(seed)
    x,y = map(int, rng.integers(56,183,2))
    width = int(rng.integers(12,49))
    mask = Image.new("L",(256,256))
    draw = ImageDraw.Draw(mask)
    if seed % 3 == 0:
        draw.line([(x,y),(x+20,y+10),(x+45,y-8)],255,width=int(rng.integers(2,7)))
    elif seed % 3 == 1:
        draw.ellipse((x,y,x+width,y+width),255)
    else:
        draw.polygon([(x,y),(x+width,y+4),(x+width-6,y+32),(x-4,y+17)],255)
    source = np.asarray(image)
    patch = np.roll(source, (37,64), (0,1)).astype(float)
    patch = np.clip(patch + (55 if seed%2 else -55),0,255).astype("uint8")
    return Image.composite(Image.fromarray(patch),image,mask), np.asarray(mask)>0


@torch.inference_mode()
def infer(model, kind, images, size=4):
    scores, maps = [], []
    for i in range(0,len(images),size):
        tensor = torch.stack([RESIZE(im) for im in images[i:i+size]]).to(DEVICE)
        out = model(NORMALIZE(tensor) if kind=="patchcore" else tensor)
        scores.extend(out.pred_score.flatten().cpu().tolist())
        maps.extend(out.anomaly_map.reshape(-1,256,256).cpu().numpy())
    assert len(scores)==len(images)==len(maps)
    return np.array(scores),np.stack(maps)


def inputs(cat):
    images, truth = [], []
    for i,path in enumerate(paths(cat)):
        im = open_image(path).resize((256,256), Image.Resampling.BILINEAR)
        alt, mask = proxy(im,SEED+1000*cats.index(cat)+i)
        images.extend([im,alt])
        truth.append(mask)
    return images,np.stack(truth)


def build():
    print(os.getpid(), DEVICE, flush=True)
    for cat in cats:
        dest = CACHE/f"{cat}.npz"
        if dest.exists():
            continue
        images, truth = inputs(cat)
        result = {"truth":truth, "part":[partition(i) for i in range(len(truth))]}
        for kind in SPEC["models"]:
            model,info = model_for(kind,cat)
            s,m = infer(model,kind,images)
            result[kind] = s.reshape(-1,2)/info["image_threshold"]
            result[kind+"_map"] = (m/info["pixel_threshold"]).reshape(-1,2,256,256)
            del model
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp,**result)
        tmp.replace(dest)
        print(cat,len(truth),flush=True)


if __name__ == "__main__":
    build()
