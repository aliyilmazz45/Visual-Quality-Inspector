"""Descriptive audit only. This output is never read by model selection."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
data = ROOT / "data/raw/mvtec_ad"
split = json.loads((ROOT/"data/splits/all.json").read_text("utf8"))


def stats(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((256,256), Image.Resampling.BILINEAR),dtype=float)
    return [a.mean(),a.std(),np.abs(np.diff(a,axis=1)).mean()]


if __name__ == "__main__":
    for cat in ("leather","carpet"):
        for group in ("val","test/good"):
            paths = ([data/r["path"] for r in split["rows"] if r["category"]==cat and r["part"]=="val"]
                     if group=="val" else sorted((data/cat/group).glob("*.png")))
            print(cat,group,len(paths),"median brightness/contrast/gradient",
                  np.round(np.median([stats(p) for p in paths],axis=0),2))
        for run in ("efficientad-70k-01-efficientad","full-01-patchcore"):
            d = json.loads((ROOT/f"results/{run}.json").read_text("utf8"))
            normal = [r for r in d["automatic"]["rows"] if r["actual_category"]==cat and not r["defect"]]
            print(run,len(normal),sum(r["prediction"] for r in normal),round(np.median([r["score"] for r in normal]),3))
