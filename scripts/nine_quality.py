"""Fit warning ranges on normal train. Measure paired validation perturbations."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
from input_quality import quality_features, warnings_for

root = Path(__file__).resolve().parents[1]
split = json.loads((root/"data/splits/all.json").read_text("utf8"))
rng = np.random.default_rng(417)


def samples(cat, part):
    return [root/"data/raw/mvtec_ad"/r["path"] for r in split["rows"]
            if r["category"]==cat and r["part"]==part and r["path"].startswith(cat+"/train/good/")]


def read(p):
    with Image.open(p) as im:
        return im.convert("RGB").resize((256,256),Image.Resampling.BILINEAR)


if __name__=="__main__":
    cfg = {}
    counts = dict(clean=0,dark=0,bright=0,contrast=0,blur=0,noise=0,small=0)
    n = 0
    for cat in split["categories"]:
        vals = np.array([quality_features(read(p)) for p in samples(cat,"train")[:32]])
        ref,contrast,detail = np.median(vals,axis=0)
        cfg[cat] = [ref, .45*contrast, .45*detail, 2.5*detail]
        for p in samples(cat,"val")[3::4]:
            im = read(p)
            noisy = Image.fromarray(np.clip(np.asarray(im)+rng.normal(0,35,(256,256,3)),0,255).astype("uint8"))
            variants = (im,ImageEnhance.Brightness(im).enhance(.6),ImageEnhance.Brightness(im).enhance(1.6),
                        ImageEnhance.Contrast(im).enhance(.3),im.filter(ImageFilter.GaussianBlur(2)),
                        noisy, im.resize((96,96)))
            for k,v in zip(counts,variants):
                counts[k] += int(bool(warnings_for(v,cfg[cat])))
            n+=1
        print(cat,flush=True)
    print(n,counts)
    (root/"configs/quality_ranges.json").write_text(json.dumps(cfg,indent=2),encoding="utf8")
    (root/"results/nine/quality.json").write_text(json.dumps(dict(n=n,counts=counts)),encoding="utf8")
