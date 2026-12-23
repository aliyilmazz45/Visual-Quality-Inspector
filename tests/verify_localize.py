"""Validate the complete local research output without refitting."""
import json
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/localize-01"


def read(name):
    return json.loads((OUT/(name+".json")).read_text("utf8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    meta=read("manifest")
    cfg=read("policy")
    pc=read("pca-policy")
    assert sha(ROOT/"models/dino-small-01/model.safetensors")==meta["sha256"]==pc["sha"]
    path=ROOT/"data/splits/all.json"
    assert sha(path)==meta["split"]==cfg["split"]==pc["split"]
    split=json.loads(path.read_text("utf8"))
    train={r["path"] for r in split["rows"] if r["part"]=="train"}
    sec=read("secondary")
    pca=read("pca-secondary")
    assert len(meta["banks"])==15
    assert cfg["primary"]==max(cfg["settings"],key=lambda k:cfg["settings"][k]["utility"])
    for c,item in meta["banks"].items():
        assert len(set(item["sources"]))==8
        assert all(f"{c}/train/good/{n}" in train for n in item["sources"])
        assert sha(OUT/f"{c}.pt")==item["sha"]
        assert sha(OUT/f"pca-{c}.pt")==pc["cats"][c]["sha"]
        assert sha(OUT/f"{c}-ref.npz")==cfg["limits"][c]["ref"]
        row=sec["categories"][c]
        assert len(row["methods"])==6
        for metrics in [*row["methods"].values(),pca["categories"][c]]:
            assert all(0<=x<=1 for x in metrics[:5])
            assert metrics[0]>=metrics[1] and 0<=metrics[5]<=row["defects"]
    assert [sum(r[k] for r in sec["categories"].values()) for k in ("defects","normal")]==[1258,467]
    html=(ROOT/"deliverables/VQI-konum-deneyleri.html").read_text("utf8")
    assert html.count("<details>")==15 and html.count("<table>")==19
    print("PASS 15 categories, 120 TRAIN references, 7 methods, 1725 images")


if __name__=="__main__":
    main()
