"""Local regression assertions for the nine VQI experiments."""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from input_quality import warnings_for
from vote import decision, fuse
from nine_calibration import CACHE, KINDS, measure, top_mean, cats

def read(file):
    return json.loads(file.read_text("utf8"))


def verify():
    assert measure(np.array([[1,1.1],[.99,1.4]]))["balanced"]==1
    assert decision(.9,1.1,"minimum")[1]=="İnceleme"
    assert decision(1,1,"mean")[1]=="Normal"
    assert decision(2,2,"mean")[1]=="Kusurlu"
    assert fuse(1,4,"geometric")==2
    assert np.allclose(top_mean(np.ones((2,3,16,16))),1)
    limits=read(ROOT/"configs/quality_ranges.json")
    assert set(limits)==set(cats)
    assert len(warnings_for(Image.new("RGB",(64,64)),limits["cable"]))>=2
    counts={"cal":0,"dev":0,"hold":0}
    for cat in cats:
        with np.load(CACHE/f"{cat}.npz") as d:
            for p in counts:
                counts[p]+=int((d["part"]==p).sum())
            for k in KINDS:
                assert np.isfinite(d[k]).all()
                assert d[k].shape==(len(d["part"]),2)
    assert counts==dict(cal=366,dev=182,hold=178)
    for file in ("cal-efficientad","cal-patchcore","fusion"):
        m=read(CACHE/f"{file}.json")
        candidates=[k for k,s in m["dev"].items() if s["fpr"]<=.1]
        assert m["selected"]==max(candidates,key=lambda k:m["dev"][k]["balanced"])
    for k in ("stress","tiles"):
        d=read(CACHE/f"{k}.json")
        for kind in KINDS:
            assert all(row["n"]==(59 if k=="stress" else 32) for row in d[kind].values())
    assert read(CACHE/"quality.json")["n"]==178
    assert read(CACHE/"scope.json")["defect"]["n"]==1258
    run=read(ROOT/"models/checkpoints/nine-mask-01/run.json")
    assert run["status"]=="complete" and run["step"]==900
    assert run["best_epoch"]==1+int(np.argmax(np.array(run["loss"])[:,1]))
    banks=read(ROOT/"models/checkpoints/nine-bank-01/run.json")
    assert banks["status"]=="complete" and len(banks["results"])==30
    for key in ("unet","resnet18","wide_resnet50_2"):
        archive=read(CACHE/f"secondary-{key}.json")
        assert set(archive["categories"])==set(cats)
        rows=list(archive["categories"].values())
        assert sum(r["n"] for r in rows)==1258
        assert np.allclose(np.mean([r["metrics"] for r in rows],axis=0),archive["summary"]["macro"])
        if key!="unet":
            tp,fp=[sum(r[v] for r in rows) for v in ("tp","fp")]
            assert np.isclose(archive["summary"]["accuracy"],(tp+467-fp)/1725)
    report=(ROOT/"deliverables/VQI-dokuz-deney.html").read_text("utf8")
    assert report.count("<details>")==15
    print("PASS",counts)


if __name__=="__main__":
    verify()
