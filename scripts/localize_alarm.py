"""Secondary alarm audit. Predefined 95th percentile on normal TRAIN calibration."""
import json
import numpy as np
from report_routes import read, R, ROOT

OUT=R/"localize-01"


def main():
    cfg=read(ROOT/"configs/mask_focus.json")
    limits={}
    for cat in read(ROOT/"data/splits/all.json")["categories"]:
        with np.load(R/f"nine/{cat}.npz") as d:
            normal=np.maximum(d["efficientad"],d["patchcore"])[d["part"]=="cal",0]
        limits[cat]=max(1.,float(np.quantile(normal,.95)))
    path=OUT/"alarm-policy.json"
    if path.exists():
        assert read(path)==limits
    else:
        path.write_text(json.dumps(limits,indent=2),"utf8")
    def load(name):
        data=read(R/f"{name}.json")
        assert data["split_sha256"]==cfg["split"]
        return {r["path"]:r for r in data["automatic"]["rows"]}
    a=load("efficientad-70k-01-efficientad")
    b=load("full-01-patchcore")
    assert a.keys()==b.keys() and len(a)==1725
    records={c:dict(tp=0,fp=0,tn=0,fn=0) for c in limits}
    for key,r in a.items():
        s=b[key]
        cat=r["predicted_category"]
        assert s["predicted_category"]==cat and r["defect"]==s["defect"]
        x,y=r["score"],s["score"]
        # Keep unanimous detections. Require stronger evidence for single votes.
        positive=min(x,y)>1 or max(x,y)>limits[cat]
        field=("t" if positive==r["defect"] else "f")+("p" if positive else "n")
        records[cat][field]+=1
    total={k:sum(v[k] for v in records.values()) for k in ("tp","fp","tn","fn")}
    assert total["tp"]+total["fn"]==1258
    print(total)
    (OUT/"alarm.json").write_text(json.dumps(dict(total=total,records=records),indent=2),"utf8")


if __name__=="__main__":
    main()
