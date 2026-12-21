"""Paired normal/synthetic scoring. Fit thresholds on normal calibration only."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/"results/nine"
cats = json.loads((ROOT/"data/splits/all.json").read_text("utf8"))["categories"]
KINDS = ("efficientad","patchcore")


def measure(scores):
    assert scores.ndim == 2 and scores.shape[1] == 2 and np.isfinite(scores).all()
    fp,tp = (scores>1).sum(axis=0).tolist()
    n = len(scores)
    return dict(n=n,fp=fp,tp=tp,fpr=fp/n,recall=tp/n,balanced=(1+(tp-fp)/n)/2,
                f1=2*tp/(tp+n+fp))


def select(values, part, dest):
    scores = {k:np.concatenate(v) for k,v in values.items()}
    parts = np.concatenate(part)
    dev = {k:measure(v[parts=="dev"]) for k,v in scores.items()}
    eligible = [k for k,v in dev.items() if v["fpr"]<=.1]
    if not eligible:
        raise ValueError("No eligible candidate")
    winner = max(eligible,key=lambda k:dev[k]["balanced"])
    hold = {k:measure(v[parts=="hold"]) for k,v in scores.items()}
    report = dict(dev=dev,selected=winner,hold=hold)
    dest.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(winner,dev[winner],hold[winner])
    return report


def top_mean(maps):
    flat = maps.reshape(*maps.shape[:-2],-1)
    return np.partition(flat,-64,axis=-1)[...,-64:].mean(axis=-1)


def calibrate(kind):
    scores, part, limits = defaultdict(list), [], {}
    for cat in cats:
        with np.load(CACHE/f"{cat}.npz") as d:
            part.append(d["part"])
            raw = d[kind]
            avg = top_mean(d[kind+"_map"])
            cal = part[-1]=="cal"
            ref = raw[cal,0]
            median = np.median(ref)
            mad = np.median(np.abs(ref-median))
            levels = dict(original=1.,q95=np.quantile(ref,.95),q99=np.quantile(ref,.99),
                          mad=median+3*1.4826*mad,top64=np.quantile(avg[cal,0],.95))
            limits[cat] = {k:float(v) for k,v in levels.items()}
            for k,t in levels.items():
                scores[k].append((avg if k=="top64" else raw)/max(t,1e-8))
    report = select(scores,part,CACHE/f"cal-{kind}.json")
    for name in report["hold"]:
        print(name, [round(report["hold"][name][k]*100,2) for k in ("balanced","fpr","recall","f1")])
    return dict(rule=report["selected"],limits=limits)


if __name__=="__main__":
    result = {k:calibrate(k) for k in KINDS}
    (CACHE/"calibration.json").write_text(json.dumps(result,indent=2),encoding="utf8")
