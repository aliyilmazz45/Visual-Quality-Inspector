"""Select one detector and its mask view per category using only TRAIN/val."""
import argparse
import json
import os
import numpy as np
from PIL import Image, ImageEnhance
from sklearn.metrics import roc_auc_score
from nine_data import ROOT, DEVICE, SEED, SPEC, cats, paths, partition, open_image, proxy, model_for, infer, write_json, digest
from mask_focus import focus_threshold

OUT = ROOT/"configs/fast_routes.json"
REPORT = ROOT/"results/route-validation.json"


def examples(cat,part):
    ims,truth=[],[]
    for i,path in enumerate(paths(cat)):
        if partition(i)!=part:
            continue
        im=open_image(path).resize((256,256),Image.Resampling.BILINEAR)
        for j,(gain,opacity) in enumerate([(1.,.22),(.9,.42),(1.1,.67)]):
            normal=ImageEnhance.Brightness(im).enhance(gain)
            alt,mask=proxy(normal,SEED+100000+cats.index(cat)*10000+3*i+j)
            ims.extend([normal,Image.blend(normal,alt,opacity)])
            truth.append(mask)
    return ims,np.stack(truth)


def evaluate(model,info,ims,truth,kind):
    s,m=infer(model,kind,ims)
    pred=s>info["image_threshold"]
    actual=np.arange(len(s))%2==1
    tp=int(pred[actual].sum())
    fp=int(pred[~actual].sum())
    n=len(truth)
    results=dict(pairs=n,tp=tp,fp=fp,balanced=.5*(1+(tp-fp)/n),
                 f1=2*tp/(tp+fp+n),auc=float(roc_auc_score(actual,s)))
    for name,f in [("standard",0),("focus",SPEC["models"][kind]["fraction"])]:
        binary=np.stack([v>focus_threshold(v,info["pixel_threshold"],f) for v in m[actual]])
        hit=(binary&truth).sum((1,2))
        gt=truth.sum((1,2))
        total=gt+binary.sum((1,2))
        results[name]=dict(dice=float(np.mean(2*hit/total)),iou=float(np.mean(hit/(total-hit))),
                           recall=float(np.mean(hit/gt)))
    return results


def choose(dev):
    options={}
    for kind,r in dev.items():
        plain,focus=r["standard"],r["focus"]
        # Limit lost area on the synthetic development images.
        mask="focus" if (focus["recall"]>=plain["recall"]-.10 and focus["dice"]>plain["dice"]
                          and focus["iou"]>=plain["iou"]) else "standard"
        m=r[mask]
        utility=.45*r["balanced"]+.2*r["f1"]+.15*r["auc"]+.1*m["dice"]+.1*m["iou"]
        options[kind]=dict(kind=kind,mask=mask,utility=utility)
    return max(options.values(),key=lambda o:o["utility"])


def main(verify=False):
    if not verify and (OUT.exists() or REPORT.exists()):
        raise FileExistsError("Preserve the frozen routing experiment")
    print(os.getpid(), DEVICE,flush=True)
    report={}
    cfg=dict(split=SPEC["split"],seed=SEED,focus_hash=digest(ROOT/"configs/mask_focus.json"),routes={})
    for cat in cats:
        inputs={p:examples(cat,p) for p in ("dev","hold")}
        result={p:{} for p in inputs}
        for kind in ("patchcore","efficientad"):
            model,info=model_for(kind,cat)
            for part,items in inputs.items():
                result[part][kind]=evaluate(model,info,*items,kind)
            del model
        selected=choose(result["dev"])
        cfg["routes"][cat]={k:selected[k] for k in ("kind","mask")}
        report[cat]=result
        print(cat,selected,flush=True)
        write_json(ROOT/"logs/route-progress.json",report)
    if verify:
        if cfg != json.loads(OUT.read_text("utf8")):
            raise ValueError("Frozen routes differ")
        print("PASS: reproduced all routes")
    else:
        write_json(OUT,cfg)
    if not verify or not REPORT.exists():
        write_json(REPORT,report)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Recompute and compare without replacing frozen choices")
    main(parser.parse_args().verify)
