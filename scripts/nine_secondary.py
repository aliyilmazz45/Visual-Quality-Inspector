"""Frozen secondary evaluations on official data. No training or calibration."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import torch
from PIL import Image

from nine_data import (CACHE, DEVICE, SPEC, cats, model_for, infer, open_image,
                       digest, write_json, os, DATA, split)
from nine_unet import RUN as SEG, Refiner, predict, channels, scores
from prepare_splits import test_cases


def decode(item):
    path,mask = item
    source = open_image(path)
    pixel_hash = hashlib.sha256(f"{source.width}x{source.height}:".encode() + source.tobytes()).hexdigest()
    im = source.resize((256,256),Image.Resampling.BILINEAR)
    truth = (np.asarray(open_image(mask).convert("L").resize((256,256),Image.Resampling.NEAREST))>0
             if mask else np.zeros((256,256),bool))
    if truth.any() != (mask is not None):
        raise ValueError(path)
    return im,truth,pixel_hash


def evaluate(mode, wide_all=False):
    if wide_all and mode != "wide_resnet50_2":
        raise ValueError("--wide-all requires wide_resnet50_2")
    tag = "wide-all" if wide_all else mode
    dest = CACHE/f"secondary-{tag}.json"
    if dest.exists():
        raise FileExistsError(dest)
    run = SEG
    if mode != "unet":
        from nine_backbones import RUN, network, WEIGHTS
        run = RUN
        if wide_all:
            from fit_wide_all import RUN as run
    meta = json.loads((run/"run.json").read_text("utf8"))
    assert meta["status"]=="complete"
    report = dict(role="secondary_retest",mode=tag,pid=os.getpid(),device=DEVICE,
                  manifest=digest(run/"run.json"),categories={})
    print(report,flush=True)
    if mode=="unet":
        assert meta["split_sha256"]==SPEC["split"] and digest(run/"best.pt")==meta["sha256"]
        model = Refiner().to(DEVICE)
        model.load_state_dict(torch.load(run/"best.pt",map_location=DEVICE,weights_only=True))
    else:
        assert meta["split"]==SPEC["split"]
        model = network(mode)
    train_ids = {r["pixels_sha256"] for r in split["rows"]}
    totals=[0,0]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for cat in cats:
            cases = test_cases(cat)
            items = list(pool.map(decode,cases))
            if any(i in train_ids for _,_,i in items):
                raise ValueError(cat)
            images = [im for im,_,_ in items]
            truth = np.stack([t for _,t,_ in items])
            bad = truth.any(axis=(1,2))
            totals[0]+=int(bad.sum())
            totals[1]+=int((~bad).sum())
            row = {}
            if mode=="unet":
                maps=[]
                for kind in ("efficientad","patchcore"):
                    original,info=model_for(kind,cat)
                    _,m = infer(original,kind,images)
                    maps.append(m/info["pixel_threshold"])
                    del original
                x=channels(np.stack([np.asarray(im) for im in images]),*maps)
                predicted = predict(model,x)
                del x,maps
            else:
                spec = meta["results"][mode+"-"+cat]
                path = run/f"{mode}-{cat}.pt"
                assert digest(path)==spec["bank_hash"]
                state = torch.load(path,map_location=DEVICE,weights_only=True)
                assert state["weights"]==digest(WEIGHTS[mode][0])
                model.memory_bank = state["bank"]
                s,m = infer(model,"patchcore",images)
                positive = s>spec["image_threshold"]
                row.update(tp=int(positive[bad].sum()),fp=int(positive[~bad].sum()))
                predicted=m>spec["pixel_threshold"]
            sm=scores(predicted[bad],truth[bad])
            row.update(n=int(bad.sum()),metrics=sm.mean(axis=0).tolist(),
                       missed=int((sm[:,0]==0).sum()),normal_area=float(predicted[~bad].mean()))
            report["categories"][cat]=row
            print(cat,totals,flush=True)
            write_json(CACHE/f"secondary-{tag}-progress.json",report)
    assert totals==[1258,467]
    rows=list(report["categories"].values())
    summary=dict(macro=np.mean([r["metrics"] for r in rows],axis=0).tolist(),
                 missed=sum(r["missed"] for r in rows),normal_area=float(np.mean([r["normal_area"] for r in rows])))
    if mode!="unet":
        tp,fp=[sum(r[k] for r in rows) for k in ("tp","fp")]
        summary.update(tp=tp,fp=fp,accuracy=(tp+467-fp)/1725,f1=2*tp/(tp+fp+1258))
    print(summary)
    report["summary"]=summary
    write_json(dest,report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["unet","resnet18","wide_resnet50_2"])
    parser.add_argument("--wide-all", action="store_true")
    evaluate(**vars(parser.parse_args()))
