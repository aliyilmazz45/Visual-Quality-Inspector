"""Frozen pixel study. Develop on TRAIN only, then run secondary evaluation separately."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from localize_dino import OUT, encoder, retrieve, SHA
from nine_data import cats, SPEC, CACHE, DEVICE, split, model_for, infer, digest, write_json, ROOT
from nine_unet import scores

POLICY=OUT/"policy.json"
KINDS=("ead","pc","dino","pair","spatial","trio")
GRID=(0.,.20,.35,.50,.65)


def anchors(raw):
    values=[]
    for x in raw:
        center=gaussian_filter(x.mean(0),4)
        spread=gaussian_filter(x.std(0),4)
        values.append((np.median(x),center,spread))
    return np.array([x[0] for x in values]), np.stack([x[1] for x in values]), np.stack([x[2] for x in values])


def fields(raw,ref):
    mid,center,spread=ref
    base=[]
    for i,x in enumerate(raw):
        floor=max(1e-7,float(np.median(spread[i])))
        base.append(np.maximum(0,(x-mid[i])/floor))
    e,p,d=base
    yield "ead",e
    yield "pc",p
    yield "dino",d
    yield "pair",np.sqrt(e*p)
    z=[np.maximum(0,(raw[i]-center[i])/(spread[i]+np.median(spread[i])+1e-7)) for i in (0,1)]
    yield "spatial",np.sqrt(z[0]*z[1])
    yield "trio",np.cbrt(e*p*d)


def cutoff(x):
    return float(np.quantile(x[:,::2,::2],.995))


def limits(x,q):
    background=np.median(x[:,::4,::4],axis=(1,2),keepdims=True)
    return [np.maximum(q,background+f*(x.max((1,2),keepdims=True)-background)) for f in GRID]


def measure(pos,neg,truth):
    per=scores(pos,truth)
    return [*per.mean(0).tolist(),float(neg.mean()),int((per[:,0]==0).sum())]


def validate():
    if POLICY.exists():
        raise FileExistsError(POLICY)
    manifest=json.loads((OUT/"manifest.json").read_text("utf8"))
    assert manifest["sha256"]==SHA and manifest["split"]==SPEC["split"] and len(manifest["banks"])==15
    cfg=dict(split=SPEC["split"],manifest=digest(OUT/"manifest.json"),grid=GRID,limits={},pid=os.getpid())
    results={k:[] for k in KINDS}
    for cat in cats:
        with np.load(CACHE/f"{cat}.npz") as data:
            part=data["part"]
            truth=data["truth"]
            raw=[data["efficientad_map"],data["patchcore_map"],np.load(OUT/f"{cat}.npy")]
        assert all(a.shape==(len(truth),2,256,256) for a in raw)
        cal=part=="cal"
        ref=anchors([a[cal,0] for a in raw])
        path=OUT/f"{cat}-ref.npz"
        np.savez(path,*ref)
        cfg["limits"][cat]={"ref":digest(path)}
        for key,x in fields([a.reshape(-1,256,256) for a in raw],ref):
            paired=x.reshape(-1,2,256,256)
            q=cutoff(paired[cal,0])
            cfg["limits"][cat][key]=q
            metrics=[]
            for t in limits(x,q):
                mask=(x>t).reshape(-1,2,256,256)
                metrics.append([measure(mask[part==p,1],mask[part==p,0],truth[part==p]) for p in ("dev","hold")])
            results[key].append(metrics)
        print(cat,flush=True)
    cfg["settings"]={}
    for k in KINDS:
        avg=np.mean(results[k],axis=0)
        dev=avg[:,0]
        # Penalize normal-image overpainting, reward coverage as well as overlap.
        utility=.55*dev[:,0]+.20*dev[:,1]+.25*dev[:,2]-dev[:,4]
        i=int(utility.argmax())
        cfg["settings"][k]=dict(index=i,fraction=GRID[i],dev=dev[i].tolist(),utility=float(utility[i]),
                                control=avg[i,1].tolist())
    cfg["primary"]=max(KINDS,key=lambda k:cfg["settings"][k]["utility"])
    print(cfg["settings"],cfg["primary"],flush=True)
    write_json(OUT/"validation.json",results)
    write_json(POLICY,cfg)


def evaluate():
    from nine_secondary import decode
    from prepare_splits import test_cases
    cfg=json.loads(POLICY.read_text("utf8"))
    meta=json.loads((OUT/"manifest.json").read_text("utf8"))
    assert cfg["split"]==SPEC["split"] and cfg["manifest"]==digest(OUT/"manifest.json")
    assert tuple(cfg["grid"])==GRID
    dest=OUT/"secondary.json"
    if dest.exists():
        raise FileExistsError(dest)
    data=dict(pid=os.getpid(),device=DEVICE,policy=digest(POLICY),categories={},role="secondary_known_category")
    ids={row["pixels_sha256"] for row in split["rows"]}
    net=encoder()
    print(data,flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for cat in cats:
            items=list(pool.map(decode,test_cases(cat)))
            assert not any(item[2] in ids for item in items)
            ims=[r[0] for r in items]
            truth=np.stack([r[1] for r in items])
            bad=truth.any((1,2))
            raw=[]
            for kind in ("efficientad","patchcore"):
                model,info=model_for(kind,cat)
                _,m=infer(model,kind,ims)
                raw.append(m/info["pixel_threshold"])
                del model
            bankfile=OUT/f"{cat}.pt"
            assert digest(bankfile)==meta["banks"][cat]["sha"]
            bank=torch.load(bankfile,map_location=DEVICE,weights_only=True)
            raw.append(retrieve(net,ims,bank).numpy())
            refpath=OUT/f"{cat}-ref.npz"
            assert digest(refpath)==cfg["limits"][cat]["ref"]
            with np.load(refpath) as f:
                ref=[f[k] for k in f.files]
            row=dict(defects=int(bad.sum()),normal=int((~bad).sum()),methods={})
            for k,x in fields(raw,ref):
                threshold=limits(x,cfg["limits"][cat][k])[cfg["settings"][k]["index"]]
                mask=x>threshold
                row["methods"][k]=measure(mask[bad],mask[~bad],truth[bad])
            data["categories"][cat]=row
            print(cat,row["defects"],flush=True)
            write_json(ROOT/"logs/localize-partial.json",data)
    rows=list(data["categories"].values())
    assert [sum(r[key] for r in rows) for key in ("defects","normal")]==[1258,467]
    data["macro"]={}
    for k in KINDS:
        stats=np.array([r["methods"][k] for r in rows])
        data["macro"][k]=[*stats[:,:5].mean(0).tolist(),int(stats[:,5].sum())]
    print(data["macro"])
    write_json(dest,data)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["validate","evaluate"])
    args=parser.parse_args()
    (validate if args.mode=="validate" else evaluate)()
