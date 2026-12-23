"""Freeze category mask routing using new TRAIN/val synthetic examples only."""
import json
import os
from time import perf_counter
from datetime import datetime, timezone
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from nine_data import (SPEC, DEVICE, SEED, ROOT, cats, partition, paths, open_image,
                       infer, model_for, digest, write_json)
from localize_dino import OUT, encoder, retrieve
from localize_pca import extract
from localize_study import fields, limits, POLICY
from mask_focus import focus_threshold
from nine_unet import scores

DEST=ROOT/"results/mask-routes-01"
BASE="focus_e"
TYPES=("scratch","stain","shift")


def make(im,rng,j):
    x,y=map(int,rng.integers(48,208,2))
    mask=Image.new("L",im.size)
    pen=ImageDraw.Draw(mask)
    if j==0:
        pen.line([(x-26,y-12),(x-4,y+2),(x+24,y+13)],fill=255,width=int(rng.integers(2,6)))
    else:
        w,h=map(int,rng.integers(9,30,2))
        radii=rng.uniform(.65,1.2,14)
        pen.polygon([(x+int(w*r*np.cos(a)),y+int(h*r*np.sin(a)))
                     for r,a in zip(radii,np.arange(14)*np.pi/7)],fill=255)
    img=np.asarray(im).astype(float)
    gt=np.asarray(mask)>0
    sign=1 if img[gt].mean()<128 else -1
    patch=np.roll(img,(12,19),(0,1)) if j==2 else img
    amount=(rng.uniform(50,105),rng.uniform(22,58),rng.uniform(14,36))[j]
    alt=Image.fromarray(np.clip(patch+sign*amount,0,255).astype(np.uint8))
    return Image.composite(alt,im,mask.filter(ImageFilter.GaussianBlur((.45,1.4,.8)[j]))),gt


def dataset(c):
    images,truth,parts=[],[],[]
    for i,path in enumerate(paths(c)):
        if partition(i)=="cal":
            continue
        im=open_image(path).resize((256,256),Image.Resampling.BILINEAR)
        images.append(im)
        parts.append(partition(i))
        rng=np.random.default_rng(930000+SEED+1000*cats.index(c)+i)
        for j in range(3):
            alt,gt=make(im,rng,j)
            images.append(alt)
            truth.append(gt)
    return images,np.stack(truth),np.array(parts)


def candidates(c,images,net,cfg,pc,manifest):
    raw=[]
    for k in ("efficientad","patchcore"):
        model,info=model_for(k,c)
        _,m=infer(model,k,images)
        raw.append(m/info["pixel_threshold"])
        del model
    a,b=[v>1 for v in raw]
    fa,fb=[np.stack([v>focus_threshold(v,1,SPEC["models"][k]["fraction"]) for v in arr])
           for arr,k in zip(raw,("efficientad","patchcore"))]
    yield BASE,fa
    yield "focus_p",fb
    yield "standard_e",a
    yield "standard_p",b
    yield "common",a&b
    yield "core",(a&b)|fa|fb
    yield "union",a|b
    path=OUT/f"{c}.pt"
    assert digest(path)==manifest["banks"][c]["sha"]
    bank=torch.load(path,map_location=DEVICE,weights_only=True)
    raw.append(retrieve(net,images,bank).numpy())
    path=OUT/f"{c}-ref.npz"
    assert digest(path)==cfg["limits"][c]["ref"]
    with np.load(path) as f:
        ref=[f[k] for k in f.files]
    for k,x in fields(raw,ref):
        yield k,x>limits(x,cfg["limits"][c][k])[cfg["settings"][k]["index"]]
    path=OUT/f"pca-{c}.pt"
    assert digest(path)==pc["cats"][c]["sha"]
    x=extract(net,images,torch.load(path,map_location=DEVICE,weights_only=True)).numpy()
    yield "pca",x>limits(x,pc["cats"][c]["q"])[pc["index"]]


def summarize(mask,truth,parts):
    group=mask.reshape(-1,4,256,256)
    out={}
    for p in ("dev","hold"):
        use=parts==p
        rows=scores(group[use,1:].reshape(-1,256,256),truth[np.repeat(use,3)])
        out[p]=[*rows.mean(0).tolist(),float(group[use,0].mean())]
    return out


def choose(dev):
    base=dev[BASE]
    def utility(v):
        return .55*v[0]+.20*v[1]+.25*v[2]-v[4]
    eligible=[BASE]+[k for k,v in dev.items() if v[0]>=base[0]+.01 and v[1]>=base[1]
                     and v[2]>=base[2]-.1 and v[4]<=base[4]+.01]
    return max(eligible,key=lambda k:utility(dev[k]))


def main():
    DEST.mkdir(exist_ok=True)
    target=DEST/"policy.json"
    if target.exists():
        raise FileExistsError(target)
    files=[POLICY,OUT/"pca-policy.json",OUT/"manifest.json"]
    cfg,pc,meta=[json.loads(p.read_text("utf8")) for p in files]
    assert SPEC["split"]==cfg["split"]==pc["split"]==meta["split"]
    assert cfg["manifest"]==digest(files[2])
    report=dict(pid=os.getpid(),device=DEVICE,start=datetime.now(timezone.utc).isoformat(),categories={})
    policy=dict(split=SPEC["split"],sources={p.name:digest(p) for p in files},routes={})
    print(report,flush=True)
    net=encoder()
    for c in cats:
        start=perf_counter()
        images,truth,parts=dataset(c)
        stats={k:summarize(m,truth,parts) for k,m in candidates(c,images,net,cfg,pc,meta)}
        pick=choose({k:v["dev"] for k,v in stats.items()})
        policy["routes"][c]=pick
        report["categories"][c]=dict(n=len(images),dev=int((parts=="dev").sum()),
                                      hold=int((parts=="hold").sum()),stats=stats)
        print(c,pick,len(images),round(perf_counter()-start,2),flush=True)
        write_json(DEST/"development.json",report)
    write_json(target,policy)
    report["end"]=datetime.now(timezone.utc).isoformat()
    write_json(DEST/"development.json",report)


if __name__=="__main__":
    main()
