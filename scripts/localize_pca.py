"""Separate, reduced DINOv2-S subspace experiment using TRAIN-only calibration."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torchvision.transforms import ToTensor
from localize_dino import encoder, OUT, SHA
from localize_study import measure, limits, cutoff, GRID
from nine_data import (DEVICE, SPEC, cats, paths, NORMALIZE, open_image, inputs, partition,
                       write_json, digest, split, ROOT)
from nine_secondary import decode
from prepare_splits import test_cases


@torch.inference_mode()
def extract(net,images,pca=None):
    result=[]
    for i in range(0,len(images),4):
        x=torch.stack([ToTensor()(im.resize((336,336),3)) for im in images[i:i+4]])
        with torch.autocast("cuda",enabled=DEVICE=="cuda"):
            features=net.get_intermediate_layers(NORMALIZE(x.to(DEVICE)),n=[5,6,7])
        z=torch.stack(features).float().mean(0).flatten(0,1)
        if pca is None:
            result.append(z.cpu())
        else:
            center,v=pca
            z=z-center
            err=torch.linalg.vector_norm(z-(z@v)@v.T,dim=1)
            result.append(torch.nn.functional.interpolate(err.reshape(-1,1,24,24),
                          size=256,mode="bilinear",align_corners=False)[:,0].cpu())
    return torch.cat(result)


def fit(net,meta):
    cfg=dict(pid=os.getpid(),split=SPEC["split"],sha=SHA,variance=.99,layers=[5,6,7],cats={})
    records=[]
    for cat in cats:
        lookup={p.name:p for p in paths(cat,"train")}
        examples=[open_image(lookup[n]) for n in meta["banks"][cat]["sources"]]
        assert len(examples)==8
        z=extract(net,examples)
        mu=z.mean(0)
        z=z-mu
        vals,v=torch.linalg.eigh(z.T@z)
        cumulative=vals.flip(0).cumsum(0)/vals.sum()
        rank=int((cumulative<.99).sum())+1
        model=(mu.to(DEVICE),v[:,-rank:].contiguous().to(DEVICE))
        dest=OUT/f"pca-{cat}.pt"
        torch.save(tuple(t.cpu() for t in model),dest)
        ims,truth=inputs(cat)
        x=extract(net,ims,model).numpy()
        part=np.array([partition(i) for i in range(len(truth))])
        q=cutoff(x[::2][part=="cal"])
        cfg["cats"][cat]=dict(rank=rank,q=q,sha=digest(dest))
        stats=[]
        for t in limits(x,q):
            mask=(x>t).reshape(-1,2,256,256)
            stats.append([measure(mask[part==p,1],mask[part==p,0],truth[part==p]) for p in ("dev","hold")])
        records.append(stats)
        print("fit",cat,rank,flush=True)
    avg=np.mean(records,axis=0)
    d=avg[:,0]
    i=int(np.argmax(.55*d[:,0]+.2*d[:,1]+.25*d[:,2]-d[:,4]))
    cfg.update(index=i,fraction=GRID[i],dev=d[i].tolist(),control=avg[i,1].tolist())
    write_json(OUT/"pca-policy.json",cfg)


def main():
    meta=json.loads((OUT/"manifest.json").read_text("utf8"))
    assert meta["split"]==SPEC["split"] and meta["sha256"]==SHA
    net=encoder()
    path=OUT/"pca-policy.json"
    if not path.exists():
        fit(net,meta)
    dest=OUT/"pca-secondary.json"
    if dest.exists():
        raise FileExistsError(dest)
    cfg=json.loads(path.read_text("utf8"))
    assert cfg["split"]==SPEC["split"] and cfg["sha"]==SHA and cfg["fraction"]==GRID[cfg["index"]]
    report=dict(pid=os.getpid(),policy=digest(path),categories={})
    ids={r["pixels_sha256"] for r in split["rows"]}
    counts=np.zeros(2,int)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for cat in cats:
            p=OUT/f"pca-{cat}.pt"
            assert digest(p)==cfg["cats"][cat]["sha"]
            model=torch.load(p,map_location=DEVICE,weights_only=True)
            batch=list(pool.map(decode,test_cases(cat)))
            assert not any(h in ids for _,_,h in batch)
            truth=np.stack([t for _,t,_ in batch])
            bad=truth.any((1,2))
            counts+=[bad.sum(),(~bad).sum()]
            x=extract(net,[im for im,_,_ in batch],model).numpy()
            mask=x>limits(x,cfg["cats"][cat]["q"])[cfg["index"]]
            report["categories"][cat]=measure(mask[bad],mask[~bad],truth[bad])
            write_json(ROOT/"logs/pca-partial.json",report)
            print("eval",cat,counts,flush=True)
    assert counts.tolist()==[1258,467]
    matrix=np.array(list(report["categories"].values()))
    report["macro"]=[*matrix[:,:5].mean(0).tolist(),int(matrix[:,5].sum())]
    print(report["macro"])
    write_json(dest,report)


if __name__=="__main__":
    main()
