"""Enumerate every nonempty subset combined by uniform union or intersection."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"results/mask-grid-01"
BASE="focus_e"


def counts(hist,n):
    """Subset and superset zeta transforms count pixels for every rule."""
    sub=hist.copy()
    sup=hist.copy()
    for i in range(n):
        a=sub.reshape(-1,2,1<<i)
        a[:,1]+=a[:,0]
        b=sup.reshape(-1,2,1<<i)
        b[:,0]+=b[:,1]
    return np.concatenate((sup[1:],sub[-1]-sub[-2::-1]))


def evaluate(masks,truth,parts,n):
    size=1<<n
    sums=np.zeros((2,2*(size-1),5))
    for i,m in enumerate(masks):
        group=int(parts[i//4]=="hold")
        area=counts(np.bincount(m.ravel(),minlength=size),n)
        if i%4==0:
            sums[group,:,4]+=area/m.size
            continue
        gt=truth[i-i//4-1]
        tp=counts(np.bincount(m[gt],minlength=size),n)
        total=area+gt.sum()
        sums[group,:,:4]+=np.stack([2*tp/total,tp/(total-tp),tp/gt.sum(),tp/np.maximum(area,1)],1)
    for i,part in enumerate(("dev","hold")):
        assert (parts==part).any()
        sums[i]/=(parts==part).sum()
        sums[i,:,:4]/=3
    return sums


def choose(values,names):
    n=len(names)
    width=(1<<n)-1
    baseline=(1<<names.index(BASE))-1
    diff=values-values[:,baseline:baseline+1]
    diff[:,:,4]*=-1
    ok=(diff>=-1e-12).all(axis=(0,2)) & (diff[:,:,0]>1e-12).all(axis=0)
    # Singletons are identical under OR and AND. Keep only one.
    ok[width+np.array([1<<i for i in range(n)])-1]=False
    allowed=np.flatnonzero(ok)
    if len(allowed):
        best=max(allowed,key=lambda i:(diff[:,i,0].min(),diff[:,i,0].mean(),
                                       -int(i%width+1).bit_count()))
    else:
        best=baseline
    keys=[name for j,name in enumerate(names) if (best%width+1)&(1<<j)]
    rule=("&" if best<width else "|").join(keys)
    return rule,dict(eligible=len(allowed),total=2*width-n,
                     baseline=values[:,baseline].tolist(),selected=values[:,best].tolist())


def main():
    ready=json.loads((DEST/"ready.json").read_text("utf8"))
    previous=json.loads((ROOT/"results/mask-routes-01/policy.json").read_text("utf8"))
    assert ready["split"]==previous["split"] and len(ready["categories"])==15
    policy=dict(split=previous["split"],sources=previous["sources"],routes={},version=2)
    report={}
    for c in ready["categories"]:
        with np.load(DEST/f"{c}.npz") as data:
            assert data["split"].item()==ready["split"]
            names=data["names"].tolist()
            assert len(set(names))==len(names)==14
            values=evaluate(data["masks"],data["truth"],data["parts"],len(names))
        rule,row=choose(values,names)
        policy["routes"][c]=rule
        report[c]=row
        np.save(DEST/f"{c}-metrics.npy",values)
        print(c,rule,row["eligible"],flush=True)
    for key,obj in [("scores",report),("policy",policy)]:
        path=DEST/f"{key}.json"
        if path.exists() and json.loads(path.read_text("utf8"))!=obj:
            raise ValueError("Frozen study changed")
        path.write_text(json.dumps(obj,indent=2)+"\n","utf8")


if __name__=="__main__":
    main()
