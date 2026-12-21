"""Small RGB + EfficientAD + PatchCore mask refiner, trained only on TRAIN fit."""
import time
from datetime import datetime, timezone
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from nine_data import (CACHE, DEVICE, ROOT, SPEC, SEED, cats, paths, partition, inputs,
                       digest, write_json, os)

RUN = ROOT/"models/checkpoints/nine-mask-01"
EPOCHS = 12


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = block(5,8)
        self.mid = block(8,16)
        self.deep = block(16,32)
        self.up1 = block(48,16)
        self.up2 = block(24,8)
        self.out = nn.Conv2d(8,1,1)

    def forward(self,x):
        a = self.low(x)
        b = self.mid(F.max_pool2d(a,2))
        c = self.deep(F.max_pool2d(b,2))
        d = self.up1(torch.cat([F.interpolate(c,scale_factor=2),b],1))
        return self.out(self.up2(torch.cat([F.interpolate(d,scale_factor=2),a],1)))


def channels(images,ead,pc):
    rgb = torch.as_tensor(images).permute(0,3,1,2).float()/255
    maps = torch.from_numpy(np.stack([ead,pc],axis=1)).float().clamp(0,10).log1p()
    return F.avg_pool2d(torch.cat([rgb,maps],1),2)


def dataset():
    x = torch.empty((1200,5,128,128),dtype=torch.float16)
    y = torch.empty((1200,1,128,128),dtype=torch.float16)
    for i,cat in enumerate(cats):
        sl = slice(i*80,(i+1)*80)
        with np.load(CACHE/f"fit-{cat}.npz") as d:
            x[sl] = channels(d["image"],d["efficientad"],d["patchcore"])
            y[sl] = F.avg_pool2d(torch.from_numpy(d["truth"][:,None]).float(),2)
    assert torch.isfinite(x).all()
    return x,y


def scores(pred,truth):
    hit = (pred & truth).sum(axis=(1,2))
    pos = pred.sum(axis=(1,2))
    gt = truth.sum(axis=(1,2))
    return np.stack([2*hit/(pos+gt),hit/(pos+gt-hit),hit/gt,hit/np.maximum(pos,1)],axis=1)


@torch.inference_mode()
def predict(net,x):
    net.eval()
    result = torch.cat([net(chunk.float().to(DEVICE)).cpu() for chunk in x.split(16)])
    return F.interpolate(result,(256,256),mode="bilinear",align_corners=False)[:,0].numpy()>0


def validate(net):
    results = {}
    for cat in cats:
        images,truth = inputs(cat)
        with np.load(CACHE/f"{cat}.npz") as d:
            idx = d["part"]=="hold"
            a,b = (d[k+"_map"][idx] for k in ("efficientad","patchcore"))
        rgb = np.stack([np.asarray(im) for i,im in enumerate(images) if idx[i//2]])
        x = channels(rgb,a.reshape(-1,256,256),b.reshape(-1,256,256))
        masks = [a>1,b>1,predict(net,x).reshape(a.shape)]
        results[cat] = [scores(m[:,1],truth[idx]).mean(axis=0).tolist()+[float(m[:,0].mean())] for m in masks]
    macro = np.mean(list(results.values()),axis=0).tolist()
    print("hold",macro,flush=True)
    write_json(CACHE/"unet-hold.json",dict(categories=results,macro=macro))


def train():
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/"best.pt").exists():
        raise FileExistsError("Preserve the previous checkpoint")
    log = dict(pid=os.getpid(),start=datetime.now(timezone.utc).isoformat(),seed=SEED,device=DEVICE,
               split_sha256=SPEC["split"],epochs=EPOCHS,status="running",loss=[],lr=.002,batch=16,
               step=0,training_pairs=1200,model="Refiner",resolution=128)
    print(log,flush=True)
    write_json(RUN/"run.json",log)
    try:
        net = Refiner().to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(),lr=log["lr"])
        x,y = dataset()
        # Dev is disjoint from the supervised training inputs. No official masks here.
        dev=[]
        for cat in cats:
            images,truth = inputs(cat)
            with np.load(CACHE/f"{cat}.npz") as d:
                idx = d["part"]=="dev"
                a,b = (d[k+"_map"][idx,1] for k in ("efficientad","patchcore"))
            rgb = np.stack([np.asarray(im) for im,keep in zip(images[1::2],idx) if keep])
            dev.append((channels(rgb,a,b),truth[idx]))
        best=-1
        for epoch in range(EPOCHS):
            net.train()
            losses=[]
            for ids in torch.randperm(len(x)).split(16):
                batch,target = x[ids].float().to(DEVICE),y[ids].float().to(DEVICE)
                k = log["step"]%4
                batch,target = [torch.rot90(z,k,(2,3)) for z in (batch,target)]
                opt.zero_grad(set_to_none=True)
                logits=net(batch)
                prob=logits.sigmoid()
                dice=(2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)
                loss=F.binary_cross_entropy_with_logits(logits,target)+1-dice
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss")
                loss.backward()
                opt.step()
                log["step"]+=1
                losses.append(loss.item())
            score=float(np.mean([scores(predict(net,xx),yy)[:,0].mean() for xx,yy in dev]))
            log["loss"].append([float(np.mean(losses)),score])
            print(epoch+1,log["step"],log["loss"][-1],flush=True)
            torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),step=log["step"],
                            seed=SEED,epoch=epoch+1,rng=torch.get_rng_state()),RUN/"last.pt")
            if score>best:
                best=score
                log["best_epoch"]=epoch+1
                torch.save(net.state_dict(),RUN/"best.pt")
            write_json(RUN/"run.json",log)
        net.load_state_dict(torch.load(RUN/"best.pt",weights_only=True,map_location=DEVICE))
        log["sha256"]=digest(RUN/"best.pt")
        validate(net)
        log["status"]="complete"
    except Exception as exc:
        log.update(status="failed",error=str(exc))
        raise
    finally:
        log["end"]=datetime.now(timezone.utc).isoformat()
        write_json(RUN/"run.json",log)


if __name__=="__main__":
    train()
