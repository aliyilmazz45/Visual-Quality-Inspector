"""All normal TRAIN images, fixed WideResNet50-2, same 512-vector inference budget."""
from datetime import datetime,timezone
import os
import json
import numpy as np
import torch
from nine_backbones import WEIGHTS, network, fit_bank
from nine_data import ROOT, SPEC, SEED, DEVICE, cats, paths, inputs, partition, infer, write_json, digest
from nine_calibration import measure

RUN = ROOT/"models/checkpoints/wide-all-01"
NAME = "wide_resnet50_2"


def main():
    RUN.mkdir(exist_ok=True,parents=True)
    if (RUN/"run.json").exists():
        raise FileExistsError("Keep previous results")
    meta = dict(start=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),seed=SEED,device=DEVICE,
                split=SPEC["split"],status="running",bank=512,fit_n=0,results={})
    print(meta,flush=True)
    write_json(RUN/"run.json",meta)
    try:
        model=network(NAME)
        weights=digest(WEIGHTS[NAME][0])
        for cat in cats:
            n=len(paths(cat,"train"))
            bank=fit_bank(model,cat,limit=None)
            path=RUN/f"{NAME}-{cat}.pt"
            torch.save(dict(bank=bank.cpu(),split=SPEC["split"],weights=weights),path)
            model.memory_bank=torch.load(path,map_location=DEVICE,weights_only=True)["bank"]
            imgs,truth=inputs(cat)
            s,m=infer(model,"patchcore",imgs)
            idx=np.array([partition(i) for i in range(len(truth))])
            cal=idx=="cal"
            s=s.reshape(-1,2)
            m=m.reshape(-1,2,256,256)
            t=float(np.quantile(s[cal,0],.95))
            pixel=float(np.quantile(m[cal,0,::4,::4],.995))
            meta["fit_n"]+=n
            meta["results"][NAME+"-"+cat]=dict(fit_n=n,image_threshold=t,pixel_threshold=pixel,
                bank_hash=digest(path),dev=measure(s[idx=="dev"]/t),hold=measure(s[idx=="hold"]/t))
            print(cat,n,meta["fit_n"],flush=True)
            write_json(RUN/"run.json",meta)
        assert meta["fit_n"]==2903
        meta["status"]="complete"
    except Exception as exc:
        meta.update(status="failed",error=str(exc))
        raise
    finally:
        meta["end"]=datetime.now(timezone.utc).isoformat()
        write_json(RUN/"run.json",meta)


if __name__=="__main__":
    main()
