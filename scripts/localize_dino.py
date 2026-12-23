"""Small frozen DINOv2 patch retrieval baseline. No learned head."""
import os
import numpy as np
import torch
import timm
from nine_data import (ROOT, DEVICE, SPEC, cats, paths, inputs, open_image,
                       digest, write_json, SEED)

from mask_runtime import OUT, SHA, URL, WEIGHT, encoder, retrieve

def build():
    if (OUT/"policy.json").exists() or (OUT/"pca-policy.json").exists():
        raise FileExistsError("Preserve frozen reference banks")
    OUT.mkdir(parents=True,exist_ok=True)
    print(os.getpid(), DEVICE, flush=True)
    net=encoder(True)
    meta=dict(source=URL,license="Apache-2.0",sha256=SHA,bytes=WEIGHT.stat().st_size,
              split=SPEC["split"],seed=SEED,device=DEVICE,version=timm.__version__,banks={})
    for cat in cats:
        train=paths(cat,"train")
        ids=np.random.default_rng(SEED+cats.index(cat)).choice(len(train),8,replace=False)
        selected=[train[i] for i in ids]
        bank=retrieve(net,[open_image(p) for p in selected])
        path=OUT/f"{cat}.pt"
        torch.save(bank.cpu(),path)
        images,truth=inputs(cat)
        maps=retrieve(net,images,bank).numpy().reshape(-1,2,256,256)
        np.save(OUT/f"{cat}.npy",maps)
        meta["banks"][cat]=dict(sha=digest(path),sources=[p.name for p in selected])
        write_json(OUT/"manifest.json",meta)
        print(cat,len(truth),flush=True)


if __name__=="__main__":
    build()
