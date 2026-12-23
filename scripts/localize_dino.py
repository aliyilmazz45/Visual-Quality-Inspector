"""Small frozen DINOv2 patch retrieval baseline. No learned head."""
import os
import requests
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms import ToTensor
import timm
from safetensors.torch import load_file
from nine_data import (ROOT, DEVICE, SPEC, cats, paths, inputs, open_image,
                       NORMALIZE, digest, write_json, SEED)

OUT = ROOT/"results/localize-01"
MODEL = "vit_small_patch14_dinov2.lvd142m"
REV = "4610ca143709d58a633b6397a74412c2c3842454"
URL = f"https://huggingface.co/timm/{MODEL}/resolve/{REV}/model.safetensors"
SHA = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
WEIGHT = ROOT/"models/dino-small-01/model.safetensors"


def encoder(download=False):
    if not WEIGHT.exists() and download:
        WEIGHT.parent.mkdir(exist_ok=True,parents=True)
        tmp = WEIGHT.with_suffix(".part")
        with requests.get(URL,stream=True,timeout=(15,80)) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1024*1024):
                    f.write(chunk)
                    if f.tell()>88240510:
                        raise ValueError("Unexpected size")
        if digest(tmp)!=SHA:
            raise ValueError("Checksum mismatch")
        tmp.replace(WEIGHT)
    if digest(WEIGHT)!=SHA:
        raise ValueError(WEIGHT)
    model=timm.create_model(MODEL,pretrained=False,num_classes=0,dynamic_img_size=True)
    model.load_state_dict(load_file(str(WEIGHT)))
    return model.eval().to(DEVICE)


@torch.inference_mode()
def retrieve(net,images,bank=None):
    chunks=[]
    for i in range(0,len(images),4):
        x=torch.stack([ToTensor()(im.resize((336,336),3)) for im in images[i:i+4]])
        with torch.autocast("cuda",enabled=DEVICE=="cuda"):
            z=net.forward_features(NORMALIZE(x.to(DEVICE)))[:,net.num_prefix_tokens:]
        z=F.normalize(z.float(),dim=-1)
        if bank is None:
            chunks.append(z.flatten(0,1))
        else:
            dist=1-(z.flatten(0,1) @ bank.T).amax(1)
            maps=F.interpolate(dist.reshape(-1,1,24,24),size=256,mode="bilinear",align_corners=False)
            chunks.append(maps[:,0].cpu())
    return torch.cat(chunks)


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
