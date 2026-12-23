"""Offline segmentation primitives shared by the study and desktop."""
import json
import torch
from torch.nn import functional as F
from torchvision.transforms import ToTensor
from vqi_runtime import NORMALIZE
from mask_focus import focus_threshold
from functools import lru_cache
import numpy as np
from download_resources import ROOT, digest

GRID=(0.,.20,.35,.50,.65)
OUT = ROOT/"results/localize-01"
MODEL = "vit_small_patch14_dinov2.lvd142m"
REV = "4610ca143709d58a633b6397a74412c2c3842454"
URL = f"https://huggingface.co/timm/{MODEL}/resolve/{REV}/model.safetensors"
SHA = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
WEIGHT = ROOT/"models/dino-small-01/model.safetensors"


def encoder(download=False,device=None):
    import timm
    import requests
    from safetensors.torch import load_file
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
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
    return model.eval().to(device)


@torch.inference_mode()
def retrieve(net,images,bank=None):
    device=next(net.parameters()).device.type
    chunks=[]
    for i in range(0,len(images),4):
        x=torch.stack([ToTensor()(im.resize((336,336),3)) for im in images[i:i+4]])
        with torch.autocast("cuda",enabled=device=="cuda"):
            z=net.forward_features(NORMALIZE(x.to(device)))[:,net.num_prefix_tokens:]
        z=F.normalize(z.float(),dim=-1)
        if bank is None:
            chunks.append(z.flatten(0,1))
        else:
            dist=1-(z.flatten(0,1) @ bank.T).amax(1)
            maps=F.interpolate(dist.reshape(-1,1,24,24),size=256,mode="bilinear",align_corners=False)
            chunks.append(maps[:,0].cpu())
    return torch.cat(chunks)


@torch.inference_mode()
def extract(net,images,pca=None):
    device=next(net.parameters()).device.type
    result=[]
    for i in range(0,len(images),4):
        x=torch.stack([ToTensor()(im.resize((336,336),3)) for im in images[i:i+4]])
        with torch.autocast("cuda",enabled=device=="cuda"):
            features=net.get_intermediate_layers(NORMALIZE(x.to(device)),n=[5,6,7])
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


def limits(x,q):
    background=np.median(x[:,::4,::4],axis=(1,2),keepdims=True)
    return [np.maximum(q,background+f*(x.max((1,2),keepdims=True)-background)) for f in GRID]




ROUTE_FILE = ROOT/"configs/category_masks.json"
NAMES = {"focus_e":"EfficientAD odaklı","focus_p":"PatchCore odaklı",
         "standard_e":"EfficientAD standart","standard_p":"PatchCore standart",
         "common":"Kesişim","core":"Kırmızı + turuncu","union":"Birleşim",
         "ead":"EfficientAD uyarlamalı","pc":"PatchCore uyarlamalı",
         "spatial":"Konumsal birleşim","pair":"Geometrik birleşim",
         "trio":"Üçlü birleşim","dino":"DINOv2 komşuluk","pca":"DINOv2 PCA"}


@lru_cache(maxsize=1)
def settings():
    policy=json.loads(ROUTE_FILE.read_text("utf8"))
    sources=[]
    for name in ("policy.json","pca-policy.json","manifest.json"):
        path=OUT/name
        if digest(path)!=policy["sources"][name]:
            raise ValueError("Maske ayarları doğrulanamadı")
        sources.append(json.loads(path.read_text("utf8")))
    return policy,*sources


@lru_cache(maxsize=1)
def local_net(device):
    return encoder(device=device)


def rule_parts(rule):
    op="&" if "&" in rule else "|"
    keys=rule.split(op)
    if not all(k in NAMES for k in keys) or len(set(keys))!=len(keys):
        raise ValueError("Maske kuralı geçersiz")
    return op,keys


def rule_label(rule):
    op,keys=rule_parts(rule)
    return (" ∩ " if op=="&" else " ∪ ").join(NAMES[k] for k in keys)


def combine(rule,masks):
    op,keys=rule_parts(rule)
    reduce=np.logical_and.reduce if op=="&" else np.logical_or.reduce
    return reduce([masks[k] for k in keys])


def category_mask(cat,raw,fractions,image,device,split,first=False):
    policy,cfg,pc,meta=settings()
    key=policy["first_routes" if first else "routes"][cat]
    _,keys=rule_parts(key)
    if split!=policy["split"] or not all(fractions):
        raise ValueError("Kategori maskesi için model veya veri ayrımı uyumsuz")
    a,b=[v>1 for v in raw]
    fa,fb=[v>focus_threshold(v,1,f) for v,f in zip(raw,fractions)]
    options=dict(focus_e=fa,focus_p=fb,standard_e=a,standard_p=b,
                 common=a&b,core=(a&b)|fa|fb,union=a|b)
    pending=set(keys)-options.keys()
    if not pending:
        return key,combine(key,options)
    third=np.zeros((1,256,256),np.float32)
    for pca in (False,True):
        if not (("pca" in pending) if pca else pending.intersection(("trio","dino"))):
            continue
        from PIL import Image
        ims=[image.resize((256,256),Image.Resampling.BILINEAR)]
        path=OUT/(f"pca-{cat}.pt" if pca else f"{cat}.pt")
        expected=pc["cats"][cat]["sha"] if pca else meta["banks"][cat]["sha"]
        if digest(path)!=expected:
            raise ValueError("Referans belleği uyumsuz")
        model=torch.load(path,map_location=device,weights_only=True)
        net=local_net(device)
        if pca:
            x=extract(net,ims,model).numpy()
            options["pca"]=(x>limits(x,pc["cats"][cat]["q"])[pc["index"]])[0]
            continue
        third=retrieve(net,ims,model).numpy()
    if pending=={"pca"}:
        return key,combine(key,options)
    path=OUT/f"{cat}-ref.npz"
    if digest(path)!=cfg["limits"][cat]["ref"]:
        raise ValueError("Konum referansı uyumsuz")
    with np.load(path) as f:
        ref=[f[k] for k in f.files]
    maps=[raw[0][None],raw[1][None],third]
    for name,x in fields(maps,ref):
        if name in pending:
            options[name]=(x>limits(x,cfg["limits"][cat][name])[cfg["settings"][name]["index"]])[0]
            if set(keys)<=options.keys():
                break
    return key,combine(key,options)
