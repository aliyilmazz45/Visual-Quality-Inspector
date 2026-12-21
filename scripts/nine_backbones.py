"""Equal-budget paired PatchCore comparison. Reuses local torchvision weights."""
import time
from datetime import datetime, timezone
from pathlib import Path
import torch
import numpy as np
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from nine_data import (ROOT,CACHE,DEVICE,SEED,SPEC,cats,paths,inputs,partition,infer,
                       RESIZE,NORMALIZE,open_image,write_json,digest,os,json)
from nine_calibration import measure

WEIGHTS = {
    "resnet18": (ROOT/"models/pretrained/resnet18-f37072fd.pth","f37072fd"),
    "wide_resnet50_2": (Path.home()/".cache/torch/hub/checkpoints/wide_resnet50_2-95faca4d.pth",
                       "95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8")
}
RUN = ROOT/"models/checkpoints/nine-bank-01"


def network(name):
    path,sha = WEIGHTS[name]
    if not path.exists() and name == "wide_resnet50_2":
        from torchvision.models import Wide_ResNet50_2_Weights
        Wide_ResNet50_2_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
    if not digest(path).startswith(sha):
        raise ValueError(path)
    model = PatchcoreModel(layers=["layer2","layer3"],backbone=name,pre_trained=False,num_neighbors=1)
    missing,_ = model.feature_extractor.feature_extractor.load_state_dict(
        torch.load(path,map_location="cpu",weights_only=True),strict=False)
    if missing:
        raise ValueError(missing)
    return model.to(DEVICE).eval()


@torch.inference_mode()
def fit_bank(model,cat,limit=48):
    # Same spatial positions and fixed 512 reference vectors for each backbone.
    examples = paths(cat,"train")[:limit]
    gen = torch.Generator().manual_seed(SEED+cats.index(cat))
    embeddings = []
    for i in range(0,len(examples),4):
        batch = torch.stack([RESIZE(open_image(p)) for p in examples[i:i+4]])
        feat = model.feature_extractor(NORMALIZE(batch.to(DEVICE)))
        emb = model.generate_embedding({k:model.feature_pooler(v) for k,v in feat.items()})
        emb = model.reshape_embedding(emb).reshape(len(batch),-1,emb.shape[1])
        for row in emb:
            embeddings.append(row[torch.randperm(len(row),generator=gen)[:64]])
    candidates = torch.cat(embeddings)
    distances = torch.full((len(candidates),),float("inf"),device=DEVICE)
    indices = torch.zeros(512,dtype=torch.long,device=DEVICE)
    squared = candidates.square().sum(1)
    for i in range(511):
        ref = candidates.index_select(0,indices[i:i+1])[0]
        distances = torch.minimum(distances,squared+ref.square().sum()-2*(candidates@ref))
        indices[i+1] = distances.argmax()
    return candidates[indices]


def main():
    RUN.mkdir(exist_ok=True,parents=True)
    log = dict(seed=SEED,pid=os.getpid(),start=datetime.now(timezone.utc).isoformat(),
               split=SPEC["split"],device=DEVICE,fit_n=48,bank=512,status="running",results={})
    print(log,flush=True)
    write_json(RUN/"run.json",log)
    try:
        for name in WEIGHTS:
            model = network(name)
            blocks,segment,elapsed = [],[],0.
            for cat in cats:
                path = RUN/f"{name}-{cat}.pt"
                if not path.exists():
                    bank = fit_bank(model,cat)
                    torch.save(dict(bank=bank.cpu(),split=SPEC["split"],weights=digest(WEIGHTS[name][0])),path)
                state = torch.load(path,map_location=DEVICE,weights_only=True)
                assert state["split"]==SPEC["split"] and state["weights"]==digest(WEIGHTS[name][0])
                model.memory_bank = state["bank"]
                images,truth = inputs(cat)
                idx = np.array([partition(i) for i in range(len(truth))])
                start = time.perf_counter()
                s,m = infer(model,"patchcore",images,size=4)
                elapsed += time.perf_counter()-start
                s = s.reshape(-1,2)
                m = m.reshape(-1,2,256,256)
                cal,hold = idx=="cal",idx=="hold"
                t = np.quantile(s[cal,0],.95)
                pixel = np.quantile(m[cal,0,::4,::4],.995)
                blocks.append(s[hold]/t)
                pred = m[hold,1]>pixel
                hits = (pred & truth[hold]).sum((1,2))
                total = pred.sum((1,2))+truth[hold].sum((1,2))
                segment.append([float(np.mean(2*hits/total)),float(np.mean(hits/(total-hits)))])
                log["results"][name+"-"+cat]=dict(score=measure(blocks[-1]),mask=segment[-1],
                    image_threshold=float(t),pixel_threshold=float(pixel),bank_hash=digest(path))
                print(name,cat,segment[-1],flush=True)
                write_json(RUN/"run.json",log)
            log[name]=dict(score=measure(np.concatenate(blocks)),mask=np.mean(segment,axis=0).tolist(),
                           seconds=elapsed)
            print(name,log[name],flush=True)
            del model
        log["status"]="complete"
        write_json(CACHE/"backbones.json",{k:log[k] for k in WEIGHTS})
    except Exception as exc:
        log.update(status="failed",error=str(exc))
        raise
    finally:
        log["end"]=datetime.now(timezone.utc).isoformat()
        write_json(RUN/"run.json",log)


if __name__=="__main__":
    main()
