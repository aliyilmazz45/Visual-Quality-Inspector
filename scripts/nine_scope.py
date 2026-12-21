"""Separate scope warning benchmark. Frozen before reading defect rows."""
import gzip
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F

from nine_data import ROOT, CACHE, DEVICE, paths, cats, digest, write_json, open_image, RESIZE, NORMALIZE, load_checkpoint, DATA, json, os

SHA = "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073"
PATH = ROOT/"data/auxiliary/fashion-test.gz"


@torch.inference_mode()
def main():
    print(os.getpid(),flush=True)
    if not PATH.exists():
        url = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz"
        PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = PATH.with_suffix(".gz.part")
        with urlopen(url, timeout=60) as response:
            tmp.write_bytes(response.read(4422103))
        if digest(tmp) != SHA:
            raise ValueError("Invalid Fashion-MNIST download")
        tmp.replace(PATH)
    if digest(PATH) != SHA:
        raise ValueError("Invalid Fashion-MNIST sample file")
    with gzip.open(PATH) as stream:
        imgs = np.frombuffer(stream.read(7840016)[16:],dtype="uint8").reshape(10000,28,28)
    ck = ROOT/"models/checkpoints/full-01/classifier-classifier/model.pt"
    network,_ = load_checkpoint(ck,DEVICE)
    network.fc = torch.nn.Identity()
    def extract(item):
        return RESIZE(open_image(item) if isinstance(item, type(PATH)) else Image.fromarray(item).convert("RGB"))
    def vectors(items):
        chunks=[]
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i in range(0,len(items),16):
                batch = torch.stack(list(pool.map(extract,items[i:i+16])))
                chunks.append(F.normalize(network(NORMALIZE(batch.to(DEVICE))),dim=1).cpu())
        return torch.cat(chunks)
    train = [p for c in cats for p in paths(c,"train")[:48]]
    assert len(train)==720
    centers = F.normalize(vectors(train).view(15,48,-1).mean(dim=1),dim=1)
    def distance(items):
        return (1-(vectors(items)@centers.T).amax(dim=1)).numpy()
    cal = distance([p for c in cats for p in paths(c)[::2]])
    threshold = float(np.quantile(cal,.95))
    cfg = dict(centers=centers.tolist(), threshold=threshold, classifier=digest(ck))
    write_json(ROOT/"models/checkpoints/full-01/scope-centers.json",cfg)
    print("Frozen",threshold,flush=True)
    samples = {"normal":[p for c in cats for p in paths(c)[1::2]],
               "fashion":imgs[::25],
               "defect":[DATA/r["path"] for r in json.loads((ROOT/"results/full-01-patchcore.json").read_text("utf8"))["oracle"]["rows"] if r["defect"]]}
    output={}
    for name,items in samples.items():
        d = distance(items)
        output[name] = dict(n=len(d),warnings=int(sum(d>threshold)),rate=float(np.mean(d>threshold)))
        print(name,output[name],flush=True)
    write_json(CACHE/"scope.json",output)


if __name__=="__main__":
    main()
