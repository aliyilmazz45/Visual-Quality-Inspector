"""Cache paired TRAIN-only RGB and anomaly channels for the small U-Net."""
import numpy as np
from PIL import Image
from nine_data import CACHE, SEED, SPEC, cats, paths, model_for, open_image, proxy, infer, os


def make(cat):
    train = paths(cat,"train")
    images,labels = [],[]
    for i in range(80):
        img = open_image(train[i%len(train)]).resize((256,256),Image.Resampling.BILINEAR)
        if i%5:
            img,mask = proxy(img, SEED+50000+1000*cats.index(cat)+i)
        else:
            mask = np.zeros((256,256),dtype=bool)
        images.append(img)
        labels.append(mask)
    data = {"image":np.stack([np.asarray(x) for x in images]),"truth":np.stack(labels)}
    for kind in SPEC["models"]:
        model,info = model_for(kind,cat)
        _,maps = infer(model,kind,images)
        data[kind] = (maps/info["pixel_threshold"]).astype("float16")
        del model
    tmp = CACHE/f"fit-{cat}.tmp.npz"
    np.savez(tmp,**data)
    tmp.replace(CACHE/f"fit-{cat}.npz")


if __name__=="__main__":
    print(os.getpid(),flush=True)
    for cat in cats:
        if not (CACHE/f"fit-{cat}.npz").exists():
            make(cat)
        print(cat,flush=True)
