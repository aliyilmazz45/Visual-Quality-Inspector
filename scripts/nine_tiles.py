"""Overlapping crops at 1.6x alongside global view, paired validation pilot."""
from nine_data import CACHE, SPEC, inputs, partition, model_for, infer, write_json, os
from nine_calibration import measure
import numpy as np

PILOT = ("bottle","capsule","metal_nut")


def tiles(im):
    return [im.crop((x,y,x+160,y+160)) for x in (0,96) for y in (0,96)]


if __name__ == "__main__":
    print(os.getpid(),flush=True)
    result = {}
    for kind in SPEC["models"]:
        outputs = []
        for cat in PILOT:
            images,_ = inputs(cat)
            model,info = model_for(kind,cat)
            chunks = []
            for i in range(0,len(images),12):
                values,_ = infer(model,kind,[t for im in images[i:i+12] for t in tiles(im)])
                chunks.append(values.reshape(-1,4).max(axis=1))
            local = np.concatenate(chunks).reshape(-1,2)
            with np.load(CACHE/f"{cat}.npz") as d:
                cal = d["part"]=="cal"
                hold = d["part"]=="hold"
                global_scores = d[kind]
            local /= np.quantile(local[cal,0],.95)
            combined = np.maximum(global_scores,local)
            outputs.append(np.stack([global_scores[hold],local[hold],combined[hold]],axis=0))
            print(kind,cat,len(images),flush=True)
            del model
        result[kind] = {k:measure(v) for k,v in zip(("global","tiles","both"),np.concatenate(outputs,axis=1))}
        print(kind,result[kind],flush=True)
    write_json(CACHE/"tiles.json",result)
