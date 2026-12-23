"""Pack 14 TRAIN-only candidate masks into one uint16 per pixel."""
import os
import numpy as np
from fit_mask_routes import candidates, dataset, cats, encoder, SPEC, ROOT, write_json
from mask_runtime import settings

DEST=ROOT/"results/mask-grid-01"


def main():
    DEST.mkdir(exist_ok=True)
    policy,cfg,pc,meta=settings()
    assert policy["split"]==SPEC["split"]
    if (DEST/"policy.json").exists():
        raise FileExistsError("Frozen study")
    net=encoder()
    print(os.getpid(),flush=True)
    for c in cats:
        images,truth,parts=dataset(c)
        packed=np.zeros((len(images),256,256),np.uint16)
        names=[]
        for i,(key,mask) in enumerate(candidates(c,images,net,cfg,pc,meta)):
            names.append(key)
            packed |= mask.astype(np.uint16)<<i
        assert len(names)==len(set(names))==14
        tmp=DEST/f"{c}-tmp.npz"
        np.savez(tmp,names=names,masks=packed,truth=truth,parts=parts,split=SPEC["split"])
        tmp.replace(DEST/f"{c}.npz")
        print(c,len(images),flush=True)
    write_json(DEST/"ready.json",dict(pid=os.getpid(),categories=cats,split=SPEC["split"]))


if __name__=="__main__":
    main()
