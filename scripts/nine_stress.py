"""Paired low/high light and blur stress test with desktop correction."""
from nine_data import CACHE, ROOT, SPEC, cats, inputs, partition, model_for, infer, write_json, json, os
from nine_calibration import measure
from lighting import desktop_exposure
from PIL import ImageEnhance, ImageFilter
import numpy as np

if __name__ == "__main__":
    ref = json.loads((ROOT/"models/checkpoints/full-01/lighting-calibration.json").read_text("utf8"))
    assert ref["split_sha256"] == SPEC["split"]
    conditions = ("clean","dark","dark_auto","bright","bright_auto","blur","clean_auto")
    print(os.getpid(),flush=True)
    output = {k:[] for k in SPEC["models"]}
    for cat in cats:
        images,_ = inputs(cat)
        batch = []
        for im in [im for i,im in enumerate(images) if partition(i//2)=="hold"][:8]:
            dark,bright = [ImageEnhance.Brightness(im).enhance(f) for f in (.7,1.35)]
            def auto(x):
                return desktop_exposure(x,ref["luminance"][cat],"Otomatik",1)[0]
            batch.extend([im,dark,auto(dark),bright,auto(bright),im.filter(ImageFilter.GaussianBlur(2)),auto(im)])
        for k in output:
            model,info = model_for(k,cat)
            s,_ = infer(model,k,batch)
            output[k].append((s/info["image_threshold"]).reshape(-1,2,len(conditions)))
            del model
        print(cat,flush=True)
    result = {}
    for k,blocks in output.items():
        values = np.concatenate(blocks)
        result[k] = {c:measure(values[:,:,i]) for i,c in enumerate(conditions)}
        print(k,[(c,m["n"],m["fp"],m["tp"]) for c,m in result[k].items()])
    write_json(CACHE/"stress.json",result)
