"""Secondary evaluation only. Never alters the frozen policy."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from strict_mask_grid import DEST
from fit_mask_routes import candidates,encoder,write_json
from nine_secondary import decode
from nine_data import split,digest
from nine_unet import scores
from prepare_splits import test_cases
from mask_runtime import settings,combine,rule_parts


def main():
    policy,cfg,pc,meta=settings()
    path=DEST/"policy.json"
    frozen=json.loads(path.read_text("utf8"))
    assert all(policy[k]==v for k,v in frozen.items())
    ids={r["pixels_sha256"] for r in split["rows"]}
    net=encoder()
    report=dict(policy=digest(path),categories={})
    with ThreadPoolExecutor(max_workers=3) as pool:
        for c,rule in policy["routes"].items():
            if rule=="focus_e":
                continue
            rows=list(pool.map(decode,test_cases(c)))
            assert not any(h in ids for _,_,h in rows)
            truth=np.stack([t for _,t,_ in rows])
            bad=truth.any((1,2))
            keys=set(rule_parts(rule)[1])|{"focus_e"}
            masks={}
            for k,m in candidates(c,[im for im,_,_ in rows],net,cfg,pc,meta):
                if k in keys:
                    masks[k]=m
                if keys==masks.keys():
                    break
            def measure(m):
                return [*scores(m[bad],truth[bad]).mean(0).tolist(),float(m[~bad].mean())]
            report["categories"][c]=dict(old=measure(masks["focus_e"]),new=measure(combine(rule,masks)))
            print(c,report["categories"][c],flush=True)
            write_json(DEST/"audit-progress.json",report)
    write_json(DEST/"audit.json",report)


if __name__=="__main__":
    main()
