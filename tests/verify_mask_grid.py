"""Check subset transforms against direct logical pixel operations."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from strict_mask_grid import evaluate,choose


def main():
    rng=np.random.default_rng(417)
    masks=rng.integers(0,32,(16,12,12))
    truth=rng.random((12,12,12))>.7
    values=evaluate(masks,truth,np.array(["dev","dev","hold","hold"]),5)
    for i in range(1,32):
        for j,m in enumerate([(masks&i)==i,(masks&i)!=0]):
            for p in range(2):
                block=m[p*8:p*8+8].reshape(2,4,12,12)
                t=truth[p*6:p*6+6]
                b=block[:,1:].reshape(6,12,12)
                hit=(b&t).sum((1,2))
                g=t.sum((1,2))
                a=b.sum((1,2))
                expected=[(2*hit/(a+g)).mean(),(hit/(a+g-hit)).mean(),(hit/g).mean(),
                          (hit/a.clip(min=1)).mean(),block[:,0].mean()]
                np.testing.assert_allclose(values[p,j*31+i-1],expected)
    v=np.full((2,6,5),.5)
    names=["focus_e","pc"]
    v[:,1,:4]=.6
    assert choose(v,names)[0]=="pc"
    for i in range(5):
        for p in range(2):
            w=v.copy()
            w[p,1,i]=.501 if i==4 else .499
            assert choose(w,names)[0]=="focus_e"
    print("PASS exhaustive direct comparison and rejection checks")


if __name__=="__main__":
    main()
