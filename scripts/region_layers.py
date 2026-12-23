"""Disjoint spatial overlays, not calibrated probabilities."""
import numpy as np

PALETTE = np.array([[0,0,0], [255,218,50], [255,126,22], [224,30,57]], dtype=np.uint8)


def layers(a, b, fa, fb):
    a,b,fa,fb = (np.asarray(x, dtype=bool) for x in (a,b,fa,fb))
    if a.ndim != 2 or not a.shape == b.shape == fa.shape == fb.shape:
        raise ValueError("Incompatible masks")
    if (fa & ~a).any() or (fb & ~b).any():
        raise ValueError("Focus outside standard mask")
    return np.select([a & b, fa | fb, a | b], [3,2,1], default=0).astype(np.uint8)
