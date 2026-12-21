"""Pixel-only refinement. Never changes the image decision or raw map."""
import numpy as np


def focus_threshold(values, threshold, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("Invalid mask fraction")
    if not fraction:
        return threshold
    background = float(np.median(values))
    return max(threshold, background + fraction * (float(values.max()) - background))
