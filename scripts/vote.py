"""Dimensionless ratios relative to a fixed TRAIN-only cutoff."""
import math


def fuse(a,b,rule):
    if rule == "geometric":
        return math.sqrt(max(0,a*b))
    if rule == "maximum":
        return max(a,b)
    if rule == "minimum":
        return min(a,b)
    w = {"mean":.5, "ead75":.75, "pc75":.25}[rule]
    return w*a+(1-w)*b


def decision(a,b,rule):
    score = fuse(a,b,rule)
    return score, ("İnceleme" if (a>1)!=(b>1) else "Kusurlu" if score>1 else "Normal")
