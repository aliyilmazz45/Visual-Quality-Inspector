"""Fixed two-model region agreement, without changing image decisions."""
import numpy as np
from PIL import Image

# 0 background, 1 EfficientAD, 2 PatchCore, 3 agreement.
COLORS = np.array([[0, 0, 0], [69, 192, 255], [255, 162, 58], [255, 255, 255]], dtype=np.uint8)


def agreement(first, second):
    a, b = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Mask dimensions must match.")
    return a.astype(np.uint8) + 2 * b.astype(np.uint8)


def agreement_image(first, second):
    return Image.fromarray(COLORS[agreement(first, second)])
