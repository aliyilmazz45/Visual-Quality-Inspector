"""Non-blocking input quality warnings. Does not change classification."""
import numpy as np
from PIL import Image, ImageFilter


def quality_features(image):
    gray = image.convert("L").resize((256,256),Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.float32)
    residual = pixels - np.asarray(gray.filter(ImageFilter.GaussianBlur(1)),dtype=np.float32)
    contrast = float(pixels.std())
    return np.array([pixels.mean(),contrast,residual.std()/max(contrast,1)],dtype=float)


def warnings_for(image, bounds):
    issues = []
    if min(image.size)<128:
        issues.append("Düşük çözünürlük")
    if bounds:
        mean, contrast, detail = quality_features(image)
        ref, cmin, dmin, dmax = bounds
        if mean < .75*ref:
            issues.append("Az ışık")
        if mean > 1.25*ref:
            issues.append("Fazla ışık")
        if contrast < cmin:
            issues.append("Düşük kontrast")
        if detail < dmin:
            issues.append("Olası bulanıklık")
        if detail > dmax:
            issues.append("Olası gürültü")
    return issues
