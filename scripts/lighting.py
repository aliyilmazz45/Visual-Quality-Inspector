"""Bounded, category-specific exposure correction."""

from PIL import Image, ImageEnhance, ImageStat


def luminance(image):
    return ImageStat.Stat(image.resize((64, 64), Image.Resampling.BOX).convert("L")).mean[0]


def correct(image, training_reference):
    level = luminance(image)
    if level >= 0.85 * training_reference:
        return image, 1.0
    gain = min(1.5, training_reference / max(level, 1))
    return ImageEnhance.Brightness(image).enhance(gain), gain
