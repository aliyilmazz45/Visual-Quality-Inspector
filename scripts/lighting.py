"""Bounded, category-specific exposure correction."""

from PIL import Image, ImageEnhance, ImageStat


def luminance(image):
    return ImageStat.Stat(image.resize((64, 64), Image.Resampling.BOX).convert("L")).mean[0]


def correct(image, training_reference):
    """Original low-light protocol used by the stored stress experiment."""
    level = luminance(image)
    if level >= 0.85 * training_reference:
        return image, 1.0
    gain = min(1.5, training_reference / max(level, 1))
    return ImageEnhance.Brightness(image).enhance(gain), gain


def desktop_exposure(image, target, mode, manual_gain):
    """Measure the original input once. Keep experimental controls explicit."""
    level = luminance(image)
    gain = 1.0
    if mode == "Kapalı":
        reason = "Düzeltme kapalı. Özgün görüntü kullanıldı."
    elif mode == "Manuel" and 0.5 <= manual_gain <= 1.5:
        gain = manual_gain
        reason = "Elle seçilen çarpan uygulandı."
    elif mode == "Otomatik":
        if target is None:
            raise ValueError("Uyumlu aydınlatma kalibrasyonu yok. Kapalı veya Manuel seçin.")
        if level * 100 < 85 * target:
            gain = min(1.5, target / max(level, 1))
            reason = "Referansın %85’inin altında. Aydınlatma uygulandı."
        elif level * 100 > 115 * target:
            gain = max(2 / 3, target / level)
            reason = "Referansın %115’inin üzerinde. Karartma uygulandı."
        else:
            reason = "Referansın %85–115 aralığında. Değişiklik gerekmedi."
    else:
        raise ValueError("Geçersiz aydınlatma ayarı.")
    adjusted = image if gain == 1 else ImageEnhance.Brightness(image).enhance(gain)
    return adjusted, gain, {
        "brightness_before": round(level, 2),
        "brightness_reference": round(target, 2) if target is not None else None,
        "brightness_after": round(luminance(adjusted) if gain != 1 else level, 2),
        "lighting_reason": reason,
    }
