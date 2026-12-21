"""Shared local inference and image transforms."""

import numpy as np
import torch
from PIL import Image
from anomalib.models.image.efficient_ad.torch_model import EfficientAdModel
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from torchvision.models import resnet18
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

RESIZE = Compose([Resize((256, 256)), ToTensor()])
NORMALIZE = Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def open_image(source):
    with Image.open(source) as image:
        return image.convert("RGB")


def open_upload(source):
    # Restrict user-supplied images before decoding their pixel buffer.
    try:
        with Image.open(source, formats=["PNG", "JPEG"]) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Tek kareli PNG veya JPEG yükleyin.")
            if image.width * image.height > 8_000_000:
                raise ValueError("Görüntü en fazla 8 megapiksel olabilir.")
            if min(image.size) < 16:
                raise ValueError("Görüntünün iki kenarı da en az 16 piksel olmalı.")
            return image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Dosya geçerli bir PNG veya JPEG olarak açılamadı.") from exc


def new_model(kind, n_classes=0):
    if kind == "efficientad":
        return EfficientAdModel()
    if kind == "patchcore":
        return PatchcoreModel(layers=["layer2", "layer3"], backbone="resnet18",
                              pre_trained=False, num_neighbors=1)
    if kind == "classifier":
        return resnet18(num_classes=n_classes)
    raise ValueError(f"Unknown model: {kind}")


def load_checkpoint(path, device):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    model = new_model(artifact["kind"], len(artifact["categories"]))
    model.load_state_dict(artifact["state"])
    model = model.to(device).eval()
    return model, artifact


@torch.inference_mode()
def anomaly(model, kind, tensor):
    image = NORMALIZE(tensor) if kind == "patchcore" else tensor
    result = model(image)
    return float(result.pred_score.flatten()[0]), result.anomaly_map.squeeze().cpu().numpy()


def overlay(image, values, threshold):
    """Keep the input visible outside the same strict cutoff as the binary mask."""
    excess = np.clip((values - threshold) / max(abs(threshold), 1e-10), 0, 1)
    heat = np.stack([np.ones_like(excess), excess, np.zeros_like(excess)], axis=-1)
    layer = Image.fromarray(np.uint8(heat * 255)).resize(image.size, Image.Resampling.BILINEAR)
    opacity = np.where(values > threshold, 110 + 80 * excess, 0)
    alpha = Image.fromarray(np.uint8(opacity)).resize(image.size, Image.Resampling.NEAREST)
    return Image.composite(layer, image.convert("RGB"), alpha)
