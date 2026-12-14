"""Record interpreter, package and CUDA execution evidence."""

import argparse
import importlib.metadata
import json
import platform
import shutil
import sys
from pathlib import Path

import torch
import torchvision
from anomalib.data import MVTecAD
from anomalib.models.image.efficient_ad.torch_model import EfficientAdModel
from anomalib.models.image.patchcore.torch_model import PatchcoreModel

from download_resources import ROOT, write_json

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, default=ROOT / "results/environment.json")
args = parser.parse_args()
module = MVTecAD()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
product = (torch.ones((4, 4), device=device) @ torch.ones((4, 4), device=device)).sum().item()
assert product == 64
assert torchvision.extension._has_ops(), "TorchVision native ops are unavailable"
EfficientAdModel()
PatchcoreModel(layers=["layer2", "layer3"], backbone="resnet18", pre_trained=False)
state = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
             packages={name: importlib.metadata.version(name) for name in
                       ("torch", "torchvision", "anomalib", "lightning", "timm", "streamlit",
                        "pillow", "pyarrow", "filelock", "python-dotenv", "setuptools")},
             device=str(device), cuda_runtime=torch.version.cuda,
             gpu=torch.cuda.get_device_properties(0).name if device.type == "cuda" else None,
             gpu_vram_bytes=torch.cuda.get_device_properties(0).total_memory if device.type == "cuda" else None,
             disk_free_bytes=shutil.disk_usage(ROOT).free,
             anomalib_validation_default=str(module.val_split_mode),
             anomalib_test_default=str(module.test_split_mode))
write_json(args.output, state)
print(json.dumps(state, indent=2), flush=True)
