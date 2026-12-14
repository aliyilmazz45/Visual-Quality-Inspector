"""Exercise upload bounds and supported formats without model artifacts."""

import io
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vqi_runtime import open_upload


def sample(mode, size, kind):
    stream = io.BytesIO()
    Image.new(mode, size).save(stream, format=kind)
    stream.seek(0)
    return stream


def rejected(stream):
    try:
        open_upload(stream)
    except ValueError:
        return
    raise AssertionError("Invalid upload was accepted")


for mode, kind in [("RGB", "JPEG"), ("RGBA", "PNG"), ("L", "PNG")]:
    image = open_upload(sample(mode, (40, 32), kind))
    assert image.mode == "RGB" and image.size == (40, 32)
rejected(io.BytesIO(b"broken PNG"))
rejected(sample("RGB", (32, 32), "GIF"))
rejected(sample("L", (15, 32), "PNG"))
rejected(sample("L", (3001, 2700), "PNG"))
print("RGB JPEG and grayscale/alpha PNG accepted. Invalid, unsupported, tiny and oversized files rejected.")
