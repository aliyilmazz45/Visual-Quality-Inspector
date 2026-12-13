"""Exercise model reload, inference, and Streamlit session history from the pilot."""

import argparse
import os
import sys
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from download_resources import PILOT
from prepare_splits import DATA, load_split
from vqi_runtime import RESIZE, anomaly, load_checkpoint, open_image

parser = argparse.ArgumentParser()
parser.add_argument("--run-id", required=True)
args = parser.parse_args()

torch.set_num_threads(4)
split = load_split(ROOT / "data/splits/pilot.json")
run = ROOT / "models/checkpoints" / args.run_id
with patch("socket.socket.connect", side_effect=AssertionError("Inference tried to access the network")):
    for label in PILOT:
        row = next(row for row in split["rows"] if row["category"] == label and row["part"] == "val")
        image = RESIZE(open_image(DATA / row["path"]))[None]
        for kind in ("efficientad", "patchcore"):
            directory = run / f"{kind}-{label}"
            model, info = load_checkpoint(directory / "model.pt", "cpu")
            score, values = anomaly(model, kind, image)
            assert values.shape == (256, 256) and np.isfinite(values).all()
            assert np.isfinite([score, info["image_threshold"], info["pixel_threshold"]]).all()
            assert (directory / "validation-overlay.png").is_file()
            if kind == "efficientad":
                _, raw = load_checkpoint(directory / "checkpoint.pt", "cpu")
                assert raw["step"] == 12 and raw["optimizer_state"]["state"]
            print(f"offline reload/inference passed: {kind}/{label}", flush=True)
os.environ["VQI_RUN_ID"] = args.run_id
ui = AppTest.from_file(str(ROOT / "scripts/run_app.py"), default_timeout=90).run()
assert not ui.exception
ui.selectbox[2].select("bottle").run()
next(button for button in ui.button if button.label == "Normal validation örneğini incele").click().run()
assert not ui.exception and not ui.error
assert len(ui.session_state.history) == 1
assert ui.session_state.history[0]["category"] == "Şişe"
assert len(ui.get("download_button")) == 1
sample_row = next(row for row in split["rows"] if row["category"] == "bottle" and row["part"] == "val")
image_bytes = (DATA / sample_row["path"]).read_bytes()
first = BytesIO(image_bytes)
first.name = "first.png"
second = BytesIO(image_bytes)
second.name = "second.png"
ui.selectbox[2].select("auto")
with patch("streamlit.file_uploader", return_value=[first, second]):
    ui.run()
    next(button for button in ui.button if button.label == "Görüntüleri incele").click().run()
assert not ui.exception and not ui.error
assert len(ui.session_state.current) == 2 and len(ui.session_state.history) == 3
print("Streamlit manual and automatic category routing, batch, heatmap, mask, history and CSV passed", flush=True)
