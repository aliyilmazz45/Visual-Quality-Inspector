"""Verify the opt-in PatchCore lighting correction in the full demo."""

import io
import os
import sys
from pathlib import Path
from unittest.mock import patch

from PIL import ImageEnhance
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_splits import DATA, load_split
from vqi_runtime import open_image

os.environ["VQI_RUN_ID"] = "full-01"
app = AppTest.from_file(str(ROOT / "scripts/run_app.py"), default_timeout=90).run()
def lighting_options():
    return [widget for widget in app.checkbox if widget.label == "Aydınlatma düzeltmesi (deneysel)"]


def category_picker():
    return next(widget for widget in app.selectbox if widget.label == "Kategori")


assert not app.exception and not lighting_options()
app.radio[0].set_value("patchcore").run()
category_picker().select("bottle").run()
assert len(lighting_options()) == 1 and not lighting_options()[0].value
split = load_split(ROOT / "data/splits/all.json")
row = next(row for row in split["rows"] if row["category"] == "bottle" and row["part"] == "val")
out = io.BytesIO()
ImageEnhance.Brightness(open_image(DATA / row["path"])).enhance(0.5).save(out, format="PNG")


def inspect():
    sample = io.BytesIO(out.getvalue())
    sample.name = "dim-sample.png"
    with patch("streamlit.file_uploader", return_value=[sample]):
        app.run()
        next(button for button in app.button if button.label == "Görüntüleri incele").click().run()
    assert not app.exception and not app.error
    assert len(app.get("download_button")) == 1
    return app.session_state.history[-1]


assert inspect()["exposure_gain"] == 1.0
lighting_options()[0].check().run()
assert 1 < inspect()["exposure_gain"] <= 1.5
category_picker().select("auto").run()
assert not lighting_options()
print("Manual PatchCore lighting correction is opt-in, bounded and recorded in CSV history.")
