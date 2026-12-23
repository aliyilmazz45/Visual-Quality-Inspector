"""Local desktop smoke test requiring full checkpoints and demo images."""
import csv
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_desktop import ResearchDesktop as Desktop, LocalModels, ROOT, REFERENCE, BASELINE, tk, torch
from lighting import desktop_exposure
from vqi_runtime import overlay
from PIL import Image
import numpy as np


def check_boundaries():
    for level in (0, 84, 85, 100, 115, 116, 150, 255):
        image = Image.new("RGB", (64, 64), (level,) * 3)
        result, gain, stats = desktop_exposure(image, 100, "Otomatik", 1)
        assert 2 / 3 <= gain <= 1.5
        if level < 85:
            assert gain > 1
        elif level > 115:
            assert gain < 1 and stats["brightness_after"] < level
        else:
            assert gain == 1 and result is image
    base = Image.new("RGB", (30, 10), "gray")
    heat = overlay(base, np.array([[0.2, 1.0, 1.4]]), 1.0)
    assert np.array_equal(np.array(heat)[:, :20], np.array(base)[:, :20])
    assert heat.getpixel((25, 5)) != base.getpixel((25, 5))


def main():
    check_boundaries()
    torch.set_num_threads(4)
    models = LocalModels()
    root = tk.Tk()
    app = Desktop(root, models)
    app.device.set(os.environ.get("VQI_TEST_DEVICE","cpu"))
    root.geometry("1100x620")
    samples = ROOT / "deliverables/Ornek-Goruntuler/Normal"
    dark = samples / "isik_grid_dusuk_isik_01.png"
    control = samples / "isik_tile_kontrol_02.png"
    assert dark.exists() and control.exists()
    assert app.light.get() == "Kapalı"
    for mode, run in [("compare", REFERENCE), ("efficientad", REFERENCE),
                      ("efficientad", BASELINE), ("patchcore", BASELINE)]:
        assert all(models.illumination(mode, run, key) for key in models.labels)
    assert models.illumination("efficientad", "pilot-smoke-01", "bottle") is None

    def inspect(mode, light, paths):
        app.mode.set(mode)
        app.update_controls()
        assert light in app.light_picker["values"]
        app.light_picker.set(light)
        app.light_picker.event_generate("<<ComboboxSelected>>")
        root.update()
        assert app.light_picker.winfo_viewable()
        assert bool(app.gain_picker.winfo_viewable()) == (light == "Manuel")
        assert app.light_picker.winfo_height() >= 20
        before = len(app.history)
        app.submit(paths, None)
        deadline = time.monotonic() + 120
        while app.busy:
            root.update()
            assert time.monotonic() < deadline
            time.sleep(.02)
        root.update()
        rows = app.history[before:]
        for row in rows:
            print(row["category"], row["model"], row["lighting_mode"], row["exposure_gain"],
                  row["anomaly_score"], row["decision"])
            assert row["lighting_mode"] == light
        assert len(rows) == len(paths) * (2 if mode == "compare" else 1)
        return rows

    try:
        with patch("run_desktop.messagebox.showwarning", side_effect=AssertionError):
            off = inspect("patchcore", "Kapalı", [dark])[0]
            a, b, c, d = inspect("compare", "Otomatik", [dark, control])
            assert a["exposure_gain"] == b["exposure_gain"] > 1
            assert c["exposure_gain"] == d["exposure_gain"] == 1
            assert off["category_score_uncalibrated"] == b["category_score_uncalibrated"]
            assert off["exposure_gain"] == 1 and off["anomaly_score"] > b["anomaly_score"]
            assert app.results[0][-1] is not None and app.results[1][-1] is None
            history_before = list(app.history)
            for entry in app.results:
                for _, _, standard, focused in entry[3]:
                    assert focused is not None
                    assert np.all(np.array(focused[1]) <= np.array(standard))
            assert app.mask_view.get() == "Birlikte"
            for view in ("Odaklı", "Standart", "Birlikte"):
                app.mask_view.set(view)
                app.show_result()
                root.update()
                assert app.history == history_before
            app.result_picker.current(1)
            app.show_result()
            app.gain.set("1,20×")
            manual = inspect("efficientad", "Manuel", [dark])[0]
            assert manual["exposure_gain"] == 1.2
            assert manual["category_score_uncalibrated"] == a["category_score_uncalibrated"]
            app.category.set(models.labels["grid"])
            fixed = inspect("patchcore", "Otomatik", [dark])[0]
            assert abs(fixed["anomaly_score"] - b["anomaly_score"]) < .0001
            dest = ROOT / "logs/desktop-lighting-check.csv"
            dest.parent.mkdir(exist_ok=True)
            with patch("run_desktop.filedialog.asksaveasfilename", return_value=str(dest)):
                app.save_csv()
            with dest.open(encoding="utf-8-sig") as f:
                saved = list(csv.DictReader(f))
            assert len(saved) == 7 and saved[1]["lighting_mode"] == "Otomatik"
            assert saved[1]["lighting_reason"] and float(saved[1]["brightness_after"]) > float(saved[1]["brightness_before"])
            assert saved[1]["brightness_reference"] == saved[2]["brightness_reference"]
            assert saved[1]["scope"] in ("Kontrol önerilir","Uyarı yok")
            assert saved[-1]["scope"] == "Ölçülmedi" and "quality" in saved[0]
            print("PASS")
    finally:
        app.close()


if __name__ == "__main__":
    main()
