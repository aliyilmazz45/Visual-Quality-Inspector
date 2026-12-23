"""Check desktop agreement colors, change of views and region preservation."""
import sys
from pathlib import Path
import numpy as np
from PIL import ImageTk
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mask_agreement import agreement, agreement_image, COLORS
from run_desktop import ResearchDesktop as Desktop, LocalModels, REFERENCE, DEMO, tk, torch


def main():
    first = [[False, True], [False, True]]
    second = [[False, False], [True, True]]
    assert agreement(first, second).tolist() == [[0, 1], [2, 3]]
    assert np.array_equal(np.asarray(agreement_image(first, second)).reshape(-1, 3), COLORS)
    torch.set_num_threads(4)
    root = tk.Tk()
    models = LocalModels()
    app = Desktop(root, models)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        entry = models.inspect(DEMO, "compare", REFERENCE, None, device, "", None)
        app.results = [(DEMO, *entry)]
        app.result_picker.configure(values=["demo"])
        app.result_picker.current(0)
        original = [x[0].copy() for x in entry[2]]
        assert app.mask_view.get() == "Birlikte"
        views = {}
        for view in ("Birlikte", "Standart", "Odaklı"):
            app.mask_view.set(view)
            app.show_result()
            root.update()
            assert len(app.photos) == 7
            assert original == [x[0] for x in entry[2]]
            views[view] = [np.array(ImageTk.getimage(p))[:,:,:3] for p in app.photos]
        both, base, focus = views.values()
        assert np.array_equal(both[1], base[1]) and np.array_equal(both[1], focus[1])
        for index in (4, 6):
            assert np.array_equal(both[index] > 0, base[index] > 0)
            assert np.array_equal(both[index] == 255, focus[index] > 0)
        assert np.array_equal(both[1], np.asarray(agreement_image(base[4][:,:,0],base[6][:,:,0])))
        assert all(r["ensemble_or"] == "Kusurlu" and r["review"] == "Evet" for r in original)
        for name, op in [("Birleşim", np.logical_or), ("Kesişim", np.logical_and)]:
            app.region_view.set(name)
            app.show_result()
            root.update()
            actual = np.asarray(ImageTk.getimage(app.photos[1]))[:,:,0]
            assert np.array_equal(actual > 0, op(base[4][:,:,0],base[6][:,:,0]))
            assert original == [x[0] for x in entry[2]]
        app.region_view.set("Katmanlı")
        app.show_result()
        root.update()
        colored = np.asarray(ImageTk.getimage(app.photos[1]))[:,:,:3]
        union = np.logical_or(base[4][:,:,0],base[6][:,:,0])
        common = np.logical_and(base[4][:,:,0],base[6][:,:,0])
        focused = np.logical_or(focus[4][:,:,0],focus[6][:,:,0])
        assert np.array_equal(colored.any(axis=2),union)
        assert np.array_equal(colored[:,:,1] == 30,common)
        assert np.array_equal(colored[:,:,1] == 126,focused & ~common)
        assert original == [x[0] for x in entry[2]]
        print("PASS", device, [r["anomaly_score"] for r in original])
    finally:
        app.close()


if __name__ == "__main__":
    main()
