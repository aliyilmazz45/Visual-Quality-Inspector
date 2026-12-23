"""Real desktop path, fixed validation samples. Warm inference excludes Tk rendering."""
from pathlib import Path
import sys
from time import perf_counter
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_desktop import BASELINE, REFERENCE, MODELS, ResearchDesktop as Desktop, LocalModels, tk, torch


def main():
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = LocalModels()
    assert len(models.available["fast"][REFERENCE]) == 15
    root = tk.Tk()
    root.withdraw()
    app = Desktop(root, models)
    samples = {k: [] for k in ("fast", "single", "compare")}

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    try:
        app.mode.set("fast")
        app.update_controls()
        for cat, rule in models.routes.items():
            path = models.sample("fast", REFERENCE, cat)
            kind = rule["kind"]
            run = BASELINE if kind == "patchcore" else REFERENCE
            baseline = models.inspect(path, "compare", REFERENCE, None, device, "", None)
            assert baseline[2][0][0]["category"] == models.labels[cat]
            expected = next(r for r in baseline[2] if r[0]["model"] == MODELS[kind])
            modes = list(samples)
            for i in range(3):
                for key in modes[i:] + modes[:i]:
                    mode, version = (kind, run) if key == "single" else (key, REFERENCE)
                    sync()
                    start = perf_counter()
                    item = models.inspect(path, mode, version, None, device, "", None)
                    sync()
                    samples[key].append((perf_counter()-start)*1000)
                    if key == "fast":
                        assert len(item[2]) == 1
                        actual = item[2][0]
                        for field in ("model", "run_id", "classifier_run_id", "category", "decision", "threshold"):
                            assert actual[0][field] == expected[0][field]
                        assert abs(actual[0]["anomaly_score"]-expected[0]["anomaly_score"]) < 1e-5
                        for a,b in [(actual[2],expected[2]),(actual[3][1],expected[3][1])]:
                            assert a.tobytes() == b.tobytes()
                        app.results = [(path, *item)]
            app.result_picker.configure(values=[cat])
            app.result_picker.current(0)
            app.show_result()
            root.update()
            assert app.fast_view.get() == ("Odaklı" if rule["mask"] == "focus" else "Standart")
            app.fast_view.set("Birlikte")
            app.show_result(keep_view=True)
            assert app.fast_view.get() == "Birlikte" and app.mask_view.get() == "Birlikte"
            print(cat, kind, flush=True)
    finally:
        app.close()
    summary = {k: np.percentile(v, [50,95]).tolist() for k,v in samples.items()}
    print(device, summary)
    (ROOT/"results/fast-latency.json").write_text(json.dumps(
        dict(device=device, median_p95_ms=summary, samples=samples), indent=2), "utf8")


if __name__ == "__main__":
    main()
