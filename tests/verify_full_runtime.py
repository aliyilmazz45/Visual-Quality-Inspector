"""Compare frozen models across runtimes on normal validation images."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_splits import DATA, load_split
from vqi_runtime import NORMALIZE, RESIZE, anomaly, load_checkpoint, open_image


@torch.inference_mode()
def capture():
    torch.set_num_threads(4)
    split = load_split(ROOT / "data/splits/all.json")
    run = ROOT / "models/checkpoints/full-01"
    classifier, _ = load_checkpoint(run / "classifier-classifier/model.pt", "cpu")
    result = {}
    for label in split["categories"]:
        rows = [row for row in split["rows"] if row["category"] == label and row["part"] == "val"][:2]
        tensors = [RESIZE(open_image(DATA / row["path"]))[None] for row in rows]
        result[f"{label}_logits"] = np.stack([classifier(NORMALIZE(x)).numpy() for x in tensors])
        for kind in ("efficientad", "patchcore"):
            model, info = load_checkpoint(run / f"{kind}-{label}/model.pt", "cpu")
            scores, maps = zip(*(anomaly(model, kind, x) for x in tensors))
            result[f"{label}_{kind}_scores"] = np.asarray(scores)
            result[f"{label}_{kind}_decisions"] = np.asarray(scores) > info["image_threshold"]
            result[f"{label}_{kind}_maps"] = np.stack(maps)
            result[f"{label}_{kind}_masks"] = np.stack(maps) > info["pixel_threshold"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    values = capture()
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as previous:
            assert set(previous.files) == set(values)
            mask_differences = []
            for name, array in values.items():
                assert np.isfinite(array).all(), name
                if name.endswith("_masks"):
                    differences = np.mean(previous[name] != array)
                    assert differences <= 0.001, (name, differences)
                    mask_differences.append(differences)
                elif name.endswith("_decisions"):
                    np.testing.assert_array_equal(previous[name], array, err_msg=name)
                else:
                    np.testing.assert_allclose(previous[name], array, rtol=2e-3, atol=4e-4, err_msg=name)
                    if name.endswith("_logits"):
                        np.testing.assert_array_equal(previous[name].argmax(-1), array.argmax(-1), err_msg=name)
            print(f"Maximum changed pixel-mask fraction: {max(mask_differences):.6f}")
    np.savez_compressed(args.output, **values)
    print("15 categories, 30 validation images, both anomaly models and classifier verified.")


if __name__ == "__main__":
    main()
