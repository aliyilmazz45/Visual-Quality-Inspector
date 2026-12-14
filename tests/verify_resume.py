"""Verify interrupted EfficientAD training against an uninterrupted run."""

import argparse
import io
import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train
from prepare_splits import CONFIG, load_split
from vqi_runtime import new_model


class Interrupted(Exception):
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    split = load_split(ROOT / "data/splits/pilot.json")
    rows = [row for row in split["rows"] if row["category"] == "bottle" and row["part"] == "train"][:2]
    dataset = train.NormalImages(rows, ["bottle"])
    config = {**CONFIG["smoke"], "efficientad_steps": 2}

    def fresh():
        torch.manual_seed(CONFIG["seed"])
        return new_model("efficientad").to(device)

    def ignore(*_args, **_kwargs):
        pass

    snapshot = io.BytesIO()

    def interrupt(model, step, **state):
        torch.save(dict(state, state=model.state_dict(), step=step), snapshot)
        raise Interrupted()

    with torch.backends.cudnn.flags(deterministic=True, benchmark=False):
        expected = fresh()
        assert train.efficientad(expected, dataset, config, device, ignore) == 2
        with patch.object(train, "CHECKPOINT_INTERVAL", 1):
            try:
                train.efficientad(fresh(), dataset, config, device, interrupt)
            except Interrupted:
                pass
        snapshot.seek(0)
        source = torch.load(snapshot, map_location="cpu", weights_only=True)
        assert source["step"] == 1
        resumed = fresh()
        assert train.efficientad(resumed, dataset, config, device, ignore, source=source) == 2
    tolerance = {"atol": 0, "rtol": 0} if device.type == "cpu" else {"atol": 1e-6, "rtol": 1e-5}
    resumed_state = resumed.state_dict()
    difference = max((value - resumed_state[key]).abs().max().item()
                     for key, value in expected.state_dict().items())
    print(f"{device}: maximum absolute difference from uninterrupted state = {difference:.9g}")
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(value, resumed_state[key], **tolerance, msg=key)
    print(f"{device}: resumed EfficientAD state passed the comparison.")


if __name__ == "__main__":
    main()
