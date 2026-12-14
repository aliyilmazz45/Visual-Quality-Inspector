"""Freeze category splits from TRAIN/good and verify image integrity."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from download_resources import PILOT, ROOT, digest, write_json

DATA = ROOT / "data/raw/mvtec_ad"
CONFIG = json.loads((ROOT / "configs/experiments.json").read_text("utf-8"))
ALL = [item["id"] for item in json.loads((ROOT / "configs/categories.json").read_text("utf-8"))["categories"]]


def image_identity(path):
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image = image.convert("RGB")
        prefix = f"{image.width}x{image.height}:".encode()
        return hashlib.sha256(prefix + image.tobytes()).hexdigest()


def images(directory):
    return sorted(directory.glob("*.png"))


def prepare(categories, output):
    previous = {}
    rows = []
    inventory = {}
    for category in categories:
        groups = {}
        paths = images(DATA / category / "train/good")
        if len(paths) < 5:
            raise ValueError(f"Missing or incomplete normal TRAIN: {category}")
        for path in paths:
            identity = image_identity(path)
            other = previous.setdefault(identity, category)
            if other != category:
                raise ValueError(f"Contradictory category labels for identical pixels: {other}, {category}")
            groups.setdefault(identity, []).append(path)
        sorted_ids = sorted(groups, key=lambda identity: hashlib.sha256(
            f'{CONFIG["seed"]}:{category}:{identity}'.encode()).digest())
        validation_count = max(1, round(len(groups) * CONFIG["validation_fraction"]))
        if validation_count >= len(groups):
            raise ValueError(f"Insufficient unique normal images: {category}")
        parts = Counter()
        for index, identity in enumerate(sorted_ids):
            part = "val" if index < validation_count else "train"
            # One representative per decoded pixel identity.
            path = groups[identity][0]
            rows.append(dict(category=category, part=part, path=path.relative_to(DATA).as_posix(),
                             pixels_sha256=identity, file_sha256=digest(path)))
            parts.update([part])
        inventory[category] = dict(original_train=len(paths), repeated_pixels=len(paths)-len(groups),
                                   fit=parts["train"], normal_validation=parts["val"])
    write_json(output, dict(seed=CONFIG["seed"], validation_fraction=CONFIG["validation_fraction"],
                            categories=categories, inventory=inventory, rows=rows))
    print(json.dumps(inventory, indent=2), flush=True)
    print(f"split_sha256={digest(output)}", flush=True)


def load_split(path):
    split = json.loads(path.read_text("utf-8"))
    if (len(split["categories"]) != len(set(split["categories"]))
            or not set(split["categories"]) <= set(ALL)):
        raise ValueError("Invalid split categories")
    data_root = DATA.resolve()
    seen = set()
    for row in split["rows"]:
        relative = Path(row["path"])
        candidate = DATA / relative
        if (row["category"] not in split["categories"]
                or relative.parent != Path(row["category"], "train", "good")
                or candidate.resolve().parent != data_root / relative.parent
                or row["part"] not in {"train", "val"}
                or row["pixels_sha256"] in seen
                or digest(candidate) != row["file_sha256"]):
            raise ValueError(f"Invalid, modified or overlapping split row: {row}")
        seen.add(row["pixels_sha256"])
    return split


def test_cases(category):
    root = DATA / category
    cases = []
    used_masks = set()
    for path in sorted((root / "test").glob("*/*.png")):
        defect = path.parent.name
        mask = None if defect == "good" else root / "ground_truth" / defect / f"{path.stem}_mask.png"
        if mask is not None:
            if not mask.is_file():
                raise ValueError(f"Missing ground truth: {mask}")
            with Image.open(path) as image, Image.open(mask) as annotation:
                if image.size != annotation.size:
                    raise ValueError(f"Ground truth resolution differs: {mask}")
                annotation.verify()
            used_masks.add(mask)
        cases.append((path, mask))
    if used_masks != set((root / "ground_truth").glob("*/*.png")):
        raise ValueError(f"Unmatched ground truth masks: {category}")
    if not cases or len(used_masks) in (0, len(cases)):
        raise ValueError(f"Expected normal and defective test images: {category}")
    return cases


def audit_test(split_file, report_path):
    split = load_split(split_file)
    fit_ids = {row["pixels_sha256"]: row["path"] for row in split["rows"]}
    counts = {}
    overlaps = []
    repeated = []
    seen = {}
    cases = {}
    for category in split["categories"]:
        cases[category] = test_cases(category)
        count = Counter()
        for path, mask in cases[category]:
            identity = image_identity(path)
            name = path.relative_to(DATA).as_posix()
            if identity in fit_ids:
                overlaps.append([fit_ids[identity], name])
            if identity in seen:
                repeated.append([seen[identity], name])
            seen.setdefault(identity, name)
            count.update(["defect_and_mask" if mask else "normal"])
        counts[category] = dict(count)
        print(f"{category}: {dict(count)}", flush=True)
    write_json(report_path, dict(split_sha256=digest(split_file), counts=counts,
                                 repeated_test_pixels=repeated, fit_test_overlap=overlaps))
    if overlaps:
        raise ValueError(f"Exact TRAIN/TEST overlap. See {report_path}")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=["pilot", "all"], required=True)
    parser.add_argument("--audit-test", action="store_true")
    args = parser.parse_args()
    path = ROOT / f"data/splits/{args.scope}.json"
    if args.audit_test:
        audit_test(path, ROOT / f"results/{args.scope}-integrity.json")
    else:
        prepare(PILOT if args.scope == "pilot" else ALL, path)
