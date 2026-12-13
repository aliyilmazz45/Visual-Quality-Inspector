"""Download public upstream artifacts and record independent integrity manifests."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MVT = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/"
PILOT = ["bottle", "capsule", "metal_nut"]
SOURCE = "https://www.mvtec.com/research-teaching/datasets/mvtec-ad"
CURL = "curl.exe" if os.name == "nt" else "curl"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
    Path(stream.name).replace(path)


def resources():
    categories = json.loads((ROOT / "configs/categories.json").read_text("utf-8"))
    entries = {
        item["id"]: (MVT + item["id"] + ".tar.xz", SOURCE, "CC BY-NC-SA 4.0",
                     None, "data/raw/mvtec_ad", item["id"])
        for item in categories["categories"]
    }
    entries.update({
        "teacher": (
            "https://github.com/open-edge-platform/anomalib/releases/download/"
            "efficientad_pretrained_weights/efficientad_pretrained_weights.zip",
            "https://github.com/open-edge-platform/anomalib/issues/3710",
            "Weight-specific redistribution terms unconfirmed",
            "c09aeaa2b33f244b3261a5efdaeae8f8284a949470a4c5a526c61275fe62684a",
            "models/pretrained", "efficientad_pretrained_weights",
        ),
        "imagenette": (
            "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz",
            "https://github.com/fastai/imagenette",
            "ImageNet subset; research/education; underlying image rights vary",
            "6cbfac238434d89fe99e651496f0812ebc7a10fa62bd42d6874042bf01de4efd",
            "data/auxiliary", "imagenette2",
        ),
        "imagenette320": (
            "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz",
            "https://github.com/fastai/imagenette",
            "ImageNet subset; research/education; underlying image rights vary",
            None, "data/auxiliary", "imagenette2-320",
        ),
        "resnet18": (
            "https://download.pytorch.org/models/resnet18-f37072fd.pth",
            "https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html",
            "TorchVision pretrained release; weight reuse subject to upstream terms",
            "f37072fd", "models/pretrained", None,
        ),
    })
    return entries


def extract(archive, destination, folder):
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        staging = Path(temp)
        budget = shutil.disk_usage(staging).free - 512 * 1024**2
        seen = set()
        if archive.suffix == ".zip":
            opened = zipfile.ZipFile(archive)
            members = ((m.filename, m.is_dir(), m.file_size, opened.open, m)
                       for m in opened.infolist() if m.filename.split("/")[0] != "__MACOSX")
        else:
            opened = tarfile.open(archive, "r|*")
            members = ((m.name, m.isdir(), m.size, opened.extractfile, m) for m in opened
                       if m.isdir() or m.isfile())
        with opened:
            for name, directory, size, open_member, member in members:
                name = name.replace("\\", "/")
                path = PurePosixPath(name)
                if (path.is_absolute() or ".." in path.parts or ":" in name
                        or not path.parts or path.parts[0] != folder):
                    raise ValueError(f"Unexpected archive path: {name}")
                target = staging.joinpath(*path.parts)
                if not target.resolve().is_relative_to(staging.resolve()):
                    raise ValueError(f"Path escaped extraction directory: {name}")
                if directory:
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if target in seen:
                    raise ValueError(f"Duplicate archive member: {name}")
                seen.add(target)
                budget -= size
                if budget < 0:
                    raise OSError("Insufficient free disk for extraction")
                target.parent.mkdir(parents=True, exist_ok=True)
                with open_member(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
        if not seen:
            raise ValueError("Empty archive")
        (staging / folder).rename(destination / folder)


def prune(keys):
    """Reclaim space from verified, extracted project archives."""
    for key in keys:
        url, _, _, _, directory, folder = resources()[key]
        if not folder:
            continue
        archive_root = ROOT / "data/downloads"
        archive = archive_root / url.rsplit("/", 1)[-1]
        manifest = ROOT / "data/manifests" / f"resource-{key}.json"
        if (not manifest.is_file() or not archive.is_file()
                or archive.resolve().parent != archive_root.resolve()
                or not (ROOT / directory / folder).is_dir()):
            continue
        record = json.loads(manifest.read_text("utf-8"))
        if record["status"] == "ready" and record["actual_size"] == archive.stat().st_size:
            archive.unlink()
            record["archive_retained"] = False
            write_json(manifest, record)
            print(f"{key} reclaimed {record['actual_size']} bytes", flush=True)


def fetch(task):
    key, (url, source, license_text, expected_hash, directory, folder), probe = task
    filename = url.rsplit("/", 1)[-1]
    destination = ROOT / directory
    archive = ROOT / "data/downloads" / filename if folder else destination / filename
    manifest = ROOT / "data/manifests" / f"resource-{key}.json"
    record = dict(resource_id=key, source_url=url, publisher_page=source, license=license_text,
                  filename=filename, expected_sha256_or_prefix=expected_hash,
                  archive=str(archive.relative_to(ROOT)), status="probing")
    try:
        if not probe and manifest.is_file() and folder and (destination / folder).is_dir():
            previous = json.loads(manifest.read_text("utf-8"))
            if (previous.get("status") == "ready" and previous.get("source_url") == url
                    and previous.get("archive_retained") is False and not archive.exists()):
                record = previous
                return
        headers = subprocess.check_output(
            [CURL, "-fsSIL",
             "--max-time", "45", url], text=True)
        response = headers.strip().split("\n\n")[-1].lower().splitlines()
        values = dict(line.split(":", 1) for line in response[1:] if ":" in line)
        expected_size = int(values["content-length"]) if "content-length" in values else None
        record.update(expected_size=expected_size, ranges=values.get("accept-ranges", "").strip())
        if probe:
            record["status"] = "available"
            return
        if expected_size is None:
            raise RuntimeError("Server did not announce the archive size")
        archive.parent.mkdir(parents=True, exist_ok=True)
        destination.mkdir(parents=True, exist_ok=True)
        part = archive.with_name(filename + ".part")
        cached_size = part.stat().st_size if part.exists() else 0
        if not archive.exists():
            if shutil.disk_usage(archive.parent).free < expected_size - cached_size + 512 * 1024**2:
                raise OSError("Insufficient free disk for download")
            command = [CURL, "-fLsS", "--retry", "2", "--connect-timeout", "20",
                       "--speed-limit", "1024", "--speed-time", "90", "-o", str(part)]
            if record["ranges"] == "bytes" and 0 < cached_size < expected_size:
                command += ["-C", "-"]
            if cached_size != expected_size:
                subprocess.run(command + [url], check=True)
        candidate = archive if archive.exists() else part
        actual_hash = digest(candidate)
        actual_size = candidate.stat().st_size
        record.update(actual_size=actual_size, sha256=actual_hash)
        if actual_size != expected_size or (expected_hash and not actual_hash.startswith(expected_hash)):
            raise ValueError(f"Size or SHA-256 mismatch for {candidate}")
        if candidate == part:
            part.replace(archive)
        record["retrieved_at"] = datetime.now(timezone.utc).isoformat()
        if folder and not (destination / folder).is_dir():
            extract(archive, destination, folder)
        record["status"] = "ready"
    except Exception as exc:
        record.update(status="error", error=str(exc))
        raise
    finally:
        if not probe or not manifest.exists():
            write_json(manifest, record)
        print(key, record["status"], record.get("actual_size", record.get("expected_size")), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("resources", nargs="+")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--prune", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    entries = resources()
    groups = {"pilot": PILOT, "models": ["teacher", "imagenette", "resnet18"],
              "all": list(entries)[:15]}
    keys = dict.fromkeys(key for arg in args.resources for key in groups.get(arg, [arg]))
    if args.prune:
        prune(keys)
        return
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(fetch, [(key, entries[key], args.probe) for key in keys]))


if __name__ == "__main__":
    main()
