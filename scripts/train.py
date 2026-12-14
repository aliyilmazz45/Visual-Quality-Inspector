"""Train without importing or reading the official test split."""

import argparse
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from torchvision.transforms import CenterCrop, Compose, RandomGrayscale, Resize, ToTensor

from download_resources import PILOT, ROOT, digest, write_json
from prepare_splits import CONFIG, DATA, load_split
from vqi_runtime import NORMALIZE, RESIZE, anomaly, load_checkpoint, new_model, open_image, overlay

CHECKPOINT_INTERVAL = 250


class NormalImages(Dataset):
    def __init__(self, rows, categories):
        self.rows = rows
        self.categories = categories

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return RESIZE(open_image(DATA / row["path"])), self.categories.index(row["category"])


def state_save(target, artifact):
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".part")
    torch.save(artifact, temp)
    temp.replace(target)


def now():
    return datetime.now(timezone.utc).isoformat()


def read_weights(filename):
    return torch.load(ROOT / "models/pretrained" / filename,
                      map_location="cpu", weights_only=True)


@torch.no_grad()
def teacher_stats(model, loader, device):
    total = square = count = 0
    for images, _ in loader:
        features = model.teacher(images.to(device)).double()
        axes = (0, 2, 3)
        total += features.sum(dim=axes, keepdim=True)
        square += features.square().sum(dim=axes, keepdim=True)
        count += features.shape[0] * features.shape[2] * features.shape[3]
    mean = total / count
    std = (square / count - mean.square()).clamp_min(1e-10).sqrt()
    model.mean_std["mean"].copy_(mean)
    model.mean_std["std"].copy_(std)


def efficientad(model, train, config, device, save, source=None):
    model.teacher.requires_grad_(False)
    if source is None:
        teacher = "efficientad_pretrained_weights/pretrained_teacher_small.pth"
        model.teacher.load_state_dict(read_weights(teacher))
        teacher_stats(model, DataLoader(train, batch_size=4), device)
    transform = Compose([Resize((512, 512)), RandomGrayscale(p=0.3), CenterCrop(256), ToTensor()])
    auxiliary_name = config["auxiliary"]
    auxiliary = ImageFolder(ROOT / "data/auxiliary" / auxiliary_name / "train", transform=transform)
    auxiliary_index = hashlib.sha256("\n".join(
        Path(path).relative_to(auxiliary.root).as_posix() for path, _ in auxiliary.samples
    ).encode()).hexdigest()
    manifest = ROOT / "data/manifests" / (
        "resource-imagenette320.json" if auxiliary_name == "imagenette2-320" else "resource-imagenette.json")
    auxiliary_sha = json.loads(manifest.read_text("utf-8")).get("sha256") if manifest.is_file() else None
    rng = random.Random(CONFIG["seed"])
    sample_order = list(range(len(train)))
    optimizer = torch.optim.Adam([*model.student.parameters(), *model.ae.parameters()],
                                 lr=1e-4, weight_decay=1e-5)
    steps = config["efficientad_steps"]
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, max(1, int(steps * 0.95)), gamma=0.1)
    model.train()
    model.teacher.eval()
    start = 1
    if source is not None:
        if (source["auxiliary_index"] != auxiliary_index or
                source["auxiliary_sha256"] != auxiliary_sha):
            raise ValueError("Auxiliary dataset identity changed since the checkpoint.")
        model.load_state_dict(source["state"])
        optimizer.load_state_dict(source["optimizer_state"])
        scheduler.load_state_dict(source["scheduler_state"])
        rng.setstate(source["python_rng"])
        sample_order = source["sample_order"]
        torch.set_rng_state(source["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(source["cuda_rng"], device)
        start = source["step"] + 1
    for step in range(start, steps + 1):
        offset = (step - 1) % len(train)
        if offset == 0:
            rng.shuffle(sample_order)
        image = train[sample_order[offset]][0][None].to(device)
        penalty = auxiliary[rng.randrange(len(auxiliary))][0][None].to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = sum(model(image, penalty))
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {step}")
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 10 == 0 or step == steps:
            print(f"step={step}/{steps} loss={loss.item():.6f}", flush=True)
        if step % CHECKPOINT_INTERVAL == 0 or step == steps:
            save(model, step, optimizer_state=optimizer.state_dict(), scheduler_state=scheduler.state_dict(),
                 python_rng=rng.getstate(), sample_order=list(sample_order), torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                 auxiliary_index=auxiliary_index, auxiliary_sha256=auxiliary_sha)
    return steps


def classifier(model, train, config, device, save):
    weights = read_weights("resnet18-f37072fd.pth")
    model.load_state_dict({key: value for key, value in weights.items() if not key.startswith("fc.")},
                          strict=False)
    # Transfer the ImageNet backbone and train the replacement classification head.
    model.requires_grad_(False)
    model.fc.requires_grad_(True)
    model.eval()
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3)
    step = 0
    for epoch in range(config["classifier_epochs"]):
        for images, labels in DataLoader(train, batch_size=8, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            logits = model(NORMALIZE(images.to(device)))
            loss = torch.nn.functional.cross_entropy(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            step += 1
        print(f"epoch={epoch + 1} step={step} last_batch_loss={loss.item():.6f}", flush=True)
        save(model, step, optimizer_state=optimizer.state_dict())
    return step


@torch.inference_mode()
def patchcore(model, train, config, device, save):
    weights = read_weights("resnet18-f37072fd.pth")
    extractor = model.feature_extractor.feature_extractor
    missing, _ = extractor.load_state_dict(weights, strict=False)
    if missing:
        raise RuntimeError(f"Missing PatchCore backbone parameters: {missing}")
    model.train()
    model.feature_extractor.eval()
    limit = config["patchcore_images"]
    indices = range(len(train)) if limit is None else range(min(limit, len(train)))
    features = []
    for index in indices:
        batch = NORMALIZE(train[index][0][None].to(device))
        features.append(model(batch)[::4].cpu())
    embeddings = torch.cat(features)
    max_candidates = config["patchcore_max_candidates"]
    if len(embeddings) > max_candidates:
        indices_sample = torch.randperm(len(embeddings))[:max_candidates]
        embeddings = embeddings[indices_sample]
    model.subsample_embedding(sampling_ratio=0.025, embeddings=embeddings)
    print(f"patchcore images={len(indices)} memory_vectors={len(model.memory_bank)}", flush=True)
    save(model, 0)
    return 0


@torch.inference_mode()
def calibrate(model, kind, validation, device):
    if kind == "classifier":
        hit = sum(int(model(NORMALIZE(image[None].to(device))).argmax().item() == label)
                  for image, label in validation)
        return {"normal_validation_accuracy": hit / len(validation)}
    if kind == "efficientad":
        values = [model.get_maps(image[None].to(device)) for image, _ in validation]
        for suffix, maps in zip(("st", "ae"), zip(*values)):
            sample = torch.cat([value[0, 0, ::4, ::4].flatten() for value in maps])
            lower, upper = torch.quantile(sample, torch.tensor([0.90, 0.995], device=device))
            model.quantiles[f"qa_{suffix}"].copy_(lower)
            model.quantiles[f"qb_{suffix}"].copy_(torch.maximum(upper, lower + 1e-6))
    outputs = [anomaly(model, kind, image[None].to(device)) for image, _ in validation]
    scores, maps = zip(*outputs)
    pixels = np.concatenate([values[::4, ::4].ravel() for values in maps])
    if not np.isfinite(scores).all() or not np.isfinite(pixels).all():
        raise ValueError("Validation produced nonfinite values")
    return {"image_threshold": float(np.quantile(scores, CONFIG["image_quantile"])),
            "pixel_threshold": float(np.quantile(pixels, CONFIG["pixel_quantile"])),
            "normal_validation_count": len(outputs)}


def fit(kind, profile, category, split, split_hash, device, run_root, resume=None):
    categories = split["categories"] if kind == "classifier" else [category]
    if not set(categories) <= set(split["categories"]):
        raise ValueError(f"Missing training split for {categories}")
    rows = [row for row in split["rows"] if row["category"] in categories]
    config = CONFIG[profile]
    fit_rows = [row for row in rows if row["part"] == "train"]
    if kind == "classifier" and config["classifier_per_class"] is not None:
        fit_rows = [row for label in categories for row in
                    [item for item in fit_rows if item["category"] == label][:config["classifier_per_class"]]]
    train = NormalImages(fit_rows, categories)
    validation = NormalImages([row for row in rows if row["part"] == "val"], categories)
    if not len(train) or not len(validation):
        raise ValueError("Both normal training and validation partitions must be populated")
    source = None
    if resume is not None:
        source = torch.load(resume, map_location="cpu", weights_only=True)
        fields = {"kind": kind, "profile": profile, "split_sha256": split_hash, "categories": categories,
                  "config": config, "seed": CONFIG["seed"], "device": str(device),
                  "torch": str(torch.__version__)}
        required = {"state", "optimizer_state", "scheduler_state", "python_rng",
                    "sample_order", "torch_rng", "cuda_rng", "auxiliary_index", "auxiliary_sha256"}
        if (any(source.get(key) != value for key, value in fields.items())
                or not required <= source.keys() or not 0 < source.get("step", 0) < config["efficientad_steps"]
                or sorted(source["sample_order"]) != list(range(len(train)))
                or (device.type == "cuda" and source["cuda_rng"] is None)):
            raise ValueError("Checkpoint cannot resume this EfficientAD stage.")
    torch.manual_seed(CONFIG["seed"])
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = new_model(kind, len(categories)).to(device)
    run_name = f"{kind}-{category or 'classifier'}"
    run = run_root / run_name
    run.mkdir(parents=True, exist_ok=False)
    checkpoint = run / "checkpoint.pt"
    report = run / "run.json"
    metadata = dict(kind=kind, categories=categories, profile=profile, seed=CONFIG["seed"],
                    split_sha256=split_hash, config=config, torch=str(torch.__version__),
                    fit_images=len(train), validation_images=len(validation),
                    pid=os.getpid(), device=str(device), started_at=now(), status="running")
    if source is not None:
        metadata.update(resumed_from_sha256=digest(resume), resumed_from_step=source["step"])
    write_json(report, metadata)
    print(f"{run} pid={os.getpid()} started={metadata['started_at']}", flush=True)

    def save(current_model, step, **training_state):
        state_save(checkpoint, dict(**metadata, state=current_model.state_dict(), step=step, **training_state))
        print(f"checkpoint={checkpoint} step={step}", flush=True)

    try:
        trainer = {"efficientad": efficientad, "classifier": classifier, "patchcore": patchcore}[kind]
        if kind == "efficientad":
            with torch.backends.cudnn.flags(deterministic=True, benchmark=False):
                step = trainer(model, train, config, device, save, source=source)
        else:
            step = trainer(model, train, config, device, save)
        del model
        loaded, artifact = load_checkpoint(checkpoint, device)
        metrics = calibrate(loaded, kind, validation, device)
        if kind != "classifier":
            sample = validation.rows[0]
            image = open_image(DATA / sample["path"])
            _, values = anomaly(loaded, kind, RESIZE(image)[None].to(device))
            overlay(image, values, metrics["pixel_threshold"]).save(run / "validation-overlay.png")
        artifact.update(metrics, step=step, status="complete", completed_at=now())
        artifact["state"] = loaded.state_dict()
        for key in ("optimizer_state", "scheduler_state", "python_rng", "sample_order", "torch_rng", "cuda_rng",
                    "auxiliary_index", "auxiliary_sha256"):
            artifact.pop(key, None)
        state_save(run / "model.pt", artifact)
        metadata.update(metrics, step=step, status="complete", completed_at=artifact["completed_at"])
    except BaseException as exc:
        metadata.update(status="failed", error=repr(exc), completed_at=now())
        raise
    finally:
        write_json(report, metadata)


def completed_stage(run_root, kind, category, profile, split, split_hash):
    directory = run_root / f"{kind}-{category or 'classifier'}"
    if not directory.exists():
        return False
    manifest = directory / "run.json"
    artifact = directory / "model.pt"
    expected_categories = split["categories"] if kind == "classifier" else [category]
    state = json.loads(manifest.read_text("utf-8")) if manifest.is_file() else {}
    if (state.get("status") != "complete" or state.get("profile") != profile
            or state.get("split_sha256") != split_hash or state.get("kind") != kind
            or state.get("categories") != expected_categories or state.get("seed") != CONFIG["seed"]
            or state.get("config") != CONFIG[profile] or not artifact.is_file() or not artifact.stat().st_size):
        raise ValueError(f"Existing stage is incomplete or changed: {directory}")
    print(f"reuse completed stage: {directory.name}", flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=["pilot", "all"], required=True)
    parser.add_argument("--profile", choices=["smoke", "full", "reference-budget"], required=True)
    parser.add_argument("--models", nargs="+", choices=["classifier", "efficientad", "patchcore"],
                        default=["classifier", "efficientad", "patchcore"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reuse-completed", action="store_true",
                        help="Skip matching complete stages. Stop on an incomplete or changed stage.")
    parser.add_argument("--category")
    parser.add_argument("--resume-efficientad-from", type=Path)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("run-id must be a directory name")
    if args.profile == "reference-budget" and args.models != ["efficientad"]:
        parser.error("The reference-budget profile requires --models efficientad.")
    if args.resume_efficientad_from and (
        args.models != ["efficientad"] or not args.category or args.reuse_completed
    ):
        parser.error("Resuming requires --models efficientad, --category and a new --run-id.")
    target = ROOT / "models/checkpoints" / args.run_id
    split_file = ROOT / f"data/splits/{args.scope}.json"
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    split = load_split(split_file)
    split_hash = digest(split_file)
    if args.category is not None and (args.category not in split["categories"] or "classifier" in args.models):
        parser.error("--category requires a category in this split and only anomaly models.")
    order = sorted(split["categories"], key=lambda item: item not in PILOT)
    if args.category:
        order = [args.category]
    for model_kind in args.models:
        for item in [None] if model_kind == "classifier" else order:
            if args.reuse_completed and completed_stage(target, model_kind, item, args.profile, split, split_hash):
                continue
            fit(model_kind, args.profile, item, split, split_hash, device, target, resume=args.resume_efficientad_from)
