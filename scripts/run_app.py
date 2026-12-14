"""Offline Streamlit interface for local, calibrated artifacts."""

import csv
import io
import json
import os
from time import perf_counter

import numpy as np
import streamlit as st
import torch
from PIL import Image

from download_resources import ROOT, digest
from lighting import correct
from vqi_runtime import NORMALIZE, RESIZE, anomaly, load_checkpoint, open_upload, overlay

MAX_BATCH = 12

st.set_page_config(page_title="Visual Quality Inspector", page_icon="🔎", layout="wide")
torch.set_num_threads(4)
st.title("Visual Quality Inspector")
st.caption("Ürün ve doku tanıma · Görsel kusur inceleme")
root = ROOT / "models/checkpoints"
run_names = sorted({path.parent.parent.name for path in root.glob("*/*/model.pt")}, reverse=True)
preferred = os.environ.get("VQI_RUN_ID")
if not run_names:
    st.info("Hazır model bulunamadı. Eğitim tamamlandıktan sonra bu sayfayı yenileyin.")
    st.stop()
model_labels = {"efficientad": "EfficientAD", "patchcore": "PatchCore"}
labels = {row["id"]: row["name_tr"] for row in json.loads(
    (ROOT / "configs/categories.json").read_text("utf-8"))["categories"]}
required_models = ["classifier-classifier", *(f"{kind}-{category}"
                   for kind in model_labels for category in labels)]
complete_run = next((name for name in run_names if all(
    (root / name / model / "model.pt").is_file() for model in required_models)), run_names[0])
default_run = preferred if preferred in run_names else complete_run
run_id = st.sidebar.selectbox("Eğitim çalışması", run_names,
                             index=run_names.index(default_run))
run = root / run_id
devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
device = st.sidebar.selectbox("Çıkarım cihazı", devices)
available = [kind for kind in model_labels if list(run.glob(f"{kind}-*/model.pt"))]
algorithm = st.sidebar.radio("Anomali modeli", available or list(model_labels), format_func=model_labels.get)
categories = sorted(path.parent.name.removeprefix(f"{algorithm}-")
                    for path in run.glob(f"{algorithm}-*/model.pt"))
classifier_path = run / "classifier-classifier/model.pt"
classifier_ready = classifier_path.is_file()


def category_label(value):
    if value == "auto":
        return "Otomatik" if classifier_ready else "Otomatik (sınıflandırıcı bekleniyor)"
    return labels[value] if value in categories else f"{labels[value]} (model bekleniyor)"


selection = st.sidebar.selectbox("Kategori", ["auto", *labels], format_func=category_label)
st.sidebar.caption(f"{model_labels[algorithm]} · {len(categories)}/{len(labels)} kategori hazır")
can_inspect = bool(categories) and (classifier_ready if selection == "auto" else selection in categories)
if selection == "auto" and not classifier_ready:
    st.info("Bu eğitim çalışmasında kategori sınıflandırıcısı henüz hazır değil. Modeli hazır bir kategori seçin.")
elif selection != "auto" and selection not in categories:
    st.info(f"{labels[selection]} için bu eğitim çalışmasında {model_labels[algorithm]} modeli henüz hazır değil.")
elif not categories:
    st.info(f"Bu eğitim çalışmasında henüz hazır {model_labels[algorithm]} modeli yok.")
sample_category = (categories[0] if selection == "auto" else selection) if can_inspect else None
run_info_path = run / f"{algorithm}-{categories[0]}/run.json" if categories else None
run_info = json.loads(run_info_path.read_text("utf-8")) if run_info_path else {}
lighting_path = run / "lighting-calibration.json"
lighting_reference = None
if algorithm == "patchcore" and selection in categories and lighting_path.is_file():
    calibration = json.loads(lighting_path.read_text("utf-8"))
    if (calibration.get("schema") == 1 and calibration.get("run_id") == run_id
            and calibration.get("split_sha256") == run_info.get("split_sha256")):
        lighting_reference = calibration["luminance"].get(selection)
use_lighting = lighting_reference is not None and st.sidebar.checkbox(
    "Aydınlatma düzeltmesi (deneysel)", help="Düşük genel parlaklığı kategori referansına göre düzeltir.")
if run_info.get("profile") == "smoke":
    st.warning("Pilot modeller kısa eğitimle üretildi. Sonuçlar yalnızca iş akışını göstermek içindir.")
    st.sidebar.caption("Yeni kategori modellerini görmek için tam eğitim çalışmasını seçin.")
st.caption("Eğitim kapsamına uygun ürün ve doku görüntüleri yükleyin. Kapsam dışı görüntü reddi doğrulanmadı.")


@st.cache_resource(max_entries=4)
def cached_model(path, modified, target):
    return load_checkpoint(path, target)


def load(path):
    return cached_model(path, path.stat().st_mtime_ns, device)


def evaluate(image):
    start = perf_counter()
    input_image, gain = correct(image, lighting_reference) if use_lighting else (image, 1.0)
    tensor = RESIZE(input_image)[None].to(device)
    category = selection
    category_score = None
    if selection == "auto":
        network, info = load(classifier_path)
        with torch.inference_mode():
            logits = network(NORMALIZE(tensor)).softmax(1).flatten()
            category_index = int(logits.argmax())
            category = info["categories"][category_index]
            category_score = float(logits[category_index])
        if category not in categories:
            raise ValueError(f"{labels[category]} için bu anomali modeli henüz hazır değil.")
    model, info = load(run / f"{algorithm}-{category}/model.pt")
    score, values = anomaly(model, algorithm, tensor)
    threshold = info["image_threshold"]
    result = {"category": labels[category], "category_score_uncalibrated": category_score,
              "model": model_labels[algorithm], "anomaly_score": score, "threshold": threshold,
              "decision": "Kusurlu" if score > threshold else "Normal",
              "exposure_gain": round(gain, 4),
              "inference_ms": round((perf_counter() - start) * 1000, 1), "run_id": run_id}
    mask = Image.fromarray(np.uint8(values > info["pixel_threshold"]) * 255)
    return result, overlay(image, values, info["pixel_threshold"]), mask.resize(
        image.size, Image.Resampling.NEAREST)


def normal_sample():
    if sample_category is None:
        return None
    for split in (ROOT / "data/splits").glob("*.json"):
        if digest(split) != run_info["split_sha256"]:
            continue
        for row in json.loads(split.read_text("utf-8"))["rows"]:
            if row["category"] == sample_category and row["part"] == "val":
                path = ROOT / "data/raw/mvtec_ad" / row["path"]
                if path.is_file():
                    return path
    return None


def inspect_files(sources):
    st.session_state.current = []
    started = perf_counter()
    total = len(sources)
    progress = st.progress(0, text=f"İnceleniyor · 0/{total}")
    for index, (name, source) in enumerate(sources, start=1):
        try:
            image = open_upload(source)
            result, visualization, mask = evaluate(image)
            st.session_state.current.append((name, image, result, visualization, mask))
            st.session_state.history.append(dict(filename=name, **result))
        except (OSError, ValueError) as exc:
            st.error(f"{name} · {exc}")
        progress.progress(index / total, text=f"İnceleniyor · {index}/{total}")
    progress.empty()
    st.session_state.elapsed = perf_counter() - started


review, history = st.tabs(["İnceleme", "Sonuç geçmişi"])
if "history" not in st.session_state:
    st.session_state.history = []

with review:
    uploads = st.file_uploader("Görüntü yükle", ["jpg", "jpeg", "png"], accept_multiple_files=True)
    if len(uploads) > MAX_BATCH:
        st.warning(f"Bir seferde en fazla {MAX_BATCH} görüntü inceleyebilirsiniz.")
    if st.button("Görüntüleri incele", type="primary",
                 disabled=not uploads or len(uploads) > MAX_BATCH or not can_inspect):
        inspect_files([(upload.name, upload) for upload in uploads])
    sample = normal_sample()
    if sample and st.button("Normal validation örneğini incele"):
        inspect_files([(sample.name, sample)])
    if st.session_state.get("current") and "elapsed" in st.session_state:
        st.caption(f"{len(st.session_state.current)} görüntü işlendi · "
                   f"Toplam işleme {st.session_state.elapsed:.2f} sn")
    for filename, image, result, visualization, mask in st.session_state.get("current", []):
        with st.expander(f"{filename} · {result['category']} · {result['decision']}", expanded=True):
            columns = st.columns(3)
            columns[0].image(image, caption="Girdi", width="stretch")
            columns[1].image(visualization, caption="Anomali haritası", width="stretch")
            columns[2].image(mask, caption="Eşik maskesi", width="stretch")
            st.write(f"Anomali skoru **{result['anomaly_score']:.5g}** · "
                     f"Eşik {result['threshold']:.5g} · {result['inference_ms']:.0f} ms")
            st.caption("Anomali skoru bir olasılık değildir.")
            if result.get("exposure_gain", 1) > 1:
                st.caption(f"Deneysel parlaklık düzeltmesi uygulandı · {result['exposure_gain']:.2f}×")
with history:
    if st.session_state.history:
        st.dataframe(st.session_state.history, hide_index=True)
        content = io.StringIO()
        history_fields = list(dict.fromkeys(key for row in st.session_state.history for key in row))
        writer = csv.DictWriter(content, fieldnames=history_fields)
        writer.writeheader()
        writer.writerows({**row, "filename": "'" + row["filename"]
                          if row["filename"][:1] in ("=", "+", "-", "@", "\t", "\r")
                          else row["filename"]} for row in st.session_state.history)
        st.download_button("CSV indir", content.getvalue().encode("utf-8-sig"), "vqi-sonuclar.csv", "text/csv")
    else:
        st.info("Bu oturumda henüz görüntü incelenmedi.")
