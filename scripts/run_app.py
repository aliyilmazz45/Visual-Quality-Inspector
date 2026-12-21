"""Offline Streamlit interface for local, calibrated artifacts."""

import csv
import io
import json
import os
from time import perf_counter
from uuid import uuid4

import numpy as np
import streamlit as st
import torch
from PIL import Image

from download_resources import ROOT, digest
from lighting import correct
from vqi_runtime import NORMALIZE, RESIZE, anomaly, load_checkpoint, open_upload, overlay

MAX_BATCH = 12
REFERENCE_RUN = "efficientad-70k-01"
BASELINE_RUN = "full-01"
HISTORY_FIELDS = {
    "filename": ("Görüntü", "Yüklenen dosyanın adı veya hazır örneğin adı."),
    "category": ("Kategori", "Otomatik tanınan veya elle seçilen ürün ya da doku."),
    "model": ("Model", "Kusur kararını üreten yöntem."),
    "decision": ("Karar", "Skor görüntü eşiğini aşarsa Kusurlu, aksi durumda Normal."),
    "known_decision": ("Referans etiket", "Hazır örneğin bilinen etiketi. Yüklenen dosyalarda boş kalır."),
    "anomaly_score": ("Anomali skoru", "Modelin görüntüye verdiği şüphe skoru. Her modelin ölçeği ayrıdır."),
    "threshold": ("Görüntü eşiği", "Bu model ve kategori için normal doğrulama görüntülerinden hesaplanan karar sınırı."),
    "category_score_uncalibrated": ("Kategori güven skoru", "Otomatik kategori seçiminin 0–1 arası skoru. Elle seçimde boş kalır."),
    "inference_ms": ("İşlem süresi (ms)", "Bu çalıştırmada ölçülen süre. İlk kullanımda model yükleme süresini de içerebilir."),
    "exposure_gain": ("Parlaklık çarpanı", "1,00 özgün parlaklık, daha yüksek değer uygulanan deneysel düzeltme."),
    "run_id": ("Anomali modeli koşusu", "Kusur kararında kullanılan ağırlıkların eğitim kaydı."),
    "classifier_run_id": ("Sınıflandırıcı koşusu", "Otomatik kategori tanıma ağırlıklarının eğitim kaydı. Elle seçimde boş kalır."),
    "inspection_id": ("İnceleme kimliği", "Aynı görüntünün yan yana sonuçlarını eşleştiren ortak kimlik."),
}


@st.cache_data(max_entries=4)
def verified_digest(path, modified):
    return digest(path)


def reference_classifier(run_name, run_metadata, ready_categories):
    if run_metadata.get("profile") != "reference-budget" or set(ready_categories) != set(labels):
        return None
    report = ROOT / "results" / f"{run_name}-efficientad.json"
    classifier = root / BASELINE_RUN / "classifier-classifier/model.pt"
    if not report.is_file() or not classifier.is_file():
        return None
    evidence = json.loads(report.read_text("utf-8"))
    if (evidence.get("evaluation_role") == "secondary_fixed_budget_retest"
            and evidence.get("frozen_classifier_run") == BASELINE_RUN
            and evidence.get("steps_per_category") == 70_000
            and evidence.get("split_sha256") == run_metadata["split_sha256"]
            and evidence.get("artifact_hashes", {}).get("full-01/classifier-classifier/model.pt")
            == verified_digest(classifier, classifier.stat().st_mtime_ns)):
        return classifier
    return None


def ready_categories(run_path, kind):
    return sorted(path.parent.name.removeprefix(f"{kind}-") for path in run_path.glob(f"{kind}-*/model.pt"))


def model_metadata(run_path, kind, category):
    path = run_path / f"{kind}-{category}/run.json"
    return json.loads(path.read_text("utf-8")) if path.is_file() else {}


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
reference_root = root / REFERENCE_RUN
reference_categories = ready_categories(reference_root, "efficientad")
reference_metadata = model_metadata(reference_root, "efficientad", reference_categories[0]) if reference_categories else {}
verified_reference = reference_classifier(REFERENCE_RUN, reference_metadata, reference_categories)
default_run = preferred if preferred in run_names else (REFERENCE_RUN if verified_reference else complete_run)
baseline = root / BASELINE_RUN
compare_ready = (verified_reference is not None
                 and set(ready_categories(baseline, "patchcore")) == set(labels)
                 and all(model_metadata(baseline, "patchcore", item).get("split_sha256")
                         == reference_metadata["split_sha256"] for item in labels))
runs_by_mode = {kind: [name for name in run_names if ready_categories(root / name, kind)]
                for kind in model_labels}
runs_by_mode["compare"] = [REFERENCE_RUN] if compare_ready else []
mode_labels = {**model_labels, "compare": "İkisi yan yana"}
choices = [kind for kind in mode_labels if runs_by_mode[kind]]
if not choices:
    st.info("İnceleme için hazır anomali modeli bulunamadı.")
    st.stop()
mode = st.sidebar.radio("Anomali modeli", choices, format_func=mode_labels.get)
compare = mode == "compare"
algorithm = "efficientad" if compare else mode
compatible_runs = runs_by_mode[mode]
default_for_mode = (preferred, BASELINE_RUN) if mode == "patchcore" else (default_run,)
selected_runs = st.session_state.setdefault("selected_runs_by_mode", {})
run_id = selected_runs.get(mode)
if run_id not in compatible_runs:
    run_id = next((name for name in default_for_mode if name in compatible_runs), compatible_runs[0])
    selected_runs[mode] = run_id


def choose_run(mode, name, key):
    if st.session_state[key]:
        st.session_state.selected_runs_by_mode[mode] = name


st.sidebar.markdown("**Eğitim çalışması**")
for name in run_names:
    key = f"training_run:{name}"
    st.session_state[key] = name == run_id
    st.sidebar.checkbox(name, key=key, disabled=name not in compatible_runs,
                        on_change=choose_run, args=(mode, name, key))
if compare:
    st.sidebar.caption("70.000 adımlık EfficientAD ve full-01 PatchCore birlikte çalışır.")
elif mode == "patchcore":
    st.sidebar.caption("Yalnız PatchCore ağırlığı olan çalışmalar seçilebilir.")
devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
device = st.sidebar.selectbox("Çıkarım cihazı", devices)
run = root / run_id
categories = ready_categories(run, algorithm)
run_info = model_metadata(run, algorithm, categories[0]) if categories else {}
classifier_path = run / "classifier-classifier/model.pt"
classifier_run = run_id
if not classifier_path.is_file() and algorithm == "efficientad":
    frozen_classifier = (verified_reference if run_id == REFERENCE_RUN
                         else reference_classifier(run_id, run_info, categories))
    if frozen_classifier is not None:
        classifier_path = frozen_classifier
        classifier_run = BASELINE_RUN
classifier_ready = classifier_path.is_file()


def category_label(value):
    if value == "auto":
        return "Otomatik" if classifier_ready else "Otomatik (sınıflandırıcı bekleniyor)"
    return labels[value] if value in categories else f"{labels[value]} (model bekleniyor)"


selection = st.sidebar.selectbox("Kategori", ["auto", *labels], format_func=category_label)
st.sidebar.caption(f"{model_labels[algorithm]} · {len(categories)}/{len(labels)} kategori hazır")
if compare:
    st.sidebar.caption(f"PatchCore ağırlıkları · {BASELINE_RUN}")
if classifier_run != run_id:
    st.sidebar.caption(f"Otomatik kategori sınıflandırıcısı · {classifier_run}")
can_inspect = bool(categories) and (classifier_ready if selection == "auto" else selection in categories)
if selection == "auto" and not classifier_ready:
    st.info("Bu eğitim çalışmasında kategori sınıflandırıcısı henüz hazır değil. Modeli hazır bir kategori seçin.")
elif selection != "auto" and selection not in categories:
    st.info(f"{labels[selection]} için bu eğitim çalışmasında {model_labels[algorithm]} modeli henüz hazır değil.")
elif not categories:
    st.info(f"Bu eğitim çalışmasında henüz hazır {model_labels[algorithm]} modeli yok.")
sample_category = (categories[0] if selection == "auto" else selection) if can_inspect else None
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


def evaluate(image, compare=False):
    started = perf_counter()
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
    routes = [(run_id, algorithm)]
    if compare:
        routes.append((BASELINE_RUN, "patchcore"))
    inspection_id = uuid4().hex
    preview = image.copy()
    preview.thumbnail((1024, 1024))
    results = []
    for model_run, kind in routes:
        if compare:
            started = perf_counter()
        model, info = load(root / model_run / f"{kind}-{category}/model.pt")
        score, values = anomaly(model, kind, tensor)
        threshold = info["image_threshold"]
        result = {"category": labels[category], "category_score_uncalibrated": category_score,
                  "model": model_labels[kind], "anomaly_score": score, "threshold": threshold,
                  "decision": "Kusurlu" if score > threshold else "Normal",
                  "exposure_gain": round(gain, 4),
                  "inference_ms": round((perf_counter() - started) * 1000, 1), "run_id": model_run,
                  "classifier_run_id": classifier_run if selection == "auto" else None,
                  "inspection_id": inspection_id}
        mask = Image.fromarray(np.uint8(values > info["pixel_threshold"]) * 255)
        results.append((result, overlay(preview, values, info["pixel_threshold"]),
                        mask.resize(preview.size, Image.Resampling.NEAREST)))
    return preview, results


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


def inspect_files(sources, compare=False, known_decision=None):
    st.session_state.current = []
    started = perf_counter()
    total = len(sources)
    progress = st.progress(0, text=f"İnceleniyor · 0/{total}")
    for index, (name, source) in enumerate(sources, start=1):
        try:
            image, results = evaluate(open_upload(source), compare)
            st.session_state.current.append((name, image, results, known_decision))
            st.session_state.history.extend(dict(filename=name, known_decision=known_decision, **result)
                                            for result, _, _ in results)
        except (OSError, ValueError) as exc:
            st.error(f"{name} · {exc}")
        progress.progress(index / total, text=f"İnceleniyor · {index}/{total}")
    progress.empty()
    st.session_state.elapsed = perf_counter() - started


def show_result(panel, result, visualization, mask, comparison):
    if comparison:
        title = "EfficientAD (70.000 adım)" if result["run_id"] == REFERENCE_RUN else result["model"]
        panel.markdown(f"**{title}** · {result['decision']}")
        panel.caption(result["run_id"])
    else:
        panel.caption(f"{result['model']} · {result['run_id']}")
    visuals = panel.columns(2) if not comparison else [panel, panel]
    visuals[0].image(visualization, caption="Anomali haritası", width="stretch")
    visuals[1].image(mask, caption="Eşik maskesi", width="stretch")
    panel.write(f"Anomali skoru **{result['anomaly_score']:.5g}** · "
                f"Eşik {result['threshold']:.5g} · {result['inference_ms']:.0f} ms")
    if result.get("exposure_gain", 1) > 1:
        panel.caption(f"Deneysel parlaklık düzeltmesi uygulandı · {result['exposure_gain']:.2f}×")


demo_cable = ROOT / "data/raw/mvtec_ad/cable/test/poke_insulation/000.png"
demo_mask = ROOT / "data/raw/mvtec_ad/cable/ground_truth/poke_insulation/000_mask.png"
review, history = st.tabs(["İnceleme", "Sonuç geçmişi"])
if "history" not in st.session_state:
    st.session_state.history = []

with review:
    uploads = st.file_uploader("Görüntü yükle", ["jpg", "jpeg", "png"], accept_multiple_files=True)
    if len(uploads) > MAX_BATCH:
        st.warning(f"Bir seferde en fazla {MAX_BATCH} görüntü inceleyebilirsiniz.")
    if st.button("Görüntüleri incele", type="primary",
                 disabled=not uploads or len(uploads) > MAX_BATCH or not can_inspect):
        inspect_files([(upload.name, upload) for upload in uploads], compare)
    sample = normal_sample()
    if sample and st.button("Normal validation örneğini incele"):
        inspect_files([(sample.name, sample)], compare, "Normal doğrulama örneği")
    if compare and selection in {"auto", "cable"} and demo_cable.is_file():
        if st.button("Kablo hata örneğini incele"):
            inspect_files([("Kablo · yalıtım deliği", demo_cable)], True, "Kusurlu test örneği")
    if st.session_state.get("current") and "elapsed" in st.session_state:
        st.caption(f"{len(st.session_state.current)} görüntü işlendi · "
                   f"Toplam işleme {st.session_state.elapsed:.2f} sn")
    for entry in st.session_state.get("current", []):
        if len(entry) == 5:
            filename, image, result, visualization, mask = entry
            results, known_decision = [(result, visualization, mask)], None
        else:
            filename, image, results, known_decision = entry
        first = results[0][0]
        suffix = f" · {first['decision']}" if len(results) == 1 else ""
        with st.expander(f"{filename} · {first['category']}{suffix}", expanded=True):
            if known_decision:
                st.caption(f"Referans etiket · {known_decision}")
            if len(results) == 1:
                source_panel, result_panel = st.columns([1, 2])
                panels = [result_panel]
            else:
                source_panel, *panels = st.columns(3)
                source_panel.markdown("**Girdi**")
                source_panel.caption("Orijinal görüntü")
            source_panel.image(image, caption="Girdi", width="stretch")
            if known_decision == "Kusurlu test örneği" and demo_mask.is_file():
                with Image.open(demo_mask) as expected:
                    source_panel.image(expected.convert("L").resize(image.size, Image.Resampling.NEAREST),
                                       caption="Gerçek kusur maskesi", width="stretch")
            for panel, (result, visualization, mask) in zip(panels, results, strict=True):
                show_result(panel, result, visualization, mask, len(results) > 1)
            st.caption("Her yöntem kendi eşiğini kullanır. Anomali skoru bir olasılık değildir.")
            if len(results) > 1:
                st.caption("Model sürelerine ağırlık yükleme dahildir. Ortak kategori tahmini toplam süreye dahildir.")
with history:
    if st.session_state.history:
        content = io.StringIO()
        history_fields = list(dict.fromkeys(key for row in st.session_state.history for key in row))
        st.dataframe(st.session_state.history, hide_index=True,
                     column_order=[key for key in HISTORY_FIELDS if key in history_fields],
                     column_config={key: st.column_config.Column(label, help=description)
                                    for key, (label, description) in HISTORY_FIELDS.items()})
        writer = csv.DictWriter(content, fieldnames=history_fields)
        writer.writeheader()
        writer.writerows({**row, "filename": "'" + row["filename"]
                          if row["filename"][:1] in ("=", "+", "-", "@", "\t", "\r")
                          else row["filename"]} for row in st.session_state.history)
        st.download_button("CSV indir", content.getvalue().encode("utf-8-sig"), "vqi-sonuclar.csv", "text/csv")
    else:
        st.info("Bu oturumda henüz görüntü incelenmedi.")
    with st.expander("Sütunlar ne anlama geliyor?"):
        for key, (label, description) in HISTORY_FIELDS.items():
            st.markdown(f"**{label}** (`{key}`)  \n{description}")
