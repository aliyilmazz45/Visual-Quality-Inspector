"""Native desktop interface for the local Visual Quality Inspector models."""

import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import torch
from PIL import Image, ImageTk

from download_resources import ROOT, digest
from image_zoom import ImageZoom, MapLens
from lighting import desktop_exposure
from mask_focus import focus_threshold
from mask_agreement import agreement_image
from region_layers import layers, PALETTE
from vote import or_verdict
from mask_runtime import ROUTE_FILE, rule_label, category_mask
from input_quality import warnings_for
from vqi_runtime import NORMALIZE, RESIZE, anomaly, load_checkpoint, open_upload, overlay

BASELINE = "full-01"
REFERENCE = "efficientad-70k-01"
MODELS = {"efficientad": "EfficientAD", "patchcore": "PatchCore", "compare": "İkisi yan yana · VEYA", "fast": "Hızlı otomatik"}
LIMIT = 12
GAINS = {f"{n / 100:.2f}×".replace(".", ","): n / 100 for n in range(50, 151, 5)}
LENS_LEVELS = {"1,25×": 1.25, "1,5×": 1.5, "2×": 2, "2,5×": 2.5, "3×": 3, "4×": 4}
BACKGROUND = "#0E141D"
SURFACE = "#151E2A"
CARD = "#1B2838"
LINE = "#2C3C50"
TEXT = "#ECF2F8"
MUTED = "#A9B9CA"
ACCENT = "#65E1C1"
DATA = ROOT / "data/raw/mvtec_ad"
DEMO = DATA / "cable/test/poke_insulation/000.png"
DEMO_MASK = DATA / "cable/ground_truth/poke_insulation/000_mask.png"
HISTORY = {
    "category_mask": ("Kategori maskesi", "VEYA ile isteğe bağlı hesaplanan kategoriye özel maske. Kararı değiştirmez."),
    "scope": ("Kapsam", "Otomatik full-01 sınıflandırıcısında kategori merkezine uzaklık uyarısı."),
    "quality": ("Görüntü uyarısı", "Görüntü kalitesi için deneysel uyarı. Kararı değiştirmez."),
    "filename": ("Görüntü", "Dosya veya örnek adı."),
    "category": ("Kategori", "Otomatik tanınan veya elle seçilen kategori."),
    "model": ("Model", "Kusur kararını veren yöntem."),
    "decision": ("Karar", "Skor görüntü eşiğini aşarsa Kusurlu."),
    "ensemble_or": ("VEYA kararı", "İkili modda en az bir model kusur bulursa Kusurlu. Aynı incelemenin iki satırında tekrarlanır."),
    "review": ("Gözden geçir", "İki model ayrıştığında Evet. Tek modelde boş."),
    "mask_policy": ("Hızlı akış · maske", "Kategoriye göre önerilen ilk görünüm. Elle görünüm değişikliği kararı etkilemez."),
    "known_decision": ("Referans etiket", "Hazır örneğin bilinen etiketi."),
    "anomaly_score": ("Anomali skoru", "Modelin kendi ölçeğindeki şüphe skoru."),
    "threshold": ("Görüntü eşiği", "Normal doğrulama ile belirlenen karar sınırı."),
    "category_score_uncalibrated": ("Kategori güven skoru", "ResNet18'in ham kategori skoru. Elle seçimde boştur."),
    "inference_ms": ("İşlem süresi (ms)", "Modeli yükleme ve kusur skorunu çıkarma süresi."),
    "lighting_mode": ("Aydınlatma", "Kapalı, kategoriye göre otomatik veya manuel."),
    "exposure_gain": ("Parlaklık çarpanı", "1 özgün, 1 altı daha koyu, 1 üzeri daha parlak."),
    "brightness_before": ("İlk parlaklık", "Özgün fotoğrafın ortalama parlaklığı (0–255)."),
    "brightness_reference": ("Referans parlaklık", "Kategorinin normal eğitim görüntülerinden hesaplanır."),
    "brightness_after": ("Son parlaklık", "Modele gönderilen fotoğrafın ortalama parlaklığı (0–255)."),
    "lighting_reason": ("Düzeltme gerekçesi", "Aydınlatma kararının açıklaması."),
    "run_id": ("Model koşusu", "Kusur modelinin ağırlık kaynağı."),
    "classifier_run_id": ("Sınıflandırıcı koşusu", "Otomatik kategori modelinin ağırlık kaynağı."),
    "inspection_id": ("İnceleme kimliği", "Aynı görüntüye ait iki model sonucunu eşleştirir."),
}


def read_json(path):
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}


class InspectionRows(list):
    region = None


class LocalModels:
    def __init__(self):
        self.root = ROOT / "models/checkpoints"
        self.focus_config = read_json(ROOT / "configs/mask_focus.json")
        self.quality_ranges = read_json(ROOT / "configs/quality_ranges.json")
        scope = read_json(self.root / BASELINE / "scope-centers.json")
        self.scope = None
        if scope and (self.root / BASELINE / "classifier-classifier/model.pt").exists():
            if scope.get("classifier") == digest(self.root / BASELINE / "classifier-classifier/model.pt"):
                self.scope = scope
        self.labels = {entry["id"]: entry["name_tr"]
                       for entry in read_json(ROOT / "configs/categories.json")["categories"]}
        self.available = {key: {} for key in ("efficientad", "patchcore")}
        self.metadata = {}
        for model in sorted(self.root.glob("*/*/model.pt")):
            kind, _, category = model.parent.name.partition("-")
            run = model.parent.parent.name
            if kind in self.available and category in self.labels:
                self.available[kind].setdefault(run, set()).add(category)
                self.metadata[run, kind, category] = read_json(model.parent / "run.json")
        reference = read_json(ROOT / "results" / f"{REFERENCE}-efficientad.json")
        frozen = self.root / BASELINE / "classifier-classifier/model.pt"
        self.reference_verified = (
            set(self.labels) == self.available["efficientad"].get(REFERENCE)
            and reference.get("evaluation_role") == "secondary_fixed_budget_retest"
            and reference.get("steps_per_category") == 70_000
            and reference.get("frozen_classifier_run") == BASELINE
            and reference.get("split_sha256")
            and all(self.metadata[REFERENCE, "efficientad", category].get("split_sha256")
                    == reference["split_sha256"] for category in self.labels)
            and frozen.is_file()
            and reference.get("artifact_hashes", {}).get(f"{BASELINE}/classifier-classifier/model.pt") == digest(frozen)
        )
        self.available["compare"] = ({REFERENCE: set(self.labels)}
            if self.reference_verified and self.available["patchcore"].get(BASELINE) == set(self.labels)
            and all(self.metadata[BASELINE, "patchcore", category].get("split_sha256")
                    == reference["split_sha256"] for category in self.labels) else {})
        policy = read_json(ROOT / "configs/fast_routes.json")
        self.routes = policy.get("routes", {})
        self.available["fast"] = {}
        if (self.available["compare"] and isinstance(self.routes, dict)
                and set(self.routes) == set(self.labels)
                and policy.get("split") == reference["split_sha256"]
                and self.focus_config and policy.get("focus_hash") == digest(ROOT / "configs/mask_focus.json")
                and all(isinstance(r, dict) and r.get("kind") in ("efficientad", "patchcore")
                        and r.get("mask") in ("standard", "focus") for r in self.routes.values())):
            self.available["fast"] = {REFERENCE: set(self.labels)}
        self.splits = {digest(p): read_json(p).get("rows", []) for p in (ROOT / "data/splits").glob("*.json")}

    def classifier(self, mode, run):
        if mode in {"efficientad", "compare", "fast"} and run == REFERENCE and self.reference_verified:
            return BASELINE
        return run if (self.root / run / "classifier-classifier/model.pt").is_file() else None

    def sample(self, mode, run, category):
        categories = self.available[mode][run]
        category = category or sorted(categories)[0]
        kind = "efficientad" if mode in {"compare", "fast"} else mode
        split = self.metadata.get((run, kind, category), {}).get("split_sha256")
        return next((DATA / row["path"] for row in self.splits.get(split, [])
                     if row["category"] == category and row["part"] == "val"
                     and (DATA / row["path"]).is_file()), None)

    def illumination(self, mode, run, category):
        kind = "efficientad" if mode in {"compare", "fast"} else mode
        split = self.metadata.get((run, kind, category), {}).get("split_sha256")
        calibration = read_json(self.root / BASELINE / "lighting-calibration.json")
        if (split and calibration.get("schema") == 1 and calibration.get("run_id") == BASELINE
                and calibration.get("split_sha256") == split):
            value = calibration.get("luminance", {}).get(category)
            if isinstance(value, (int, float)) and 0 < value <= 255:
                return value
        return None

    @lru_cache(maxsize=4)
    def load(self, run, artifact, device):
        return load_checkpoint(self.root / run / artifact / "model.pt", device)

    @lru_cache(maxsize=32)
    def focus_fraction(self, run, kind, category, split):
        spec = self.focus_config.get("models", {}).get(kind, {})
        fraction = spec.get("fraction")
        if (spec.get("run") == run and split and self.focus_config.get("split") == split
                and isinstance(fraction, (int, float)) and 0 < fraction < 1
                and spec.get("hashes", {}).get(category) == digest(self.root / run / f"{kind}-{category}/model.pt")):
            return fraction
        return None

    def inspect(self, path, mode, run, category, device, reference, lighting, routed=False):
        image = open_upload(path)
        tensor = RESIZE(image)[None].to(device)
        classifier_run = None
        scope_status = "Ölçülmedi"
        confidence = None
        if category is None:
            classifier_run = self.classifier(mode, run)
            if not classifier_run:
                raise ValueError("Otomatik kategori için sınıflandırıcı hazır değil.")
            network, info = self.load(classifier_run, "classifier-classifier", device)
            with torch.inference_mode():
                features = []
                hook = network.avgpool.register_forward_hook(lambda module, args, out: features.append(out.flatten(1)))
                try:
                    probabilities = network(NORMALIZE(tensor)).softmax(1).flatten()
                finally:
                    hook.remove()
                if classifier_run == BASELINE and self.scope:
                    centers = torch.tensor(self.scope["centers"], device=device)
                    distance = 1 - (torch.nn.functional.normalize(features[0], dim=1) @ centers.T).max().item()
                    scope_status = "Kontrol önerilir" if distance > self.scope["threshold"] else "Uyarı yok"
                index = int(probabilities.argmax())
                category, confidence = info["categories"][index], float(probabilities[index])
        if category not in self.available[mode][run]:
            raise ValueError(f"{self.labels.get(category, category)} için model hazır değil.")
        light_mode, gain = lighting or ("Kapalı", 1.0)
        target = self.illumination(mode, run, category)
        quality = ", ".join(warnings_for(image, self.quality_ranges.get(category)))
        input_image, gain, analysis = desktop_exposure(image, target, light_mode, gain)
        if gain != 1.0:
            tensor = RESIZE(input_image)[None].to(device)
        routes = [(run, mode)] if mode != "compare" else [(run, "efficientad"), (BASELINE, "patchcore")]
        policy = ""
        if mode == "fast":
            if category not in self.available["fast"].get(run, set()):
                raise ValueError("Hızlı akış yapılandırması uyumsuz.")
            rule = self.routes[category]
            kind = rule["kind"]
            routes = [(REFERENCE if kind == "efficientad" else BASELINE, kind)]
            policy = "Odaklı" if rule["mask"] == "focus" else "Standart"
        preview = input_image.copy()
        preview.thumbnail((400, 290))
        inspection = uuid4().hex
        results = InspectionRows()
        raw, fractions = [], []
        for model_run, kind in routes:
            started = perf_counter()
            model, info = self.load(model_run, f"{kind}-{category}", device)
            score, values = anomaly(model, kind, tensor)
            threshold = info["image_threshold"]
            pixel_threshold = info["pixel_threshold"]
            result = dict(filename=path.name, category=self.labels[category], model=MODELS[kind], quality=quality,
                          decision="Kusurlu" if score > threshold else "Normal", known_decision=reference,
                          anomaly_score=score, threshold=threshold, category_score_uncalibrated=confidence,
                          inference_ms=round((perf_counter() - started) * 1000, 1), exposure_gain=round(gain, 4),
                          lighting_mode=light_mode, run_id=model_run, classifier_run_id=classifier_run,
                          inspection_id=inspection, scope=scope_status, **analysis)
            fraction = self.focus_fraction(model_run, kind, category, info.get("split_sha256"))
            result["mask_policy"] = policy
            if routed and mode == "compare":
                raw.append(values / pixel_threshold)
                fractions.append(fraction)
            if policy and fraction is None:
                raise ValueError("Hızlı akış için model doğrulanamadı.")
            def render(limit):
                mask = Image.fromarray(np.uint8(values > limit) * 255)
                return overlay(preview, values, limit), mask.resize(preview.size, Image.Resampling.NEAREST)

            focused = render(focus_threshold(values, pixel_threshold, fraction)) if fraction else None
            results.append((result, *render(pixel_threshold), focused))
        verdict, review = "", ""
        mask_name = ""
        if mode == "compare":
            verdict, review = or_verdict(*(row["decision"] == "Kusurlu" for row, *_ in results))
            if routed:
                try:
                    key, binary = category_mask(category, raw, fractions, input_image, device, self.focus_config["split"], first=routed == "first")
                    results.region = Image.fromarray(binary.astype(np.uint8)*255).resize(preview.size, Image.Resampling.NEAREST)
                    mask_name = ("İlk · " if routed == "first" else "") + rule_label(key)
                except (OSError, KeyError, ValueError, RuntimeError, ImportError):
                    mask_name = "Maske yüklenemedi · Yerel dosyaları kontrol edin"
        for row, *_ in results:
            row.update(ensemble_or=verdict, review=review, category_mask=mask_name)
        truth = None
        if path == DEMO and DEMO_MASK.is_file():
            with Image.open(DEMO_MASK) as mask:
                truth = mask.convert("L").resize(preview.size, Image.Resampling.NEAREST)
        # Keep a bounded, uncolored copy for the lens even in 12-image batches.
        image.thumbnail((1600, 1600))
        return image, truth, results, preview if gain != 1.0 else None


class ResearchDesktop:
    columns = HISTORY
    csv_columns = HISTORY

    def history_rows(self, results):
        return (entry[0] for entry in results)

    def __init__(self, window, models):
        self.window, self.models = window, models
        self.lens_level = tk.StringVar(window, value="2×")
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.title("Visual Quality Inspector")
        screen_height = self.window.winfo_screenheight()
        self.window.geometry(f"{min(1440, self.window.winfo_screenwidth() - 48)}x{min(940, screen_height - 90)}")
        self.window.minsize(960, 600)
        self.image_height = 198 if screen_height < 900 else 245
        self.paths, self.history, self.results, self.photos = [], [], [], []
        self.busy = False
        self.init_options(window, models)
        self.apply_theme()
        header = ttk.Frame(window, style="Side.TFrame", padding=(24, 16))
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(header, text="Visual Quality Inspector", style="Brand.TLabel").pack(side="left")
        ttk.Label(header, text="Yerel ürün ve kusur inceleme", style="SideMuted.TLabel").pack(side="left", padx=18)
        window.columnconfigure(1, weight=1)
        window.rowconfigure(1, weight=1)
        self.build_settings(window, models, screen_height)
        tabs = ttk.Notebook(window)
        tabs.grid(row=1, column=1, sticky="nsew", padx=12, pady=12)
        review = ttk.Frame(tabs, padding=16)
        history = ttk.Frame(tabs, padding=16)
        tabs.add(review, text="İnceleme")
        tabs.add(history, text="Sonuç geçmişi")
        toolbar = ttk.Frame(review)
        toolbar.pack(fill="x")
        self.choose_button = ttk.Button(toolbar, text="Görüntü seç", style="Primary.TButton", command=self.choose_files)
        self.inspect_button = ttk.Button(toolbar, text="İncele", command=self.run_selected)
        self.build_actions(toolbar)
        self.status = ttk.Label(review, text="PNG veya JPEG · En fazla 12 görüntü", style="Muted.TLabel")
        self.status.pack(anchor="w", pady=(10, 8))
        self.result_picker = ttk.Combobox(review, state="readonly")
        self.result_picker.bind("<<ComboboxSelected>>", lambda _: self.show_result())
        self.viewport = ttk.Frame(review)
        self.viewport.pack(fill="both", expand=True, pady=(8, 0))
        self.canvas = tk.Canvas(self.viewport, background=BACKGROUND, highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(self.viewport, orient="vertical", command=self.canvas.yview)
        scrollbar.pack(side="right", fill="y")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.preview = ttk.Frame(self.canvas)
        anchor = self.canvas.create_window(0, 0, window=self.preview, anchor="nw")
        self.preview.bind("<Configure>", lambda _: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda event: self.canvas.itemconfigure(anchor, width=event.width))
        self.canvas.bind_all("<MouseWheel>", self.scroll_preview, add="+")
        self.build_history(history)
        self.update_controls()
        self.show_result()

    def init_options(self, window, models):
        self.region_view = tk.StringVar(window, value="Renkli")
        self.route_mask = tk.BooleanVar(window, value=False)
        self.mask_rule = tk.StringVar(window, value="Sıkı seçim")
        self.fast_view = tk.StringVar(window)
        self.mask_view = tk.StringVar(window, value="Birlikte")
        self.run_by_mode = {}
        self.mode = tk.StringVar(value=next((key for key in MODELS if models.available[key]), ""))
        self.run = tk.StringVar()
        self.category = tk.StringVar(value="Otomatik")
        self.category_ids = {name: key for key, name in models.labels.items()}
        self.device = tk.StringVar(value="cpu")
        self.light = tk.StringVar(value="Kapalı")
        self.gain = tk.StringVar(value="1,20×")

    def build_settings(self, window, models, screen_height):
        settings = ttk.Frame(window, style="Side.TFrame", padding=(18, 6))
        settings.grid(row=1, column=0, sticky="ns", padx=(12, 0), pady=12)
        ttk.Label(settings, text="Anomali modeli", style="SideHeading.TLabel").pack(anchor="w")
        for key, label in MODELS.items():
            button = ttk.Radiobutton(settings, text=label, value=key, variable=self.mode, command=self.update_controls)
            button.pack(fill="x", pady=0 if screen_height < 900 else 2)
            if not models.available[key]:
                button.state(["disabled"])
        ttk.Label(settings, text="Eğitim çalışması", style="SideHeading.TLabel").pack(anchor="w", pady=(8, 3))
        self.runs_panel = ttk.Frame(settings, style="Side.TFrame")
        self.runs_panel.pack(fill="x")
        self.routing = ttk.Label(settings, style="SideMuted.TLabel", wraplength=215)
        self.routing.pack(anchor="w", pady=8)
        ttk.Label(settings, text="Kategori", style="SideHeading.TLabel").pack(anchor="w", pady=(10, 3))
        self.category_picker = ttk.Combobox(settings, textvariable=self.category, state="readonly", width=26)
        self.category_picker.pack(anchor="w")
        self.category_picker.bind("<<ComboboxSelected>>", lambda _: self.update_options())
        ttk.Label(settings, text="Çıkarım cihazı", style="SideHeading.TLabel").pack(anchor="w", pady=(14, 3))
        ttk.Combobox(settings, values=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
                     textvariable=self.device, state="readonly", width=26).pack(anchor="w")
        ttk.Label(settings, text="Aydınlatma düzeltmesi", style="SideHeading.TLabel").pack(anchor="w", pady=(10, 3))
        light_row = ttk.Frame(settings, style="Side.TFrame")
        light_row.pack(anchor="w")
        self.light_picker = ttk.Combobox(light_row, textvariable=self.light, state="readonly", width=12)
        self.light_picker.pack(side="left")
        self.light_picker.bind("<<ComboboxSelected>>", lambda _: self.update_options())
        self.gain_picker = ttk.Combobox(light_row, textvariable=self.gain, values=tuple(GAINS), width=8)
        self.light_hint = ttk.Label(settings, style="SideMuted.TLabel", wraplength=215)
        self.light_hint.pack(anchor="w", pady=4)

    def build_actions(self, toolbar):
        self.sample_button = ttk.Button(toolbar, text="Normal örnek", command=self.run_sample)
        self.demo_button = ttk.Button(toolbar, text="Kablo hata örneği", command=self.run_demo)
        for button in (self.choose_button, self.inspect_button, self.sample_button, self.demo_button):
            button.pack(side="left", padx=(0, 6))

    def apply_theme(self):
        self.window.configure(background=BACKGROUND)
        self.window.option_add("*TCombobox*Listbox.background", CARD)
        self.window.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.window.option_add("*TCombobox*Listbox.selectBackground", LINE)
        self.window.option_add("*TCombobox*Listbox.selectForeground", TEXT)
        style = ttk.Style(self.window)
        style.theme_use("clam")
        style.configure(".", background=BACKGROUND, foreground=TEXT, font=("Segoe UI", 10),
                        bordercolor=LINE, lightcolor=LINE, darkcolor=LINE, focuscolor=ACCENT)
        style.configure("Side.TFrame", background=SURFACE)
        style.configure("Card.TFrame", background=CARD)
        style.configure("Brand.TLabel", background=SURFACE, foreground=TEXT, font=("Segoe UI", 20, "bold"))
        style.configure("SideHeading.TLabel", background=SURFACE, foreground=TEXT, font=("Segoe UI", 10, "bold"))
        style.configure("SideMuted.TLabel", background=SURFACE, foreground=MUTED)
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Card.TLabel", background=CARD, foreground=TEXT)
        style.configure("CardMuted.TLabel", background=CARD, foreground=MUTED)
        style.configure("CardTitle.TLabel", background=CARD, foreground=TEXT, font=("Segoe UI", 13, "bold"))
        style.configure("Normal.TLabel", background=CARD, foreground=ACCENT, font=("Segoe UI", 10, "bold"))
        style.configure("Defect.TLabel", background=CARD, foreground="#FFACAA", font=("Segoe UI", 10, "bold"))
        for name in ("TRadiobutton", "TCheckbutton"):
            style.configure(name, background=SURFACE, padding=(7, 1), indicatorbackground=LINE)
            style.map(name, background=[("active", CARD)], foreground=[("disabled", "#718297")],
                      indicatorbackground=[("selected", ACCENT)])
        style.configure("TButton", background=CARD, padding=(11, 7), borderwidth=1)
        style.map("TButton", background=[("active", LINE)], foreground=[("disabled", "#718297")])
        style.configure("Primary.TButton", background=ACCENT, foreground=BACKGROUND, font=("Segoe UI", 10, "bold"))
        style.map("Primary.TButton", background=[("disabled", CARD), ("active", "#91F1DA")])
        style.configure("TCombobox", padding=6, arrowcolor=TEXT)
        style.map("TCombobox", fieldbackground=[("readonly", CARD)], foreground=[("readonly", TEXT)],
                  selectbackground=[("readonly", CARD)], selectforeground=[("readonly", TEXT)])
        style.configure("TNotebook", borderwidth=0)
        style.configure("TNotebook.Tab", background=SURFACE, foreground=MUTED, padding=(16, 9))
        style.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", ACCENT)])
        style.configure("Treeview", background=SURFACE, fieldbackground=SURFACE, foreground=TEXT, rowheight=32)
        style.configure("Treeview.Heading", background=CARD, foreground=TEXT, padding=(6, 8))
        style.map("Treeview", background=[("selected", "#284454")])
        style.configure("TScrollbar", background=LINE, troughcolor=BACKGROUND, arrowcolor=MUTED)

    def scroll_preview(self, event):
        widget = event.widget
        while widget is not None:
            if widget == self.canvas:
                self.canvas.yview_scroll(-int(event.delta / 120), "units")
                return "break"
            widget = widget.master

    def build_history(self, parent):
        parent.rowconfigure(1, weight=1)
        parent.columnconfigure(0, weight=1)
        tools = ttk.Frame(parent)
        tools.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Button(tools, text="CSV kaydet", style="Primary.TButton", command=self.save_csv).pack(side="left")
        ttk.Button(tools, text="Sütun açıklamaları", command=lambda: messagebox.showinfo(
            "Sütun açıklamaları", "\n\n".join(f"{title} — {help_text}" for title, help_text in self.columns.values()),
            parent=self.window)).pack(side="left", padx=8)
        if "ead_decision" in self.columns:
            ttk.Label(tools, text="Kategori güveni ürün tanımaya aittir. Kusur kararı için her modelin skoru kendi eşiğiyle karşılaştırılır.",
                      style="Muted.TLabel", wraplength=540).pack(side="left", padx=10)
        self.tree = ttk.Treeview(parent, columns=list(self.columns), show="headings")
        self.tree.tag_configure("alternate", background=CARD)
        self.tree.grid(row=1, column=0, sticky="nsew")
        for key, (title, _) in self.columns.items():
            self.tree.heading(key, text=title)
            width = 400 if key == "lighting_reason" else 150 if key in {"filename", "run_id", "inspection_id", "brightness_reference"} else 125
            if "ead_decision" in self.columns:
                width = {"filename": 195, "category": 165, "category_mask": 225,
                         "ead_decision": 105, "pc_decision": 105,
                         "ensemble_or": 110, "review": 120, "category_score_uncalibrated": 150}.get(key, 135)
                if key.endswith(("_threshold", "_anomaly_score")):
                    width = 145
            anchor = "w"
            if "ead_decision" in self.columns:
                if key.endswith(("_threshold", "_anomaly_score")) or key=="category_score_uncalibrated":
                    anchor = "e"
                elif key in ("ensemble_or", "review", "ead_decision", "pc_decision"):
                    anchor = "center"
                width = max(width, self.window.tk.call("font", "measure", "TkHeadingFont", title) + 24)
            self.tree.column(key, width=width, stretch=False, anchor=anchor)
        for orientation, axis, row, column in [("horizontal", "x", 2, 0), ("vertical", "y", 1, 1)]:
            scroll = ttk.Scrollbar(parent, orient=orientation, command=getattr(self.tree, axis + "view"))
            self.tree.configure(**{axis + "scrollcommand": scroll.set})
            scroll.grid(row=row, column=column, sticky="ew" if axis == "x" else "ns")

    def update_controls(self):
        mode = self.mode.get()
        compatible = self.models.available.get(mode, {})
        for child in self.runs_panel.winfo_children():
            child.destroy()
        if not compatible:
            self.routing.configure(text="Model ağırlıkları bulunamadı.")
            self.update_options()
            return
        preferred = BASELINE if mode == "patchcore" else REFERENCE
        selected = self.run_by_mode.get(mode, preferred)
        self.run.set(selected if selected in compatible else next(iter(compatible)))
        if mode == "fast":
            self.on_run()
            return
        if mode == "compare":
            toggle = ttk.Checkbutton(self.runs_panel, variable=self.route_mask, text="Kategoriye özel maske")
            toggle.pack(anchor="w", pady=3)
            choice = ttk.Combobox(self.runs_panel, textvariable=self.mask_rule, width=21,
                                  values=("Sıkı seçim", "İlk kategori seçimi"), state="readonly")
            choice.pack(anchor="w")
            if not ROUTE_FILE.exists():
                choice.state(["disabled"])
                toggle.state(["disabled"])
            self.on_run()
            return
        runs = sorted(set().union(*(set(group) for group in self.models.available.values())), reverse=True)
        for run in runs:
            button = ttk.Radiobutton(self.runs_panel, text=run, value=run, variable=self.run, command=self.on_run)
            button.pack(anchor="w", pady=2)
            if run not in compatible:
                button.state(["disabled"])
        self.on_run()

    def on_run(self):
        mode, run = self.mode.get(), self.run.get()
        self.run_by_mode[mode] = run
        auto = self.models.classifier(mode, run)
        route = "EfficientAD 70k ve full-01 PatchCore\n" if mode == "compare" else ""
        if mode == "fast":
            route = "Kategoriye göre tek model ve maske\n"
        self.routing.configure(text=route + (f"Otomatik kategori · {auto}" if auto else "Elle kategori seç"))
        self.update_options()

    def update_options(self):
        mode, run = self.mode.get(), self.run.get()
        available = self.models.available.get(mode, {}).get(run, set())
        choices = ["Otomatik"] if available and self.models.classifier(mode, run) else []
        choices.extend(label for category, label in self.models.labels.items() if category in available)
        self.category_picker.configure(values=choices)
        if self.category.get() not in choices:
            self.category.set(choices[0] if choices else "")
        category = self.category_ids.get(self.category.get())
        targets = [category] if category else available
        calibrated = bool(targets) and all(self.models.illumination(mode, run, key) is not None for key in targets)
        options = ("Kapalı", "Otomatik", "Manuel") if calibrated else ("Kapalı", "Manuel")
        self.light_picker.configure(values=options)
        if self.light.get() not in options:
            self.light.set("Kapalı")
        if self.light.get() == "Manuel":
            self.gain_picker.configure(state="readonly")
            self.gain_picker.pack(side="left", padx=(5, 0))
            hint = "Tüm seçimlere aynı çarpan uygulanır."
        else:
            self.gain_picker.pack_forget()
            hint = "Koyuysa açar, parlaksa kısar." if self.light.get() == "Otomatik" else "Özgün parlaklık korunur."
            if not calibrated:
                hint = "Otomatik için uyumlu kalibrasyon yok."
        self.light_hint.configure(text=hint)
        self.choose_button.state(["disabled"] if self.busy else ["!disabled"])
        self.inspect_button.state(["!disabled"] if choices and self.paths and not self.busy else ["disabled"])
        self.sample_button.state(["!disabled"] if choices and not self.busy else ["disabled"])
        ready = mode == "compare" and category in {None, "cable"} and DEMO.is_file() and not self.busy
        self.demo_button.state(["!disabled"] if ready else ["disabled"])

    def choose_files(self):
        names = filedialog.askopenfilenames(parent=self.window, title="Görüntü seç",
                                             filetypes=[("PNG ve JPEG", "*.png *.jpg *.jpeg")])
        if names:
            if len(names) > LIMIT:
                messagebox.showwarning("Görüntü sayısı", "En fazla 12 görüntü seçebilirsin.", parent=self.window)
                return
            self.paths = [Path(name) for name in names]
            self.status.configure(text=f"{len(self.paths)} görüntü seçildi.")
            self.update_options()

    def run_selected(self):
        self.submit(self.paths, None)

    def run_sample(self):
        sample = self.models.sample(self.mode.get(), self.run.get(), self.category_ids.get(self.category.get()))
        if sample:
            self.submit([sample], "Normal doğrulama örneği")
        else:
            self.status.configure(text="Yerel normal doğrulama örneği bulunamadı.")

    def run_demo(self):
        self.submit([DEMO], "Kusurlu test örneği")

    def inspection_options(self):
        mode, run = self.mode.get(), self.run.get()
        category = self.category_ids.get(self.category.get())
        lighting = (self.light.get(), GAINS[self.gain.get()])
        device = self.device.get()
        routed = mode == "compare" and self.route_mask.get()
        if routed and self.mask_rule.get() == "İlk kategori seçimi":
            routed = "first"
        return mode, run, category, device, lighting, routed

    def submit(self, paths, reference):
        if self.busy:
            return
        mode, run, category, device, lighting, routed = self.inspection_options()
        self.busy = True
        self.status.configure(text=f"{len(paths)} görüntü işleniyor…")
        self.update_options()

        def process():
            entries, errors = [], []
            for path in paths:
                try:
                    entries.append((path, *self.models.inspect(path, mode, run, category, device, reference, lighting, routed)))
                except (OSError, ValueError, RuntimeError) as exc:
                    errors.append(f"{path.name}: {exc}")
            return entries, errors

        self.future = self.worker.submit(process)
        self.window.after(60, self.poll)

    def poll(self):
        if not self.future.done():
            self.window.after(60, self.poll)
            return
        self.busy = False
        self.update_options()
        try:
            self.results, errors = self.future.result()
        except Exception as exc:
            self.results, errors = [], [str(exc)]
        for _, _, _, results, _ in self.results:
            for row in self.history_rows(results):
                self.history.append(row)
                tags = ("alternate",) if len(self.history) % 2 == 0 else ()
                self.tree.insert("", "end", values=[self.history_value(key, row[key]) for key in self.columns], tags=tags)
        self.update_summary()
        self.result_picker.configure(values=[f"{i}. {entry[0].name}" for i, entry in enumerate(self.results, 1)])
        if self.results:
            self.result_picker.current(0)
            self.result_picker.pack(before=self.viewport, fill="x")
        else:
            self.result_picker.set("")
            self.result_picker.pack_forget()
        self.show_result()
        self.status.configure(text=f"{len(self.results)} görüntü işlendi." + (f" {len(errors)} hata." if errors else ""))
        if errors:
            messagebox.showwarning("Görüntü inceleme", "\n".join(errors), parent=self.window)

    @staticmethod
    def format_value(value):
        return f"{value:.5g}" if isinstance(value, float) else value if value is not None else ""

    def history_value(self, key, value):
        return self.format_value(value)

    def update_summary(self):
        pass

    def clear_preview(self):
        for child in self.preview.winfo_children():
            child.destroy()
        self.photos.clear()
        self.canvas.yview_moveto(0)
        for column in range(3):
            self.preview.columnconfigure(column, weight=0, uniform="")

    def show_result(self, keep_view=False):
        self.clear_preview()
        index = self.result_picker.current()
        if index < 0:
            self.preview.columnconfigure(0, weight=1)
            empty = ttk.Frame(self.preview, style="Card.TFrame", padding=(22, 28))
            empty.grid(row=0, column=0, sticky="ew")
            ttk.Label(empty, text="Görüntü incelemeye hazır", style="CardTitle.TLabel").pack(anchor="w")
            ttk.Label(empty, text="Bir dosya seç veya hazır normal örneği aç. Sonuçlar burada görünecek.",
                      style="CardMuted.TLabel", wraplength=530).pack(anchor="w", pady=(7, 0))
            return
        path, source, truth, results, adjusted = self.results[index]
        first = results[0][0]
        gain_text = f"{first['exposure_gain']:.4g}".replace(".", ",")
        exposure = f"Aydınlatma · {first['lighting_mode']} · {gain_text}×"
        def brightness(key):
            value = first[key]
            return "Yok" if value is None else f"{value:.1f}".replace(".", ",")

        analysis = ttk.Frame(self.preview, style="Card.TFrame", padding=(12, 6))
        analysis.grid(row=0, column=0, columnspan=len(results)+1, sticky="ew", pady=(0, 7), padx=(0, 5))
        readings = (f"Parlaklık (0–255)     Girdi  {brightness('brightness_before')}     ·     "
                    f"Referans  {brightness('brightness_reference')}     ·     Sonuç  {brightness('brightness_after')}")
        ttk.Label(analysis, text=readings, style="Card.TLabel").pack(anchor="w")
        ttk.Label(analysis, text=first["lighting_reason"], style="CardMuted.TLabel").pack(anchor="w")
        if first["quality"]:
            ttk.Label(analysis, text="Girdi uyarısı · " + first["quality"], wraplength=520,
                      style="Card.TLabel", foreground="#FFCB83").pack(anchor="w")
        if first["scope"] == "Kontrol önerilir":
            ttk.Label(analysis, text="Kategori belirsiz · Ürünü elle doğrulayın. Kusur da bu uyarıyı tetikleyebilir.",
                      style="Card.TLabel", foreground="#FFCB83", wraplength=520).pack(anchor="w")
        can_focus = all(entry[3] is not None for entry in results)
        selection = self.mask_view
        if first.get("mask_policy"):
            selection = self.fast_view
            if not keep_view:
                selection.set(first["mask_policy"])
            message = f"Hızlı otomatik · {first['category']} → {first['model']} · Önerilen maske {first['mask_policy']}"
            ttk.Label(analysis, text=message, style="CardTitle.TLabel", wraplength=520).pack(anchor="w")
        view = selection.get() if can_focus else "Standart"
        combined = agreement_image(results[0][2], results[1][2]) if len(results) == 2 else None
        if combined is not None:
            region = self.region_view.get()
            options = ("Renkli", "Birleşim", "Kesişim") + (("Katmanlı",) if can_focus else ())
            if first.get("category_mask"):
                ttk.Label(analysis, text="Kategori maskesi · " + first["category_mask"],
                          style="Card.TLabel", wraplength=520).pack(anchor="w")
            if getattr(results, "region", None) is not None:
                options += ("Kategori",)
                if not keep_view:
                    region = "Kategori"
                    self.region_view.set(region)
            if region not in options:
                region = "Renkli"
                self.region_view.set(region)
            if region == "Kategori":
                combined = results.region
            elif region == "Katmanlı":
                a,b = results
                combined = Image.fromarray(PALETTE[layers(a[2],b[2],a[3][1],b[3][1])])
            elif region != "Renkli":
                white = np.asarray(combined)
                selected = white.any(axis=2) if region == "Birleşim" else (white == 255).all(axis=2)
                combined = Image.fromarray(selected.astype(np.uint8) * 255)
            bar = ttk.Frame(analysis, style="Card.TFrame")
            bar.pack(fill="x", pady=3)
            message = "VEYA · " + first["ensemble_or"]
            message += " · Kararlar farklı, kontrol edin" if first["review"] == "Evet" else " · İki model aynı fikirde"
            ttk.Label(bar, text=message, style="CardTitle.TLabel").pack(side="left")
            select = ttk.Combobox(bar, textvariable=self.region_view, state="readonly", width=10,
                                  values=options)
            select.pack(side="right")
            select.bind("<<ComboboxSelected>>", lambda _: self.show_result(keep_view=True))
            ttk.Label(bar, text="Ortak harita  ", style="CardMuted.TLabel").pack(side="right")
            ttk.Label(analysis, text="Tek bir modelin uyarısı kusur kararı için yeterli. Yanlış alarm artabilir.",
                      style="CardMuted.TLabel", wraplength=520).pack(anchor="w")
        if can_focus:
            switch = ttk.Frame(analysis, style="Card.TFrame")
            switch.pack(fill="x", pady=(4, 0))
            ttk.Label(switch, text="Maske", style="Card.TLabel").pack(side="left", padx=(0, 6))
            picker = ttk.Combobox(switch, textvariable=selection, state="readonly", width=11,
                                  values=("Birlikte", "Standart", "Odaklı"))
            picker.pack(side="left")
            picker.bind("<<ComboboxSelected>>", lambda _: self.show_result(keep_view=True))
            hint = {"Birlikte": "Beyaz odaklı alan, gri ise standart maskenin kalanıdır.",
                    "Standart": "Beyaz alan piksel eşiğini aşan tüm bölgelerdir.",
                    "Odaklı": "Dar görünüm bazı kusur alanlarını dışarıda bırakabilir."}[view]
            ttk.Label(switch, text=hint, style="CardMuted.TLabel", wraplength=350).pack(side="left", padx=8)
        groups = [("Girdi", first["category"], (first["known_decision"] or "Yüklenen görüntü") + "\n" + exposure, None,
                   source, truth, "Orijinal görüntü", "Gerçek kusur maskesi")]
        for row, heat, mask, focused in results:
            if view == "Odaklı":
                heat, mask = focused
            elif view == "Birlikte":
                mask = Image.composite(focused[1], mask.point(lambda x: x * 0.42), focused[1])
            caption = {"Birlikte": "Standart ve odaklı maske", "Standart": "Eşik maskesi",
                       "Odaklı": "Odaklı maske"}[view]
            description = f"Skor {row['anomaly_score']:.5g} · Eşik {row['threshold']:.5g} · {row['inference_ms']:.0f} ms"
            groups.append((row["model"], row["run_id"], description, row["decision"],
                           heat, mask, "Anomali haritası", caption))
        for column, (title, subtitle, description, decision, image, mask, image_label, mask_label) in enumerate(groups):
            self.preview.columnconfigure(column, weight=1, uniform="result")
            panel = ttk.Frame(self.preview, style="Card.TFrame", padding=(12, 12))
            panel.grid(row=1, column=column, sticky="nsew", padx=(0 if column == 0 else 5, 5))
            heading = ttk.Frame(panel, style="Card.TFrame")
            heading.pack(fill="x")
            ttk.Label(heading, text=title, style="CardTitle.TLabel").pack(side="left")
            if decision:
                ttk.Label(heading, text=decision,
                          style="Normal.TLabel" if decision == "Normal" else "Defect.TLabel").pack(side="right")
            ttk.Label(panel, text=subtitle, style="CardMuted.TLabel").pack(anchor="w", pady=(2, 4))
            detail = ttk.Frame(panel, style="Card.TFrame", height=45)
            detail.pack(fill="x", pady=(0, 8))
            detail.pack_propagate(False)
            ttk.Label(detail, text=description, style="Card.TLabel", wraplength=205).pack(anchor="nw")
            pictures = [(image, image_label), (mask, mask_label)]
            if column == 0 and adjusted is not None:
                pictures.insert(1, (adjusted, f"Model girdisi · {gain_text}×"))
            if column == 0 and combined is not None:
                caption = "Katmanlı · Ortak ve odaklı alanlar" if region == "Katmanlı" else f"{region} · Standart maskeler"
                pictures.insert(1, (combined, first["category_mask"] if region == "Kategori" else caption))
            for picture, caption in pictures:
                if picture is None:
                    continue
                thumb = picture.copy()
                thumb.thumbnail((200 if len(groups) == 3 else 285, self.image_height),
                                Image.Resampling.NEAREST if picture is mask or picture is combined else Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(thumb)
                self.photos.append(photo)
                clickable = column == 0 and picture is image
                display = ttk.Label(panel, image=photo, style="Card.TLabel", cursor="hand2" if clickable else "")
                display.pack()
                label = ttk.Label(panel, text=caption, style="CardMuted.TLabel")
                label.pack(pady=(2, 8))
                if clickable:
                    lens = MapLens(source, display, photo, label, LENS_LEVELS[self.lens_level.get()])
                    controls = ttk.Frame(panel, style="Card.TFrame")
                    controls.pack(pady=(0, 8))
                    ttk.Label(controls, text="Yakınlaştırma", style="Card.TLabel").pack(side="left", padx=(0, 8))
                    levels = ttk.Combobox(controls, textvariable=self.lens_level, values=tuple(LENS_LEVELS),
                                          width=6, state="readonly")
                    levels.pack(side="left")
                    levels.bind("<<ComboboxSelected>>", lambda _: lens.set_factor(LENS_LEVELS[self.lens_level.get()]))

                    def enlarge(event=None):
                        self.open_zoom(path, lens.point)
                    display.bind("<Button-1>", enlarge)
                    ttk.Button(panel, text="Girdiyi büyüt", command=enlarge).pack(pady=(0, 8))
                    ttk.Label(panel, text="Harita veya maskede gezin.\nTıkla ve sabitle · Tekrar tıkla ve bırak",
                              style="CardMuted.TLabel", justify="center", wraplength=195).pack(pady=(0, 8))
                elif picture is combined:
                    lens.attach(display, thumb.size, "İki model")
                    if region == "Kategori":
                        ttk.Label(panel, text="Beyaz · Seçilen maske", style="Card.TLabel").pack()
                        continue
                    if region == "Katmanlı":
                        for color, text in [("#FF5566", "İki modelin ortak alanı"),
                                            ("#FF7E16", "Tek modelin odaklı alanı"),
                                            ("#FFDA32", "Kalan tek model alanı")]:
                            ttk.Label(panel, text="●  " + text, style="Card.TLabel", foreground=color).pack()
                        continue
                    if region != "Renkli":
                        key = "En az biri işaretledi" if region == "Birleşim" else "İkisi de işaretledi"
                        ttk.Label(panel, text="Beyaz · " + key, style="Card.TLabel").pack()
                        continue
                    for color, text in [("#FFFFFF", "İki model de işaretledi"),
                                        ("#45C0FF", "Yalnız EfficientAD"),
                                        ("#FFA23A", "Yalnız PatchCore")]:
                        ttk.Label(panel, text="●  " + text, style="Card.TLabel", foreground=color).pack()
                elif column:
                    lens.attach(display, thumb.size, title)
        ttk.Label(self.preview, text="Kırmızıdan sarıya renkler piksel eşiğini aşan bölgeleri gösterir. "
                  "Görüntü kararı ayrı bir eşik kullanır. Anomali skoru bir olasılık değildir.",
                  style="Muted.TLabel", wraplength=600).grid(row=2, column=0, columnspan=len(groups), sticky="w", pady=8)

    def open_zoom(self, path, point=None):
        try:
            image = open_upload(path)
            box = None
            if path == DEMO and DEMO_MASK.is_file():
                with Image.open(DEMO_MASK) as mask:
                    box = mask.convert("L").resize(image.size, Image.Resampling.NEAREST).getbbox()
            return ImageZoom(self.window, image, path.name, box, point, LENS_LEVELS[self.lens_level.get()])
        except (OSError, ValueError) as exc:
            messagebox.showerror("Görüntü açılamadı", str(exc), parent=self.window)

    def save_csv(self):
        if not self.history:
            messagebox.showinfo("Sonuç geçmişi", "Önce bir görüntüyü incele.", parent=self.window)
            return
        destination = filedialog.asksaveasfilename(parent=self.window, defaultextension=".csv",
                                                   initialfile="vqi-sonuclar.csv", filetypes=[("CSV", "*.csv")])
        if destination:
            try:
                with Path(destination).open("w", encoding="utf-8-sig", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=self.csv_columns)
                    writer.writeheader()
                    for row in self.history:
                        filename = row["filename"]
                        if filename[:1] in {"=", "+", "-", "@", "\t", "\r"}:
                            filename = "'" + filename
                        writer.writerow({**row, "filename": filename})
            except OSError as exc:
                messagebox.showerror("CSV kaydedilemedi", str(exc), parent=self.window)

    def close(self):
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.window.destroy()


class Desktop(ResearchDesktop):
    """Public desktop entry point. No editable model, threshold or routing settings."""

    mask_help = {
        "EfficientAD odaklı": "EfficientAD haritasında en belirgin bölgeleri beyaz gösterir.",
        "PatchCore odaklı": "PatchCore’un normal örneklerden en farklı bulduğu bölgeleri vurgular.",
        "Konumsal birleşim": "EfficientAD ve PatchCore bu konumda normalde görülen değişimi hesaba katar. İkisinin de şüpheli bulduğu alanlar öne çıkar.",
        "Üçlü birleşim": "EfficientAD, PatchCore ve DINOv2 haritalarını birleştirir. Üçünün de güçlü işaret verdiği alanlar öne çıkar.",
        "EfficientAD uyarlamalı": "Normal örnekleri ve bu görüntüdeki skor dağılımını kullanarak beyaz alanın sınırını belirler.",
        "DINOv2 komşuluk": "Görüntü parçalarını hafızadaki en benzer normal parçalarla karşılaştırır. Büyük farkları beyaz gösterir.",
    }

    columns = {
        "filename": ("Görüntü", "Her inceleme bir satırdır. Aynı dosya tekrar incelenebilir."),
        "category": ("Kategori", "Otomatik tanınan ürün veya doku."),
        "category_score_uncalibrated": ("Kategori güveni", "ResNet18’in seçilen kategoriye verdiği ham skor. Kusur olasılığı veya doğruluk oranı değildir."),
        "ensemble_or": ("Nihai sonuç", "En az bir model kusur bulursa Kusurlu, ikisi de normal derse Normal."),
        "review": ("Gözden geçir", "Evet, modeller farklı karar verdiği için görüntüyü kontrol etmeniz önerilir."),
        "ead_decision": ("EfficientAD", "EfficientAD skorunun kendi eşiğine göre verdiği karar."),
        "ead_anomaly_score": ("EfficientAD skoru", "EfficientAD anomali skoru. Olasılık değildir."),
        "ead_threshold": ("EfficientAD eşiği", "EfficientAD skoru bu değeri aşarsa kusur bildirir."),
        "pc_decision": ("PatchCore", "PatchCore skorunun kendi eşiğine göre verdiği karar."),
        "pc_anomaly_score": ("PatchCore skoru", "PatchCore anomali skoru. EfficientAD ile ölçeği farklıdır."),
        "pc_threshold": ("PatchCore eşiği", "PatchCore skoru bu değeri aşarsa kusur bildirir."),
        "category_mask": ("Maske yöntemi", "Beyaz bölgeyi çizen yöntem. Kategoriye göre otomatik seçilir ve kararı değiştirmez."),
    }
    csv_columns = (*columns, "scope", "inspection_id", "classifier_run_id",
                   *(f"{prefix}_{key}" for prefix in ("ead", "pc")
                     for key in ("inference_ms", "run_id")))

    @staticmethod
    def confidence_text(value):
        if value is None:
            return "Ölçülmedi"
        if .9999 < value < 1:
            return ">%99,99"
        return f"%{value * 100:.2f}".replace(".", ",")

    def history_value(self, key, value):
        if key == "category_score_uncalibrated":
            return self.confidence_text(value)
        return self.format_value(value)

    def build_history(self, parent):
        super().build_history(parent)
        self.summary = {}
        strip = ttk.Frame(parent, style="Side.TFrame", padding=(12, 8))
        strip.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        for i,(title,color) in enumerate((("İnceleme",TEXT),("Normal",ACCENT),
                                          ("Kusurlu","#FFACAA"),("Gözden geçir","#FFCB83"))):
            strip.columnconfigure(i,weight=1,uniform="summary")
            label=ttk.Label(strip,style="SideHeading.TLabel",foreground=color)
            label.grid(row=0,column=i,sticky="w")
            self.summary[title]=label
        self.update_summary()

    def update_summary(self):
        total=len(self.history)
        defects=sum(row["ensemble_or"]=="Kusurlu" for row in self.history)
        review=sum(row["review"]=="Evet" for row in self.history)
        for title,count in zip(self.summary,(total,total-defects,defects,review)):
            self.summary[title].configure(text=f"{title}  ·  {count}")

    def history_rows(self, results):
        models = {r["model"]: r for r, *_ in results}
        first = models["EfficientAD"]
        row = {k: first[k] for k in ("filename", "category", "ensemble_or", "review", "scope",
                                    "inspection_id", "category_score_uncalibrated", "classifier_run_id")}
        row["category_mask"] = first["category_mask"].removeprefix("İlk · ") or "Oluşturulamadı"
        for prefix, model in (("ead", first), ("pc", models["PatchCore"])):
            for key in ("decision", "anomaly_score", "threshold", "inference_ms", "run_id"):
                row[f"{prefix}_{key}"] = model[key]
        return [row]

    def init_options(self, window, models):
        self.devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        self.device = tk.StringVar(window, value=self.devices[-1])
        self.ready = bool(models.available["compare"].get(REFERENCE))

    def build_settings(self, window, models, screen_height):
        window.columnconfigure(0, weight=0)

    def build_actions(self, toolbar):
        self.choose_button.pack(side="left", padx=(0, 8))
        self.inspect_button.pack(side="left")
        self.device_picker = ttk.Combobox(toolbar, values=self.devices, textvariable=self.device,
                                          state="readonly", width=9)
        self.device_picker.pack(side="right")
        ttk.Label(toolbar, text="Cihaz", style="Muted.TLabel").pack(side="right", padx=8)

    def inspection_options(self):
        return "compare", REFERENCE, None, self.device.get(), ("Kapalı", 1.0), "first"

    def update_controls(self):
        self.update_options()
        if not self.ready:
            self.status.configure(text="Yerel modeller eksik veya uyumsuz. İnceleme başlatılamıyor.")

    def update_options(self):
        active = self.ready and not self.busy
        self.choose_button.state(["!disabled"] if active else ["disabled"])
        self.inspect_button.state(["!disabled"] if active and self.paths else ["disabled"])
        self.device_picker.configure(state="readonly" if active else "disabled")

    def show_result(self, keep_view=False):
        self.clear_preview()
        index = self.result_picker.current()
        if index < 0:
            self.preview.columnconfigure(0, weight=1)
            box = ttk.Frame(self.preview, style="Card.TFrame", padding=30)
            box.grid(sticky="ew")
            ttk.Label(box, text="İncelemek için görüntü seçin", style="CardTitle.TLabel").pack(anchor="w")
            ttk.Label(box, text="Bir veya birkaç fotoğraf seçip İncele’ye basın. Ürün kategorisi otomatik tanınır.",
                      style="CardMuted.TLabel", wraplength=650).pack(anchor="w", pady=8)
            return
        path, source, truth, rows, _ = self.results[index]
        first = rows[0][0]
        verdict = first["ensemble_or"]
        bar = ttk.Frame(self.preview, style="Card.TFrame", padding=(16, 10))
        bar.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 10))
        ttk.Label(bar, text=f"{first['category']}  ·  {verdict}", style="CardTitle.TLabel",
                  foreground=ACCENT if verdict=="Normal" else "#FFACAA").pack(anchor="w")
        ttk.Label(bar, text="Kategori güveni  " + self.confidence_text(first["category_score_uncalibrated"]),
                  style="CardMuted.TLabel").pack(anchor="w", pady=(2, 0))
        alerts = []
        if first["review"] == "Evet":
            alerts.append("Modeller farklı karar verdi. İşaretli bölgeyi kontrol edin.")
        if rows.region is None:
            alerts.append("Kategori maskesi oluşturulamadı. Yerel maske dosyalarını kontrol edin.")
        for alert in alerts:
            ttk.Label(bar, text=alert, style="Card.TLabel", foreground="#FFCB83",
                      wraplength=790).pack(anchor="w", pady=2)
        ttk.Label(bar, text="En az bir model kusur gördüğünde ortak karar Kusurlu olur.",
                  style="CardMuted.TLabel").pack(anchor="w", pady=(3, 0))

        a,b = rows
        layered = None
        if a[3] is not None and b[3] is not None:
            layered = Image.fromarray(PALETTE[layers(a[2], b[2], a[3][1], b[3][1])])

        def panel(row, col, title):
            self.preview.columnconfigure(col, weight=1, uniform="result")
            frame = ttk.Frame(self.preview, style="Card.TFrame", padding=12)
            frame.grid(row=row, column=col, sticky="nsew", padx=4, pady=4)
            ttk.Label(frame, text=title, style="CardTitle.TLabel").pack(anchor="w")
            return frame

        def picture(frame, image, caption, kind, size=265):
            if image is None:
                ttk.Label(frame, text="Görüntü oluşturulamadı", style="CardMuted.TLabel").pack(pady=30)
                return
            thumb = image.copy()
            thumb.thumbnail((size, self.image_height), Image.Resampling.NEAREST if kind=="mask"
                            else Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(thumb)
            self.photos.append(photo)
            widget = ttk.Label(frame, image=photo, style="Card.TLabel")
            widget.pack(pady=(10, 5))
            label = ttk.Label(frame, text=caption, style="CardMuted.TLabel", wraplength=245)
            label.pack(pady=4)
            if kind=="source":
                return MapLens(source, widget, photo, label, 2), widget
            lens.attach(widget, thumb.size, caption)

        original = panel(1, 0, "Girdi")
        lens, widget = picture(original, source, "Orijinal görüntü", "source")
        widget.configure(cursor="hand2")
        widget.bind("<Button-1>", lambda _: self.open_zoom(path, lens.point))
        ttk.Button(original, text="Girdiyi büyüt", command=lambda: self.open_zoom(path, lens.point)).pack(pady=5)
        mask = panel(1, 1, "Kusur konumu")
        picture(mask, rows.region, "Beyaz alan · Kategori maskesi", "mask")
        ttk.Label(mask, text="Maske üzerinde gezinerek girdiyi yakınlaştırın. Tıklayarak noktayı sabitleyin.",
                  style="CardMuted.TLabel", wraplength=245).pack(pady=5)
        color = panel(1, 2, "Katmanlı harita")
        picture(color, layered, "İki modelin işaretlediği alanlar", "mask")
        if layered is not None:
            for shade, text in [("#FF5566","İki modelin ortak alanı"),("#FF7E16","Tek modelin odaklı alanı"),
                                ("#FFDA32","Kalan tek model alanı")]:
                ttk.Label(color,text="●  "+text,style="Card.TLabel",foreground=shade).pack(anchor="w")
        for col,(row, heat, _, _) in enumerate(rows):
            frame = panel(2, col, row["model"]+" · "+row["decision"])
            picture(frame, heat, row["model"]+" anomali haritası", "heat", 205)
            ttk.Label(frame,text=f"Skor {row['anomaly_score']:.4f} · Eşik {row['threshold']:.4f}",
                      style="CardMuted.TLabel").pack()
        info = panel(2, 2, "İnceleme bilgisi")
        method = first["category_mask"].removeprefix("İlk · ")
        if rows.region is not None and method in self.mask_help:
            ttk.Label(info, text=method, style="Normal.TLabel").pack(anchor="w", pady=(10, 4))
            ttk.Label(info, text=self.mask_help[method], style="Card.TLabel",
                      wraplength=245).pack(anchor="w")
        ttk.Label(info, text="Anomali skoru olasılık değildir. Her model kendi eşiğini kullanır. "
                  "Renkler işaretlenen alanların örtüşmesini gösterir.",
                  style="CardMuted.TLabel",wraplength=245).pack(anchor="w", pady=12)
        if truth is not None:
            picture(info, truth, "Gerçek kusur maskesi", "mask", 180)


def main():
    torch.set_num_threads(4)
    window = tk.Tk()
    try:
        Desktop(window, LocalModels())
    except (OSError, ValueError, KeyError, tk.TclError) as exc:
        messagebox.showerror("Visual Quality Inspector açılamadı", str(exc), parent=window)
        window.destroy()
        raise
    window.update_idletasks()
    logs = ROOT / "logs"
    try:
        logs.mkdir(exist_ok=True)
        (logs / "desktop-ready.json").write_text(json.dumps({
            "pid": os.getpid(), "title": window.title(), "visible": bool(window.winfo_viewable()),
        }), encoding="utf-8")
    except OSError:
        pass
    window.mainloop()


if __name__ == "__main__":
    main()

