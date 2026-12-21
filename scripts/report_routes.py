"""Offline audit of fixed choices using archived predictions. No fitting."""
import json
from pathlib import Path
from statistics import mean
from html import escape

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def read(p):
    return json.loads(p.read_text("utf8"))


def table(headers, rows):
    def cells(tag, values):
        return "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values) + "</tr>"
    return "<table>" + cells("th", headers) + "".join(cells("td", row) for row in rows) + "</table>"


def pct(x):
    return f"{100*x:.2f}".replace(".", ",")


def main():
    cfg = read(ROOT/"configs/fast_routes.json")
    labels = {r["id"]: r["name_tr"] for r in read(ROOT/"configs/categories.json")["categories"]}
    routes = cfg["routes"]
    assert len(routes) == 15 and labels.keys() == routes.keys()
    masks = read(R/"focus-retest.json")
    assert masks["config_sha256"] == cfg["focus_hash"]
    archives = {"efficientad": read(R/"efficientad-70k-01-efficientad.json"),
                "patchcore": read(R/"full-01-patchcore.json")}
    data = {}
    for k,a in archives.items():
        assert a["split_sha256"] == cfg["split"]
        assert masks["models"][k]["decision_differences_vs_archive"] == 0
        data[k] = a["automatic"]
    def identity(k):
        rows = data[k]["rows"]
        assert len(rows) == len({r["path"] for r in rows}) == 1725
        assert all(r["predicted_category"] == r["actual_category"] == r["routed_category"] for r in rows)
        return {(r["path"], r["actual_category"], r["defect"]) for r in rows}
    assert identity("efficientad") == identity("patchcore")
    names = dict(efficientad="EfficientAD 70K", patchcore="PatchCore", fast="Hızlı otomatik")
    val = read(R/"route-validation.json")
    summary, details, control = [], [], []
    for mode, name in names.items():
        points, held = [], []
        tp = fp = 0
        for cat, rule in routes.items():
            k = rule["kind"] if mode == "fast" else mode
            idx = int(mode == "fast" and rule["mask"] == "focus")
            mask = "Odaklı" if idx else "Standart"
            rows = [r for r in data[k]["rows"] if r["actual_category"] == cat]
            metrics = data[k]["categories"][cat]
            assert len(rows) == metrics["count"]
            hits = sum(r["defect"] and r["prediction"] for r in rows)
            false = sum(not r["defect"] and r["prediction"] for r in rows)
            missed = sum(r["defect"] for r in rows)-hits
            tp += hits
            fp += false
            point = [metrics[m] for m in ("image_accuracy","image_f1","image_auroc","pixel_auroc_256")]
            assert abs(point[0]-(1-(missed+false)/len(rows))) < 1e-7
            point += masks["models"][k]["categories"][cat][idx]
            points.append(point)
            h = val[cat]["hold"][k]
            held.append([h["balanced"],h["f1"],h["auc"],h[rule["mask"] if mode=="fast" else "standard"]["dice"]])
            if mode == "fast":
                details.append([labels[cat], names[k], mask, len(rows), missed, false, *map(pct,point)])
        avg = list(map(mean,zip(*points)))
        summary.append([name,1258-tp,fp,*map(pct,[(tp+467-fp)/1725, tp/(tp+fp),tp/1258,
                                                 2*tp/(tp+fp+1258),*avg])])
        control.append([name,*map(pct,map(mean,zip(*held)))])
    print(summary,control,flush=True)
    metrics = ["Doğruluk","F1","Görüntü AUROC","Piksel AUROC","Dice","IoU","Piksel duyarlılığı","Piksel kesinliği"]
    body = """<!doctype html><html lang="tr"><meta charset="utf-8"><title>VQI · Kategoriye göre seçim</title>
    <style>body{margin:3% 4%;font:16px system-ui;color:#163246;background:#f6fafc}
    table{background:white;border-collapse:collapse;font-size:14px;width:100%}td,th{padding:9px;text-align:right}
    td:first-child,th:first-child{text-align:left;white-space:nowrap}th{background:#183656;color:white}
    tr:nth-child(odd){background:#e1f3ef}p{line-height:1.55;max-width:100ch}</style>
    <h1>Hızlı otomatik · 15 kategori</h1>
    <p>ResNet18 kategoriyi bulur. Sabit tablo bir anomali modeli ve ilk maske görünümünü seçer.
    Seçim için TRAIN doğrulamasından 546 yapay kusur ve normal eşleri kullanıldı.
    Odaklı maske daha az alan gösterebilir. Görüntü kararını değiştirmez.</p>
    <h2>Yapay kusurlu kontrol · 534 çift</h2>
    <p>178 farklı kaynak görüntü. Seçimde kullanılmadı. Önceki eşik kalibrasyonuyla ortak kaynaklar var.
    Tüm değerler 15 kategorinin eşit ağırlıklı ortalaması, yüzde.</p>"""
    body += table(["Yöntem","Dengeli doğruluk","F1","AUROC","Dice"],control)
    body += """<h2>Arşivden yeniden hesaplanan sonuçlar · 1.725 görüntü</h2>
    <p>MVTec AD ikincil değerlendirme. 1.258 kusurlu ve 467 normal. Her iki arşivde de kategori 1.725 kez doğru.
    Aydınlatma kapalı. İlk dört yüzde tüm görüntülerden, sonraki sekiz yüzde kategorilerin aritmetik ortalamasından.
    Dice ve IoU kusurlu görüntülerde hesaplandı. Aynı test daha önce görüldü. Yeni bağımsız başarı tahmini değildir.</p>"""
    body += table(["Yöntem","Kaçan","Yanlış alarm","Doğruluk","Kesinlik","Duyarlılık","F1",*["Makro "+x for x in metrics]],summary)
    body += "<h2>Hızlı otomatik · Seçilen yol ve sonuçları (%)</h2>"
    body += table(["Ürün","Model","Maske","Adet","Kaçan","Yanlış alarm",*metrics],details)
    views = []
    for mode, name in names.items():
        for idx, label in enumerate(("Standart", "Odaklı")):
            values = [masks["models"][rule["kind"] if mode=="fast" else mode]["categories"][cat][idx]
                      for cat,rule in routes.items()]
            views.append([name,label,*map(pct,map(mean,zip(*values)))])
    print(views,flush=True)
    body += """<h2>Aynı kararlar, farklı maske görünümleri</h2>
    <p>Her satırda 15 kategoriye aynı görünüm uygulanır. Odaklı görünüm daralınca
    gerçek kusurun bir kısmı kaybolabilir. Piksel duyarlılığı bu kaybı gösterir.
    Birlikte görünümü iki sınırı da gösterir.</p>"""
    body += table(["Yöntem","Görünüm",*metrics[-4:]],views)
    wide = []
    for tag,label in [("wide_resnet50_2","48 / kategori"),("wide-all","Tüm eğitim")]:
        w = read(R/f"nine/secondary-{tag}.json")["summary"]
        wide.append([label,1258-w["tp"],w["fp"],*map(pct,[w["accuracy"],w["f1"],*w["macro"][:2]])])
    body += "<h2>W50 · Bilinen kategori, 512 referans vektörü</h2>"
    body += table(["Kaynak","Kaçan","Yanlış alarm","Doğruluk","F1","Dice","IoU"],wide)
    speed = read(R/"fast-latency.json")
    body += f"<h2>Sıcak çalışma · {escape(speed['device'])}</h2><p>15 doğrulama görüntüsü × 3 tekrar. Dosya okuma, kategori, çıkarım ve önizleme dahil. İlk yükleme ve pencere çizimi hariç.</p>"
    body += table(["Yol","Medyan (ms)","P95 (ms)"],[[label,*[round(v,1) for v in speed["median_p95_ms"][key]]]
                  for key,label in [("fast","Hızlı otomatik"),("single","Aynı model elle"),("compare","İkisi yan yana")]])
    out = ROOT/"deliverables/VQI-hizli-akis.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(body+"</html>", "utf8")
    print(out)


if __name__ == "__main__":
    main()
