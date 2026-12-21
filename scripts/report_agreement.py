"""Offline summary of all pre-specified masks. No ranking-based selection."""
from pathlib import Path
import json
from html import escape

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / name).read_text("utf8"))


def pct(x):
    return f"{x*100:.2f}".replace(".", ",") if x is not None else "—"


def main():
    data = load("results/region-agreement.json")
    focus = load("results/focus-retest.json")["models"]
    labels = {x["id"]: x["name_tr"] for x in load("configs/categories.json")["categories"]}
    assert set(labels) == set(data["categories"])
    assert data["names"] == ["efficientad", "patchcore", "intersection", "union"]
    assert len(data["rows"]) == 1258
    for r in data["rows"]:
        a, b, common, union = r["scores"]
        assert common[2] <= min(a[2], b[2]) and union[2] >= max(a[2], b[2])
    for i,key in enumerate(data["names"][:2]):
        for cat in labels:
            old = focus[key]["categories"][cat][0]
            new = data["categories"][cat]["metrics"][i]
            assert max(abs(a-b) for a,b in zip(old,new)) < 0.001
    parts = ["""<!doctype html><html lang="tr"><meta charset="utf-8"><title>VQI · Maske analizi</title>
<style>body{background:#101926;color:#ecf2f8;font:16px system-ui;margin:4%;max-width:1120px}h1,h2{color:#85e4d0}p{max-width:880px;line-height:1.55}
table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse}
td,th{padding:9px;text-align:right;border-bottom:1px solid #44536a}
td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#1b2838}
details{margin:16px auto}summary{cursor:pointer;color:#a4deff}b{color:#ffcf82}
@media print{body,h1,h2,summary,b{color:black;background:white}details{break-inside:avoid}}</style>
<h1>Kusur maskeleri · 15 kategori</h1>
<p>İki modelin standart maskelerinde <b>ortak alan</b> ikisinin de işaretlediği piksellerdir. <b>Tüm alan</b> en az bir modelin işaretlediği piksellerdir. Bu bölgeler tek ekranda farklı renklerle görülebilir. Satırlar ayrı ayrı ölçülmüştür.</p>
<p>Gerçek kategori, aydınlatma kapalı, 256 × 256 çözünürlük. MVTec AD üzerinde 1.258 kusurlu ve 467 normal fotoğrafla tekrarlanan değerlendirme. Sonuçlar ürün kararını değiştirmez.</p>"""]
    for cat in [None,*labels]:
        if cat:
            parts.append("<details><summary>"+escape(labels[cat])+"</summary>")
            record = data["categories"][cat]
            scores, area = record["metrics"], record["normal_area"]
            misses = [sum(1 for r in data["rows"] if r["path"].startswith(cat+"/") and r["scores"][i][0]==0) for i in range(4)]
        else:
            parts.append("<h2>Kategori ortalaması</h2>")
            scores, area, misses = data["macro"], data["normal_area_macro"], data["missed"]
        parts.append("<table><tr><th>Maske</th><th>Dice %</th><th>IoU %</th><th>Yakalama %</th><th>Kesinlik %</th><th>Boş eşleşme (adet)</th><th>Normalde alan %</th></tr>")
        def add(name, vals, miss, normal):
            parts.append("<tr><td>"+name+"</td>"+"".join("<td>"+pct(x)+"</td>" for x in vals)+f"<td>{miss}</td><td>{pct(normal)}</td></tr>")
        for i,name in enumerate(["EfficientAD 70k", "PatchCore", "Ortak alan", "Tüm alan"]):
            add(name, scores[i], misses[i], area[i])
            if i<2:
                f = focus[data["names"][i]]
                m = f["categories"][cat][1] if cat else f["macro"][1]
                n = sum(1 for r in f["rows"] if (not cat or r["path"].startswith(cat+"/")) and r["focus"][0]==0)
                add(name+" · Odaklı", m, n, None)
        parts.append("</table>")
        if cat:
            parts.append("</details>")
        else:
            parts.append("""<p>Yakalama gerçek kusur piksellerinin ne kadarının bulunduğunu, kesinlik işaretli piksellerin ne kadarının doğru olduğunu ölçer. Boş eşleşme gerçek kusurla hiç örtüşmeyen maskelerin sayısıdır. Normalde alan normal fotoğrafların ortalama işaretlenen yüzdesidir. Önceki odaklı maske deneyinde bu oran ölçülmedi.</p><h2>Kategorilere göre ayrıntılar</h2>""")
    dest = ROOT / "deliverables/VQI-maske-analizi.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("".join(parts)+"</html>",encoding="utf8")
    print(dest, len(data["rows"]))


if __name__ == "__main__":
    main()
