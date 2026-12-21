"""Render the archived paired mask comparison without touching model weights."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT/path).read_text("utf8"))


def pct(x):
    return f"{100*x:.2f}".replace(".", ",")


def row(title, pair):
    cells = [f"<th>{title}</th>"]
    for a, b in zip(*pair):
        delta = b - a
        style = "gain" if delta > 0 else "loss" if delta < 0 else ""
        cells.append(f'<td>{pct(a)} → <b>{pct(b)}</b> <span class="{style}">{delta*100:+.2f}</span></td>'.replace(".", ","))
    return "<tr>" + "".join(cells) + "</tr>"


def main():
    report = read("results/focus-retest.json")
    labels = {c["id"]: c["name_tr"] for c in read("configs/categories.json")["categories"]}
    html = """<!doctype html><html lang="tr"><meta charset="utf-8"><title>VQI · Maske değerlendirmesi</title>
<style>body{font:15px system-ui;color:#e9effc;background:#101927;margin:3%}section{overflow:auto}
h1,h2{color:#7ee6cf}p{max-width:950px;line-height:1.6;color:#c7d5ee}
table{border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:9px 12px;text-align:left;border-bottom:1px solid #34475f}
tr:nth-child(odd){background:#19293e}tr:hover{background:#263b53}span{font-size:13px;margin-left:6px}
.gain{color:#72edbf}.loss{color:#ffa99f}b{color:white}
@media print{body,td,th,b,p,h1,h2{background:white;color:black}body{font-size:10px}td,th{padding:4px}section{overflow:visible}article{break-inside:avoid}}</style>
<h1>Maske karşılaştırması</h1>
<p>Standart → Odaklı · Sonuçlar yüzde, sağdaki farklar yüzde puan. Her iki yöntem aynı anomali haritasını kullanır. MVTec AD testindeki 1.258 kusurlu görüntü, 15 kategori, 256 × 256 piksel. Gerçek kategori biliniyor ve aydınlatma kapalı. Bu ölçüm daha önce kullanılan test kümesinde ikinci bir karşılaştırmadır.</p>
<p>Dice ve IoU gerçek kusurla örtüşmeyi ölçer. Yakalama, gerçek kusur piksellerinin ne kadarını işaretlediğimizi gösterir. Kesinlik, işaretlenen alanın ne kadarının gerçek kusur olduğunu gösterir. Boş tahmine sıfır kesinlik verildi. Makro satırında her kategori, toplu satırda her görüntü eşit ağırlıktadır.</p>"""
    for key, name in [("efficientad","EfficientAD 70k"), ("patchcore","PatchCore")]:
        model = report["models"][key]
        assert set(labels) == set(model["categories"]) and len(model["rows"]) == 1258
        a, b = model["missed_masks"]
        wins = sum(y[0] > x[0] for x,y in model["categories"].values())
        html += f"""<article><h2>{name}</h2><p>Dice artan kategori sayısı {wins}/15. Gerçek kusurla hiç örtüşmeyen maske sayısı {a} → {b}. Bu sayı ürün düzeyinde kaçırılan kusurları göstermez.</p>
<section><table><thead><tr><th>Kategori</th><th>Dice</th><th>IoU</th><th>Piksel yakalama</th><th>Piksel kesinliği</th></tr></thead><tbody>"""
        html += row("Makro", model["macro"]) + row("Toplu", model["pooled"])
        html += "".join(row(labels[k], v) for k,v in model["categories"].items())
        html += "</tbody></table></section></article>"
        print(key, wins, a,b, model["macro"], model["pooled"])
    html += """<p>Odaklı görünüm yalnız en güçlü bölgeleri vurgular ve ikincil kusurları kaçırabilir. Standart görünüm varsayılandır. Model başına tek katsayı normal TRAIN doğrulama görüntülerinden türetilen 120 yapay yama ile seçildi. Gerçek test sonucu seçimde kullanılmadı.</p></html>"""
    out = ROOT / "deliverables/VQI-maske-karsilastirma.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf8")


if __name__ == "__main__":
    main()
