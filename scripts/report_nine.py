"""Create the local nine-experiment comparison from recorded metrics."""
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(key):
    return json.loads((ROOT/"results"/(key+".json")).read_text("utf8"))


def pct(x):
    return f"{100*x:.2f}".replace(".",",")+"%"


def table(headers,rows):
    return "<section><table><tr>"+"".join(f"<th>{escape(x)}</th>" for x in headers)+"</tr>"+"".join(
        "<tr>"+"".join(f"<td>{escape(str(x))}</td>" for x in row)+"</tr>" for row in rows)+"</table></section>"


def main():
    web = ["""<!doctype html><html lang="tr"><meta charset="utf-8"><title>VQI · Dokuz deney</title>
<style>body{background:#101925;color:#edf5ff;font:16px/1.55 system-ui;margin:4%;max-width:1140px}h1,h2{color:#79e4ca}
h2{margin-top:36px}b{color:#ffd284}section{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:right;border-bottom:1px solid #354458;white-space:nowrap}
tr:nth-child(even){background:#192b40}td:first-child,th:first-child{text-align:left}
tr:hover{background:#28465e}p{max-width:950px}details{margin:12px}summary{cursor:pointer;color:#93d1ff}</style>
<h1>Visual Quality Inspector · Dokuz deney</h1>
<p>Yerel ölçümler · 15 kategori · 22 Aralık 2026. <b>Uygulama mevcut EfficientAD 70k ve PatchCore full-01 kararlarını koruyor.</b> Kalite, kapsam ve uyuşmazlık uyarıları incelemeye yardımcı olur. Hiçbir ürün bu uyarılar nedeniyle otomatik elenmez.</p>
<h2>Gerçek ürünler · Tekrarlanan ölçüm</h2>
<p>1.258 kusurlu, 467 normal görüntü. Görüntü F1 kusur sınıfı için tüm dosyalardan hesaplandı. Resmî test daha önce de kullanıldı. Yeni deneylerin sonuçları bağımsız bir test sayılmaz. Deney eşikleri TRAIN doğrulamasından gelir.</p>"""]
    orig=[read(f)["oracle"] for f in ("efficientad-70k-01-efficientad","full-01-patchcore")]
    vote=read("nine/vote-retest")
    masks=read("region-agreement")
    exp=[read("nine/secondary-"+k) for k in ("unet","resnet18","wide_resnet50_2")]
    names=["EfficientAD 70k","PatchCore full-01","U-Net","ResNet18 · 48 fotoğraf","WideResNet50 · 48 fotoğraf"]
    for trial in exp:
        assert sum(c["n"] for c in trial["categories"].values())==1258
    decisions=[]
    def add(label,tp,fp):
        decisions.append([label,tp,1258-tp,fp,pct((tp+467-fp)/1725),pct(2*tp/(1258+tp+fp)),pct(tp/1258)])
    for name,d in zip(names,orig):
        add(name,sum(r["prediction"] and r["defect"] for r in d["rows"]),
            sum(r["prediction"] and not r["defect"] for r in d["rows"]))
    for k,label in [("pc","PatchCore q99"),("binary","Birleşik minimum")]:
        add(label,vote[f"defect {k} positive"],vote[f"good {k} positive"])
    for name,d in zip(names[3:],exp[1:]):
        add(name,d["summary"]["tp"],d["summary"]["fp"])
    web.append(table(["Yöntem","Yakalanan","Kaçan","Yanlış alarm","Doğruluk","F1","Yakalama"],decisions))
    web.append("<h2>Kusur yerini bulma</h2><p>Makro ortalamalar. İlk dört oran kusurlu fotoğraflara aittir. Son sütun normal fotoğraflarda işaretlenen alanı verir. Boş eşleşme, maskenin gerçek kusurla hiç örtüşmediği görüntü sayısıdır.</p>")
    def mask_table(cat=None):
        rows=[]
        for i,name in enumerate(names):
            if i<2:
                vals=masks["categories"][cat]["metrics"][i] if cat else masks["macro"][i]
                missed=sum(r["scores"][i][0]==0 for r in masks["rows"] if not cat or r["path"].startswith(cat+"/"))
                area=masks["categories"][cat]["normal_area"][i] if cat else masks["normal_area_macro"][i]
            else:
                r=exp[i-2]["categories"][cat] if cat else exp[i-2]["summary"]
                vals=r["metrics" if cat else "macro"]
                missed,area=r["missed"],r["normal_area"]
            rows.append([name,*map(pct,vals),missed,pct(area)])
        return table(["Maske","Dice","IoU","Yakalama","Kesinlik","Boş eşleşme","Normal alan"],rows)
    web.append(mask_table())
    for c in json.loads((ROOT/"configs/categories.json").read_text("utf8"))["categories"]:
        web.append("<details><summary>"+escape(c["name_tr"])+"</summary>"+mask_table(c["id"])+"</details>")
    web.append("""<h2>Dokuz adımın özeti</h2>
<ol><li>Deri normal parlaklık medyanı doğrulamada 74,57, testte 86,77. Bu gözlem tek başına nedeni ispatlamaz.</li>
<li>Kalibrasyon ve 3. adımda birleştirme için kolay yapay kusurlarda alınan kazanımlar gerçek ürünlere taşınmadı.</li>
<li>İki orijinal modelin kararları farklı olduğunda masaüstünde elle inceleme uyarısı yer alır.</li>
<li>Otomatik ışık düzeltmesi karanlıkta fayda sağladı. Parlaklık ve bulanıklıkta kalan hatalar aşağıda.</li>
<li>Örtüşen dört bölgeyle inceleme pilotta yanlış alarmları artırdı.</li>
<li>Görüntü kalite uyarısı 178 temiz kontrolden hiçbirini işaretlemedi. Yapay gürültüde 135 ve parlaklıkta 165 uyarı verdi.</li>
<li>Kapsam uyarısı Fashion-MNIST 400/400, temiz kontrol 18/360, gerçek kusur 269/1258. Otomatik ret yok.</li>
<li>U-Net 12 dönem ve 900 adım eğitildi. Sentetik kontrolde Dice %80,02. Gerçek ürünlerdeki aktarım kaybı yukarıda.</li>
<li>İki yeni PatchCore kurulumu kategori başına aynı 48 fotoğraf ve 512 vektörle karşılaştırıldı. Mevcut full-01 farklı bütçeye sahip.</li></ol>
<h2>Yapay kusur deneyleri</h2><p>Her normal görüntü aynı kaynaktan üretilen bir yapay kusurla eşleştirildi. Her sütun kendi deneyindeki örnek sayısına göre okunmalıdır.</p>""")
    for k in ("stress","tiles","fusion"):
        result=read("nine/"+k)
        if k=="fusion":
            result={"Birleştirme":result["hold"]}
        rows=[]
        for method, entries in result.items():
            for condition,v in entries.items():
                rows.append([method,condition,v["n"],v["fp"],v["n"]-v["tp"],pct(v["balanced"]),pct(v["f1"])])
        web.append(table(["Yöntem","Koşul","Çift","Yanlış alarm","Kaçan","Dengeli doğruluk","F1"],rows))
    dest=ROOT/"deliverables/VQI-dokuz-deney.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("".join(web)+"</html>",encoding="utf8")
    print(dest,decisions)


if __name__=="__main__":
    main()
