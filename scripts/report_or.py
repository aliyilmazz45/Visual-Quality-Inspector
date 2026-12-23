"""Read-only paired audit of the original thresholds. No route or threshold selection."""
from statistics import mean
from sklearn.metrics import roc_auc_score
from report_routes import ROOT, R, read, table, pct
from vote import or_verdict


def metrics(rows):
    y, scores = zip(*rows)
    tp = sum(t and s > 1 for t,s in rows)
    fp = sum(not t and s > 1 for t,s in rows)
    fn = sum(y)-tp
    return [len(rows),tp,fn,fp,1-(fn+fp)/len(rows),tp/(tp+fp),tp/sum(y),
            2*tp/(2*tp+fp+fn),roc_auc_score(y,scores)]


def main():
    labels = {r["id"]:r["name_tr"] for r in read(ROOT/"configs/categories.json")["categories"]}
    cfg = read(ROOT/"configs/fast_routes.json")
    def archive(name):
        obj = read(R/(name+".json"))
        assert obj["split_sha256"] == cfg["split"]
        rows = obj["automatic"]["rows"]
        items = {r["path"]:r for r in rows}
        assert len(items) == len(rows) == 1725
        return items
    e = archive("efficientad-70k-01-efficientad")
    p = archive("full-01-patchcore")
    assert e.keys() == p.keys()
    modes = ["EfficientAD 70K","PatchCore","Hızlı otomatik","VEYA","VE","Eşit ortalama"]
    data = {name:{c:[] for c in labels} for name in modes}
    for key,a in e.items():
        b = p[key]
        cat = a["actual_category"]
        for row in (a,b):
            assert row["actual_category"] == row["predicted_category"] == row["routed_category"] == cat
            assert row["defect"] == a["defect"] and row["prediction"] == (row["score"]>1)
        x,y = a["score"], b["score"]
        verdict, check = or_verdict(a["prediction"], b["prediction"])
        assert (verdict=="Kusurlu") == (max(x,y)>1)
        assert (check=="Evet") == (min(x,y)<=1<max(x,y))
        fast = x if cfg["routes"][cat]["kind"]=="efficientad" else y
        for name,score in zip(modes,[x,y,fast,max(x,y),min(x,y),(x+y)/2]):
            data[name][cat].append((a["defect"],score))
    totals, detail = [], []
    for name, groups in data.items():
        all_rows = [pair for group in groups.values() for pair in group]
        stats = metrics(all_rows)
        assert stats[1]+stats[2] == 1258
        per = {c:metrics(rows) for c,rows in groups.items()}
        totals.append([name,*stats[:4],*map(pct,stats[4:8]),pct(mean(r[7] for r in per.values())),
                       pct(mean(r[8] for r in per.values()))])
        if name == "VEYA":
            assert stats[1:4] == [1234,24,106]
            for c,r in per.items():
                fast = metrics(data["Hızlı otomatik"][c])
                normal = r[0]-r[1]-r[2]
                detail.append([labels[c],*r[:4],*map(pct,r[4:]),normal,pct(r[3]/normal),fast[2],fast[3]])
    print(*totals,sep="\n")
    mask = read(R/"region-agreement.json")
    focus = read(R/"focus-retest.json")
    assert mask["config"] == focus["config_sha256"] == cfg["focus_hash"]
    assert mask["names"] == ["efficientad","patchcore","intersection","union"]
    masks = [[n,*map(pct,m)] for n,m in zip(["EfficientAD","PatchCore","Kesişim","Birleşim"],mask["macro"])]
    for kind in ("efficientad","patchcore"):
        masks.append([kind+" odaklı",*map(pct,focus["models"][kind]["macro"][1])])
    wide = []
    for run,n in [("wide_resnet50_2",720),("wide-all",2903)]:
        w = read(R/f"nine/secondary-{run}.json")["summary"]
        wide.append([n,1258-w["tp"],w["fp"],*map(pct,[w["accuracy"],w["f1"],*w["macro"]])])
    body = """<!doctype html><html lang="tr"><meta charset="utf-8"><title>VQI · VEYA karşılaştırması</title>
    <style>body{margin:4%;font:16px system-ui;color:#183449;background:#f4f8fa}
    p{max-width:95ch;line-height:1.6}table{border-collapse:collapse;background:white;width:100%;font-size:14px}
    td,th{padding:10px;text-align:right}td:first-child,th:first-child{text-align:left}
    th{background:#163854;color:white}tr:nth-child(odd){background:#e0f3f0}</style>
    <h1>İki modelden biri kusur görürse uyar</h1>
    <p>VEYA iki modeli de kullanır. Hızlı otomatiğe göre 58 ek kusur yakaladı ve 26 ek yanlış alarm verdi.
    Modeller ayrışırsa sonucu gözden geçirin. İki satır aynı inceleme kimliğini taşır.</p>
    <h2>Görüntü kararı · 1.258 kusurlu ve 467 normal</h2>
    <p>Aydınlatma kapalı. Daha önce incelenmiş resmî testin arşiv tahminleri. Bu karşılaştırma bağımsız doğrulama sağlamaz.
    Her skor kendi görüntü eşiğine bölündü. VEYA büyük oranı, VE küçük oranı, eşit ortalama iki oranın ortalamasını kullanır.
    Karar sınırı 1. AUROC sürekli oranların sıralamasını ölçer. VE ve VEYA eski deneysel eşikleri kullanmaz.
    Makro sütunlarda her kategori eşit ağırlıklıdır. Toplu F1 kusur sınıfına aittir. Oranlar yüzde.</p>"""
    fields = ["Adet","Yakalanan","Kaçan","Yanlış alarm","Doğruluk","Kesinlik","Recall","F1"]
    body += table(["Yöntem",*fields,"Makro F1","Makro AUROC"],totals)
    body += "<h2>VEYA · 15 kategoride sonuçlar</h2><p>Son iki sütun hızlı otomatik karşılaştırmasıdır.</p>"
    body += table(["Kategori",*fields,"AUROC","Normal adet","Yanlış alarm %","Hızlı kaçan","Hızlı yanlış alarm"],detail)
    body += """<p>Kaçan 24 kusurun 18’i tablet ilaç ve vidada. Deride 32 normal örneğin 32’si,
    halıda 28 normal örneğin 19’u yanlış alarm verdi. Bu örneklerde sonucu elle doğrulamak önemli.
    128 kusurlu ve 72 normal görüntüde modeller ayrıştı. Bu 200 görüntüde kontrol uyarısı görünür.</p>"""
    mask_fields = ["Dice","IoU","Piksel recall","Piksel kesinliği"]
    body += """<h2>Maske · Kusurlu görüntülerde kategori ortalamaları</h2>
    <p>Birleşim geniş alanı, kesişim iki modelin ortak alanını gösterir. Piksel recall gerçek kusurun ne kadarını
    kapsadığımızı ölçer. Dice ve IoU gereksiz işaretlenen alanları da hesaba katar. Bunlar görüntü kararını değiştirmez.</p>"""
    body += table(["Maske",*mask_fields],masks)
    layer_file = R/"region-layers.json"
    if layer_file.exists():
        layer = read(layer_file)
        assert layer["config"] == mask["config"]
        assert layer["names"] == ["red","red_or_orange","all","orange_only","yellow_only"]
        assert layer["categories"].keys() == labels.keys()
        for i,j in ((0,2),(2,3)):
            assert max(abs(x-y) for x,y in zip(layer["macro"][i],mask["macro"][j])) < .0005
        body += """<h2>Katmanlı harita · Üç farklı sınır</h2>
        <p>Kırmızı iki standart maskenin ortak alanı. Turuncu tek modelin odaklı alanı.
        Sarı geriye kalan tek model alanı. Renkler olasılık göstermez.
        İlk dört yüzde kusurlu görüntülerde kategori ortalamasıdır. Son sütun normal görüntülerde
        işaretlenen ortalama alan yüzdesidir. Ölçüm 256 × 256 çözünürlükte yapıldı.</p>"""
        body += table(["Alan",*mask_fields,"Normalde alan"],
                      [[name,*map(pct,layer["macro"][i]),pct(layer["normal_area_macro"][i])]
                       for i,name in enumerate(["Kırmızı","Kırmızı + turuncu","Tüm renkler"])])
        body += """<p>Aşağıda 1.725 görüntünün tüm pikselleri birlikte sayıldı. Her renk tek başına ele alındı.
        Büyük alanlar bu hesapta daha fazla ağırlık taşır.</p>"""
        body += table(["Renk","İşaretlenen piksel","Gerçek kusur pikseli","İsabet %"],
                      [[name,sum(c["area"][i] for c in layer["categories"].values()),
                        sum(c["hits"][i] for c in layer["categories"].values()),
                        pct(layer["pixel_precision_all"][i])]
                       for name,i in [("Kırmızı",0),("Turuncu",3),("Sarı",4)]])
        body += table(["Ürün","Dice kırmızı","Dice kırmızı + turuncu","Dice tümü",
                       "Recall kırmızı","Recall kırmızı + turuncu","Recall tümü"],
                      [[label,*[pct(layer["categories"][cat]["metrics"][i][j])
                               for j in (0,2) for i in range(3)]] for cat,label in labels.items()])
    body += "<h2>WideResNet50-2 · Bilinen kategori, 512 referans vektörü</h2>"
    body += table(["Eğitim kaynağı","Kaçan","Yanlış alarm","Doğruluk","F1",*mask_fields],wide)
    out = ROOT/"deliverables/VQI-VEYA.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(body+"</html>","utf8")


if __name__ == "__main__":
    main()
