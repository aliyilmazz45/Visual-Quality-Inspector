"""Generate an offline category report from frozen runs, without selecting on TEST."""
import hashlib
from statistics import mean
from report_routes import R, ROOT, read, table, pct

OUT=R/"localize-01"
NAMES={"ead":"EfficientAD · uyarlamalı","pc":"PatchCore · uyarlamalı","pair":"İki harita · geometrik",
       "spatial":"İki harita · konuma göre","dino":"DINOv2-S · en yakın yama",
       "trio":"Üç harita · geometrik","pca":"DINOv2-S · PCA"}


def main():
    policy=read(OUT/"policy.json")
    pca=read(OUT/"pca-policy.json")
    settings={**policy["settings"],"pca":pca}
    data=read(OUT/"secondary.json")
    other=read(OUT/"pca-secondary.json")
    for source,name in [(data,"policy"),(other,"pca-policy")]:
        assert source["policy"]==hashlib.sha256((OUT/f"{name}.json").read_bytes()).hexdigest()
    labels={r["id"]:r["name_tr"] for r in read(ROOT/"configs/categories.json")["categories"]}
    assert len(labels)==15 and labels.keys()==data["categories"].keys()==other["categories"].keys()
    old=read(R/"region-layers.json")
    focus=read(R/"focus-retest.json")["models"]["efficientad"]
    assert policy["split"]==pca["split"]==read(ROOT/"configs/mask_focus.json")["split"]
    first=policy["primary"]
    html="""<!doctype html><html lang="tr"><meta charset="utf-8"><title>VQI · Kusurun konumu</title>
    <style>body{font:16px system-ui;background:#f3f6f8;color:#173149;margin:3% 4%}
    h1{letter-spacing:-1px}h2{margin-top:2em}p,li{max-width:95ch;line-height:1.55}
    table{border-collapse:collapse;width:100%;font-size:14px;background:white}td,th{padding:9px;text-align:right}
    th{background:#153958;color:white;position:sticky;top:0}tr:nth-child(odd){background:#e2f3ef}
    td:first-child,th:first-child{text-align:left;white-space:nowrap}a{color:#175886}
    summary{cursor:pointer;font-weight:600;padding:10px}details{margin:6px 0}tr:hover{background:#fff0c1}</style>
    <h1>Kusurun konumu · 15 kategoride 7 deney</h1>
    <p>Bilinen ürün kategorisi, 256 × 256 değerlendirme, aydınlatma kapalı. Tüm 1.258 kusurlu görüntüde maskeler
    değerlendirildi. Karar normal çıksa da maske hesaba katıldı. Normal alan sütunu 467 sağlam görüntüde
    işaretlenen ortalama piksel yüzdesidir. Yüzdeler önce görüntü, sonra kategori ortalamasıdır.
    Örtüşme yok sütunu gerçek kusura bir piksel bile değmeyen maske sayısıdır.
    Daha önce kullanılan resmî test üzerinde ikincil ölçüm.</p>"""
    def metrics(cat,k):
        if k=="pca":
            return other["categories"][cat]
        return data["categories"][cat]["methods"][k]
    totals=[]
    for k in NAMES:
        series=[metrics(cat,k) for cat in labels]
        row=list(map(mean,zip(*series)))[:5]+[sum(x[5] for x in series)]
        ref=other["macro"] if k=="pca" else data["macro"][k]
        assert all(abs(a-b)<1e-7 for a,b in zip(row,ref))
        totals.append([NAMES[k],*map(pct,row[:5]),row[5]])
    for i,name in enumerate(["Kırmızı","Kırmızı + turuncu","Tüm renkler"]):
        totals.append([name,*map(pct,old["macro"][i]),pct(old["normal_area_macro"][i]),old["missed"][i]])
    totals.append(["EfficientAD odaklı",*map(pct,focus["macro"][1]),"—",
                   sum(r["focus"][0]==0 for r in focus["rows"])])
    print(totals)
    html+=f"<p>İlk altı yöntem arasında yapay geliştirme verisinin seçimi <b>{NAMES[first]}</b>. PCA ayrı bir deneydir. Testten kategoriye göre yöntem seçilmedi.</p>"
    header=["Dice %","IoU %","Piksel recall %","Piksel kesinliği %","Normal alan %","Örtüşme yok"]
    html+=table(["Yöntem",*header],totals)
    html+="<h2>Kategoriye göre Dice (%)</h2><p>Her ürünün altında diğer ölçümleri açabilirsiniz.</p>"
    html+=table(["Ürün","Eski odaklı",*NAMES.values()],
                [[label,pct(focus["categories"][c][1][0]),*[pct(metrics(c,k)[0]) for k in NAMES]]
                 for c,label in labels.items()])
    for c,label in labels.items():
        html+=f"<details><summary>{label}</summary>"+table(["Yöntem",*header],[
            [name,*map(pct,metrics(c,k)[:5]),metrics(c,k)[5]] for k,name in NAMES.items()])+"</details>"
    html+="""<h2>Yapay kontrol ve gerçek kusurlar</h2><p>TRAIN doğrulamasında 366 normal kalibrasyon, 182 yapay geliştirme,
    178 yapay kontrol kaynağı. Eski deneylerde de kullanılan örneklerdir. Harita alt sınırı normal piksel dağılımının
    %99,5 yüzdeliğidir. Her yöntem için tek bir katsayı beş adaydan seçildi. Seçim puanı 0,55 Dice + 0,20 IoU +
    0,25 piksel duyarlılığı − normal alan. DINOv2-S her ürün için aynı 8 normal eğitim görüntüsünü kullandı.
    PCA ara katmanları ve %99 açıklanan varyansı kullanır. Bunlar yerel uyarlamalardır.</p>"""
    html+=table(["Yöntem","Katsayı","Geliştirme Dice %","Kontrol Dice %","Gerçek Dice %"],
                [[n,settings[k]["fraction"],pct(settings[k]["dev"][0]),pct(settings[k]["control"][0]),totals[i][1]]
                 for i,(k,n) in enumerate(NAMES.items())])
    alarm=read(OUT/"alarm.json")["total"]
    html+="""<h2>Ayrı deney · Görüntü kararı</h2><p>Tek model uyardığında, ayrıca normal kalibrasyondaki maksimum
    skor oranının %95 yüzdeliğini aşması istendi. İki model de uyardığında karar korundu.
    Uygulamanın VEYA kuralı değişmedi.</p>"""
    html+=table(["Karar","Kaçan","Yanlış alarm","Doğruluk %","Recall %"],
                [[name,fn,fp,pct(1-(fn+fp)/1725),pct(1-fn/1258)]
                 for name,fn,fp in [("VEYA",24,106),("Ek eşik",alarm["fn"],alarm["fp"])]])
    html+='<h2>Yöntem kaynakları</h2><p>Rapor çevrimdışı çalışır. Yayınları açmak için internet gerekir.</p>'
    for title,url in [("PaDiM","https://arxiv.org/abs/2011.08785"),("PatchCore","https://arxiv.org/abs/2106.08265"),
                      ("EfficientAD","https://arxiv.org/abs/2303.14535"),("AnomalyDINO","https://arxiv.org/abs/2405.14529"),
                      ("Dinomaly","https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Dinomaly_The_Less_Is_More_Philosophy_in_Multi-Class_Unsupervised_Anomaly_CVPR_2025_paper.pdf"),
                      ("SubspaceAD","https://openaccess.thecvf.com/content/CVPR2026/papers/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.pdf")]:
        html+=f'<a href="{url}">{title}</a> &nbsp; '
    (ROOT/"deliverables").mkdir(exist_ok=True)
    (ROOT/"deliverables/VQI-konum-deneyleri.html").write_text(html+"</html>","utf8")


if __name__=="__main__":
    main()
