"""Replay the frozen TRAIN/val choices on existing, paired mask archives."""
from statistics import mean
from report_routes import ROOT,R,read,pct,table
from mask_runtime import settings,NAMES


def main():
    out=R/"mask-routes-01"
    policy,cfg,pc,meta=settings()
    assert policy==read(out/"policy.json")
    routes=policy["routes"]
    dev=read(out/"development.json")["categories"]
    names={r["id"]:r["name_tr"] for r in read(ROOT/"configs/categories.json")["categories"]}
    assert routes.keys()==dev.keys()==names.keys() and len(names)==15
    f=read(R/"focus-retest.json")
    layer=read(R/"region-layers.json")
    study=read(R/"localize-01/secondary.json")
    pca=read(R/"localize-01/pca-secondary.json")
    assert f["config_sha256"]==layer["config"]
    assert study["policy"]==policy["sources"]["policy.json"]
    assert pca["policy"]==policy["sources"]["pca-policy.json"]
    def archived(c,k):
        if k in ("focus_e","focus_p","standard_e","standard_p"):
            method="efficientad" if k.endswith("_e") else "patchcore"
            return f["models"][method]["categories"][c][int(k.startswith("focus"))]
        if k in ("common","core","union"):
            return layer["categories"][c]["metrics"][("common","core","union").index(k)]
        if k=="pca":
            return pca["categories"][c][:4]
        return study["categories"][c]["methods"][k][:4]
    summary=[]
    for part,label in [("dev","Yapay geliştirme"),("hold","Yapay kontrol"),("archive","Gerçek kusurlar")]:
        for routed in (False,True):
            values=[]
            for c,pick in routes.items():
                k=pick if routed else "focus_e"
                values.append(archived(c,k) if part=="archive" else dev[c]["stats"][k][part][:4])
            summary.append([label,"Kategori maskesi" if routed else "EfficientAD odaklı",*map(pct,map(mean,zip(*values)))])
    print(summary)
    details=[]
    for c,k in routes.items():
        before=archived(c,"focus_e")[0]
        after=archived(c,k)
        details.append([names[c],NAMES[k],pct(before),pct(after[0]),f"{100*(after[0]-before):+.2f}",*map(pct,after[1:])])
    print(details)
    page="""<!doctype html><html lang="tr"><meta charset="utf-8"><title>VQI · Kategori maskesi</title>
    <style>body{margin:4%;font:16px system-ui;color:#153449;background:#f4f8fa}
    p{max-width:95ch;line-height:1.6}table{border-collapse:collapse;background:white;width:100%;font-size:14px}
    td,th{padding:10px;text-align:right}td:first-child,th:first-child,td:nth-child(2){text-align:left}
    th{background:#163854;color:white}tr:nth-child(odd){background:#e0f3f0}</style>
    <h1>Kategoriye özel maske · 15 ürün ve doku</h1>
    <p>VEYA görüntü kararını verir. Bu deney yalnızca beyaz bölgenin nasıl çizildiğini değiştirir.
    DINOv2 gereken kategorilerde ek süre ve yerel ağırlık gerekir.</p>
    <p>TRAIN doğrulamasında 182 kaynakla seçim, 178 ayrı kaynakla kontrol yapıldı. Her görüntüden çizik,
    leke ve yer değiştirmiş yama üretildi. Eski deneylerde kullanılan kaynaklar nedeniyle tamamen bağımsız
    doğrulama sayılmaz. 14 aday arasından seçimde Dice en az bir puan artmalı, IoU düşmemeli,
    piksel duyarlılığı kaybı on puanı ve normal alan artışı bir puanı aşmamalı.
    Bu koşullar geliştirme verisi için geçerlidir.</p>
    <p>Gerçek sonuçlar daha önce ölçülen 1.258 kusurlu görüntünün kategori ortalamalarından hesaplandı.
    Bilinen kategori, aydınlatma kapalı, 256 × 256. Yeni bağımsız test yapılmadı.
    Tüm oranlar yüzde, farklar yüzde puanıdır.</p>"""
    page+=table(["Veri","Yöntem","Dice","IoU","Piksel recall","Piksel kesinliği"],summary)
    page+="<h2>Gerçek kusurlarda ayrıntılar</h2>"
    page+=table(["Kategori","Maske","Eski Dice","Yeni Dice","Fark","IoU","Piksel recall","Piksel kesinliği"],details)
    (ROOT/"deliverables/VQI-kategori-maskesi.html").write_text(page+"</html>","utf8")


if __name__=="__main__":
    main()
