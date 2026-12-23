"""Summarize synthetic gates and secondary measurements without changing routes."""
from statistics import mean
import hashlib
from report_routes import ROOT,R,read,pct,table
from strict_mask_grid import DEST,BASE


def main():
    policy=read(DEST/"policy.json")
    deployed=read(ROOT/"configs/category_masks.json")
    assert all(deployed[k]==v for k,v in policy.items())
    audit=read(DEST/"audit.json")
    assert audit["policy"]==hashlib.sha256((DEST/"policy.json").read_bytes()).hexdigest()
    measured=audit["categories"]
    gates=read(DEST/"scores.json")
    original=read(R/"focus-retest.json")["models"]["efficientad"]["categories"]
    previous=read(R/"mask-routes-01/policy.json")["routes"]
    other=read(R/"localize-01/secondary.json")["categories"]
    focus_p=read(R/"focus-retest.json")["models"]["patchcore"]["categories"]
    labels={x["id"]:x["name_tr"] for x in read(ROOT/"configs/categories.json")["categories"]}
    methods={"focus_e":"EfficientAD odaklı","standard_p":"PatchCore standart",
             "pca":"PCA","dino":"DINOv2","focus_p":"PatchCore odaklı",
             "pair":"İkili","trio":"Üçlü"}
    lines,changes=[],[]
    baseline,old,new=[],[],[]
    for c,rule in policy["routes"].items():
        g=gates[c]
        assert g["total"]==32752
        for a,b in zip(g["baseline"],g["selected"]):
            assert all(x<=y+1e-12 for x,y in zip(a[:4],b[:4])) and b[4]<=a[4]+1e-12
        label=rule
        for k,name in methods.items():
            label=label.replace(k,name)
        label=label.replace("&"," ∩ ").replace("|"," ∪ ")
        ref=original[c][1]
        prev=previous[c]
        last=ref if prev==BASE else focus_p[c][1] if prev=="focus_p" else other[c]["methods"][prev][:4]
        actual=ref
        if rule!=BASE:
            record=measured[c]
            assert max(abs(a-b) for a,b in zip(record["old"],ref))<.001
            actual=record["new"][:4]
            changes.append([labels[c],*[f"{100*(b-a):+.3f}" for a,b in zip(record["old"],record["new"])]])
        lines.append([labels[c],g["eligible"],label,pct(ref[0]),pct(last[0]),*map(pct,actual)])
        baseline.append(ref)
        old.append(last)
        new.append(actual)
    totals=[[name,*map(pct,map(mean,zip(*rows)))] for name,rows in
            [("EfficientAD odaklı",baseline),("İlk kategori seçimi",old),("Sıkı seçim",new)]]
    print(totals,changes)
    page="""<!doctype html><html lang="tr"><meta charset="utf-8"><title>VQI · Maske kombinasyonları</title>
    <style>body{margin:4%;background:#f5f8fa;font:16px system-ui;color:#153449}
    p{max-width:96ch;line-height:1.55}table{border-collapse:collapse;background:white;width:100%;font-size:14px}
    td,th{padding:10px;text-align:right}td:first-child,th:first-child{text-align:left}
    th{background:#163854;color:white}tr:nth-child(odd){background:#e0f3f0}</style>
    <h1>Maske kombinasyonları · 15 kategori</h1>
    <p>14 maskenin her boş olmayan alt kümesinde tümünün kesişimi (∩) ve birleşimi (∪) denendi.
    Tekli kurallar bir kez sayıldı. Kategori başına 32.752, toplam 491.280 kural.
    Farklı kurallar aynı maskeyi üretebilir. İç içe işlemler ve farklı eşikler bu taramaya dahil değildir.</p>
    <p>Referans EfficientAD odaklı. İki TRAIN doğrulama grubunda ayrı ayrı Dice artmalı, IoU,
    piksel duyarlılığı ve kesinliği düşmemeli, normal alandaki boyama artmamalı.
    İki grup da seçimde kullanıldı. Uygun adaylar arasında iki gruptaki daha küçük Dice kazancı en yüksek olan seçildi.
    Koşulu geçen yoksa referans korundu. VEYA kararı değişmedi.</p>
    <h2>Gerçek kusurlarda kategori ortalamaları (%)</h2>
    <p>İkincil ölçüm, bilinen kategori, 256 × 256. Değişen kategoriler tekrar çalıştırıldı.
    Diğerlerinde önceki kayıtlar kullanıldı. Resmî test seçime girmedi. Yapay doğrulama koşulları gerçek
    kusurlarda gerilemeye karşı garanti sağlamaz.</p>"""
    fields=["Dice","IoU","Piksel recall","Piksel kesinliği"]
    page+=table(["Yöntem",*fields],totals)
    page+="<h2>Referanstan farklar · yüzde puan</h2><p>Normal alanın azalması olumlu. Diğer sütunlarda artış olumlu.</p>"
    page+=table(["Kategori",*fields,"Normal alan"],changes)
    page+="<h2>Seçilen yöntem ve gerçek skorlar (%)</h2>"
    page+=table(["Kategori","Koşulu geçen","Kural","Referans Dice","İlk seçim Dice",*fields],lines)
    (ROOT/"deliverables/VQI-maske-taramasi.html").write_text(page+"</html>","utf8")


if __name__=="__main__":
    main()
