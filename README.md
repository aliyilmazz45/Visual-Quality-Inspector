# Visual Quality Inspector

## Windows masaüstü uygulamasını açma

Proje klasöründe **VQI-Masaustu.cmd** dosyasına çift tıklayın. Uygulama kendi Windows penceresinde açılır. Yerel modellerle çalışır ve bir web sunucusu başlatmaz. Komut satırından açmak için `.venv-demo/Scripts/python.exe scripts/run_desktop.py` komutunu kullanın. Temiz kurulumda aşağıdaki bağımlılık adımlarıyla oluşturulan `.venv` de kabul edilir. Tkinter bulunmuyorsa Windows Python kurulumunda **tcl/tk and IDLE** bileşenini etkinleştirin.

Önce anomali modelini, sonra uygun eğitim çalışmasını seçin. Dosya yüklemek için **Görüntü seç** ile bir veya birkaç PNG/JPEG seçin, ardından **Seçilenleri incele** düğmesine basın. **Sonuç geçmişi** sekmesinde **CSV kaydet** ve **Sütun açıklamaları** bulunur. **İkisi yan yana · VEYA** modunda yerel veri mevcutsa **Kablo hata örneği** iki modelin kararını ve gerçek maskeyi gösterir. Alttaki Streamlit komutları eski arayüzün geliştirme ve regresyon testleri içindir.

**İkisi yan yana · VEYA** seçeneğinde EfficientAD 70K ve PatchCore aynı görüntüyü inceler. En az biri eşiğini aşarsa VEYA kararı Kusurlu olur. Kararlar ayrışırsa görüntüyü gözden geçirin. CSV'de aynı inceleme kimliğine ait iki satır bir görüntüdür. Ortak haritada **Birleşim** modellerden herhangi birinin, **Kesişim** her ikisinin işaretlediği standart bölgelerdir. **Renkli** görünüm ikisini gösterir. Tekil maske görünümü bu haritayı veya kararı değiştirmez.

**İkisi yan yana · VEYA** modunda **Kategoriye özel maske** kutusunu işaretleyip **Sıkı seçim** veya **İlk kategori seçimi** seçin. Ardından **İncele** düğmesine basın. **Ortak harita → Kategori** hesaplanan maskeyi gösterir. ∩ işareti kesişimi, ∪ birleşimi gösterir. Sıkı seçim, iki yapay doğrulama grubunda beş ölçütü koruyan seçenek bulunmazsa EfficientAD odaklı maskeye döner. Gerçek kusurlarda gerileme yaşanabilir. Kutu varsayılan olarak kapalıdır. localize-01 dosyaları, bazı kategorilerde DINOv2-S gerekir. VEYA kararı değişmez.

**Ortak harita → Katmanlı** iki modelin standart maskelerinin ortak alanını kırmızı, yalnız bir modelin işaretlediği odaklı alanı turuncu, kalan işaretleri sarı gösterir. Kırmızı örtüşmeye öncelik verilir. Renkler kalibre edilmiş güven düzeyleri değildir. Bu menü görüntünün VEYA kararını değiştirmez. Karar için **VE** yalnız raporda karşılaştırılır. **Kesişim** seçimi yalnız pikselleri etkiler.

**Hızlı otomatik** modunda kategori seçimini **Otomatik** bırakın veya ürünü elle seçin. Her görüntü için yalnız bir anomali modeli çalışır. Model ve önerilen maske [sabit kategori tablosundan](configs/fast_routes.json) gelir. Sonuç kartında model, çalışma ve maske görünür. **Birlikte** görünümü aynı modelin standart ve odaklı alanlarını gösterir. İki farklı modeli karşılaştırmak için **İkisi yan yana · VEYA** seçin. [Ölçüm koşulları ve sınırlar](docs/EVALUATION.md) içinde hız ve hata karşılaştırması bulunur.

**Aydınlatma düzeltmesi** varsayılan olarak **Kapalı** gelir. **Otomatik** seçeneğinde her görüntünün parlaklığı kendi kategorisinin eğitim referansıyla karşılaştırılır. Parlaklık referansın %85’inin altındaysa görüntü en fazla 1,5× aydınlatılır. %115’i aşarsa çarpan en az 2/3 olacak şekilde karartılır. Girdi, referans ve sonuç parlaklıkları 0–255 ölçeğinde gerekçeyle gösterilir. Önceki stres testi yalnızca düşük ışık düzeltmesini değerlendirdi. **Manuel** seçeneğinde 0,50× ile 1,50× arasında belirlediğiniz çarpan seçilen grubun tümüne uygulanır. Ayarı değiştirdikten sonra **İncele** düğmesine basın.

Otomatik kategori tanıma özgün fotoğrafı kullanır. Yan yana karşılaştırmada iki model aynı girdiyi alır. Parlaklık değiştiğinde Girdi kartında özgün fotoğrafın altında modelin gördüğü sürüm yer alır. Mod ve çarpan geçmişe ve CSV’ye kaydedilir. Otomatik düzeltme için eğitim veri ayrımıyla eşleşen kalibrasyon gerekir. Pilot koşusunda yalnızca Kapalı ve Manuel bulunur. Resmî skorları yeniden üretmek için düzeltmeyi kapalı tutun.

**Maske** menüsünde **Birlikte** görünümü EfficientAD 70k ve PatchCore full-01 için odaklı alanı beyaz, standart maskenin geri kalanını gri gösterir. **Standart** ve **Odaklı** seçenekleriyle bu maskeleri ayrı inceleyebilirsiniz. Odaklı görünüm küçük veya ikinci bir kusuru gizleyebilir. Görünüm değişikliği skorları etkilemez.

**İkisi yan yana · VEYA** modunda Girdi kartının altındaki ek harita her zaman iki standart maskeyi karşılaştırır. Beyaz alanı iki model, mavi alanı yalnız EfficientAD, turuncu alanı yalnız PatchCore işaretlemiştir. Renkler gerçek kusur etiketi veya olasılık göstermez. Harita üzerinde gezinerek orijinal fotoğrafta aynı bölgeyi inceleyebilirsiniz.

İnceleme sonucunda girdi fotoğrafına veya **Girdiyi büyüt** düğmesine tıklayın. Fare tekerleğiyle imlecin altındaki bölgeyi büyütün ve görüntüyü sürükleyin. Hazır kablo hata örneğinde **Gerçek kusura git** düğmesi veri setindeki maskeden alınan bölgeyi çerçeveler.

Haritada yalnızca piksel eşiğini aşan bölgeler renklendirilir. Sarıya yaklaştıkça eşik aşımı artar. Görüntü kararı ayrı bir eşik kullanır. Anomali haritası veya eşik maskesi üzerinde fareyi gezdirin. Girdi kartı aynı noktayı varsayılan olarak 2× büyütür. **Yakınlaştırma** menüsünden 1,25× ile 4× arasında seçim yapabilirsiniz. Bu ayar sabitlenmiş noktaya da uygulanır. Turkuaz halka imlecin yerini gösterir. Haritaya veya maskeye tıklayarak yakın planı sabitleyin. **Girdiyi büyüt** ile aynı noktayı büyük pencerede açabilirsiniz. Sabitlemeyi kaldırmak için haritaya veya maskeye tekrar tıklayın.

Deep Learning dersi için geliştirilmekte olan bir görsel kalite kontrol uygulaması. Tek bir görüntü veya bir görüntü grubundan ürün ve doku kategorisini tahmin eder, kategoriye ait anomali modelini çalıştırır ve şüpheli bölgeleri görüntü üzerinde gösterir. Yerel Streamlit arayüzü otomatik ve manuel kategori seçimi, anomali haritası, eşik maskesi ve oturum geçmişinden CSV çıktısı sunar.

**Durum:** MVTec AD'nin 15 kategorisi için eğitim ve resmî test tamamlandı. Yerel arayüz EfficientAD ve PatchCore sonuçlarını otomatik veya manuel kategori seçimiyle gösterir.

## Modeller ve değerlendirme

| Görev | Yöntem |
| --- | --- |
| Ürün ve doku tanıma | ImageNet ön eğitimli ResNet18. Omurga dondurulur ve kategori başlığı normal eğitim görüntüleriyle eğitilir. |
| Görüntü ve bölge düzeyinde kusur tespiti | EfficientAD-S. Öğretmen sabit kalır, öğrenci ve autoencoder optimize edilir. |
| Karşılaştırma | PatchCore. Normal eğitim görüntülerinin özelliklerinden kategoriye özel referans belleği oluşturur. |

Normal `train/good` örnekleri, sabit seed ve görüntü kimliği denetimiyle eğitim ile normal validation bölümlerine ayrılır. Görüntü ve piksel eşikleri normal validation skorlarından belirlenir. Resmî test, modeller ve eşikler dondurulduktan sonra performans ölçümünde kullanılır. Anomali skoru olasılık değildir. Uygulama kusur türü adı vermez ve kapsam dışı fotoğraflarda güvenilir ret davranışı henüz doğrulanmamıştır. [Değerlendirme protokolü](docs/EVALUATION.md)

### Resmî test sonuçları

`full-01` koşusunda 1.725 resmî test görüntüsü kullanıldı. Tablo, kategori başına hesaplanan ölçütlerin 15 kategori üzerindeki makro ortalamasını gösterir.

| Model | Görüntü AUROC | Görüntü F1 | Piksel AUROC | Kusurlu görüntülerde Dice |
| --- | ---: | ---: | ---: | ---: |
| EfficientAD | 0,914 | 0,846 | 0,935 | **0,426** |
| PatchCore | **0,980** | **0,942** | **0,977** | 0,353 |

ResNet18, bu testte 1.725 görüntünün tamamında kategori etiketini doğru tahmin etti. Bu nedenle otomatik ve gerçek kategoriyle yönlendirme aynı skorları verdi. PatchCore görüntü düzeyinde daha yüksek AUROC ve F1 elde etti. EfficientAD, kullanılan sabit piksel eşiğinde daha yüksek Dice elde etti. Görüntü ve piksel AUROC sıralama ölçütleridir. F1 ve Dice seçili eşiklerdeki kararları ölçer.

## Kurulum ve pilot demo

Güncel demo ortamı Windows 11, Python 3.12, PyTorch 2.14.1, CUDA 13.0, TorchVision 0.29.1, Anomalib 2.1.0 ve Streamlit 1.68.0 kullanır. NVIDIA sürücüsünün CUDA 13.0'ı desteklemesi gerekir. Resmî test skorları PyTorch 2.6.0 ve CUDA 12.4 ile elde edildi. Eski ortamın sürüm kaydı [değerlendirme commit’inde](https://github.com/aliyilmazz45/Visual-Quality-Inspector/tree/65abecb) bulunur. Komutları proje kökünde PowerShell ile çalıştırın.

```powershell
uv venv --python 3.12 .venv
uv pip sync --python .venv/Scripts/python.exe requirements-win-cu130.lock.txt
uv pip check --python .venv/Scripts/python.exe
.venv/Scripts/python.exe scripts/check_environment.py
```

İlk kurulumda veri, paketler ve ön eğitimli ağırlıklar indirilir. Eğitimden sonra Streamlit, çıkarım için yerel ağırlıkları yükler.

```powershell
New-Item -ItemType Directory -Force logs | Out-Null
.venv/Scripts/python.exe -u scripts/download_resources.py pilot teacher resnet18 imagenette320
.venv/Scripts/python.exe -u scripts/prepare_splits.py --scope pilot
.venv/Scripts/python.exe -u scripts/train.py --scope pilot --profile smoke --run-id pilot-01 *> logs/pilot-01.log
.venv/Scripts/python.exe -u tests/verify_pilot.py --run-id pilot-01
.venv/Scripts/python.exe -m streamlit run scripts/run_app.py
```

[Yerel arayüzü açın](http://127.0.0.1:8501). Bir eğitim koşusu ve model seçin, ardından PNG/JPEG görüntüsü yükleyin. **Normal validation örneğini incele** düğmesi yerel pilot verisiyle akışı sınar. `smoke` profili kısa bir iş akışı denemesidir.

## 15 kategoriyi eğitme

```powershell
.venv/Scripts/python.exe -u scripts/download_resources.py all teacher resnet18 imagenette --jobs 3
.venv/Scripts/python.exe -u scripts/prepare_splits.py --scope all
.venv/Scripts/python.exe -u scripts/prepare_splits.py --scope all --audit-test
.venv/Scripts/python.exe -u scripts/train.py --scope all --profile full --run-id full-01 *> logs/full-01.log
```

Her yeni deneme için yeni bir `--run-id` kullanın. Model, eşik, checkpoint ve koşu bilgileri `models/checkpoints/<run-id>/` altında bulunur. Checkpoint'ler çıkarım için yeniden yüklenebilir. `--reuse-completed` aynı ayarları taşıyan tamamlanmış aşamaları kullanır. Yarım kalan bir aşamaya rastladığında durur.

Yeni biçimde kaydedilmiş yarım bir EfficientAD checkpoint'ini aynı profil, kategori, split, cihaz ve PyTorch sürümüyle yeni koşu dizinine taşıyarak sürdürebilirsiniz. Önceki checkpoint biçimi rastgelelik durumunu içermediği için bu komut yalnız yeni biçimi kabul eder. CUDA'da kayan nokta işlemleri çok küçük sayısal farklara yol açabilir.

```powershell
.venv/Scripts/python.exe scripts/train.py --scope all --profile full --models efficientad --category bottle --run-id resumed-bottle --resume-efficientad-from models/checkpoints/interrupted/efficientad-bottle/checkpoint.pt
```

Tam koşu tamamlanıp model ve eşikler dondurulduğunda kapalı test raporlarını üretin.

```powershell
.venv/Scripts/python.exe -u scripts/evaluate.py --scope all --run-id full-01 --model efficientad --final-test
.venv/Scripts/python.exe -u scripts/evaluate.py --scope all --run-id full-01 --model patchcore --final-test
```

### Ek kontroller

Gecikme, kapsam dışı görüntü ve çekim değişikliği kontrolleri resmî test skorlarından ayrı çalışır. Checkpoint ve veri dosyaları yerelde hazır olmalıdır.

```powershell
.venv/Scripts/python.exe scripts/measure_inference.py --run-id full-01
.venv/Scripts/python.exe scripts/measure_scope.py --run-id full-01
.venv/Scripts/python.exe scripts/measure_robustness.py --run-id full-01
.venv/Scripts/python.exe tests/verify_uploads.py
```

Tam modellerin normal validation örneklerindeki sıcak manuel işlem süresi, bu bilgisayarda aşağıdaki gibi ölçüldü. Dosya açma, model ve harita üretimi dahil. Tarayıcı süresi hariç.

| Yöntem | CPU medyan / p95 | RTX 3050 Ti medyan / p95 |
| --- | ---: | ---: |
| EfficientAD | 732 / 1.554 ms | 66 / 78 ms |
| PatchCore | 109 / 149 ms | 52 / 63 ms |

Kapsam dışı deneyde Imagenette2 validation grubunun 400 örneği yakalandı. Normal validation deneme grubunda embedding uzaklığıyla yanlış ret %5 oldu. Bu kontrollü deney, rastgele kamera görüntülerinde güvenilir ret için yeterli kanıt sağlamaz.

### Aydınlatma düzeltmesi deneyi

Önceki stres turuna alınmayan 120 normal validation görüntüsünde, eşik ve ağırlıklar sabitken kategoriye göre pozlama düzeltmesi denendi. Yapay olarak karartılmış PatchCore girdilerinde yanlış alarm %21,7'den %6,7'ye indi. Eşleştirilmiş yapay kusur yakalama %79,2'den %78,3'e değişti. Bunlar sentetik stres ölçümleridir.

Deneysel seçeneği yerel demoda açmak için önce yalnız normal TRAIN görüntülerinden kalibrasyon dosyasını oluşturun. PatchCore ve manuel kategori seçildikten sonra seçenek görünür. Varsayılan kapalıdır.

```powershell
.venv/Scripts/python.exe scripts/measure_lighting_correction.py --run-id full-01 --calibrate-only
```

Sentetik stres ölçümünü üretmek için `--calibrate-only` parametresini kaldırın. 70.000 adımlık EfficientAD `reference-budget` profili, yayımdaki adım bütçesiyle ayrı geliştirme koşusu açar. Resmî testte puanlanmış ilk koşu korunur.

Sabit bütçe tekrar ölçümü tamamlandığında arayüz, ilgili EfficientAD koşusunda Otomatik kategoriyi açmak için `full-01` sınıflandırıcısının SHA-256 değerini raporla doğrular. 15 kategori ve doğrulanmış rapor hazır olana kadar bu koşuda modeli hazır kategoriler manuel incelenebilir. CSV her satırda anomali koşusunu, otomatik incelemelerde ayrıca kategori sınıflandırıcısının koşusunu kaydeder.

Doğrulanmış `efficientad-70k-01` koşusu sınıf demosunda varsayılan açılır. Önce **Anomali modeli** menüsünden EfficientAD, PatchCore veya **İkisi yan yana · VEYA** seçilir. **Eğitim çalışması** bölümünde yalnız seçili modele uygun çalışmalar işaretlenebilir. PatchCore'un tam çalışması `full-01` ve yan yana modun etkin çalışması `efficientad-70k-01` olarak gösterilir. Yan yana mod aynı görüntüyü ve kategori tahminini 70.000 adımlık EfficientAD ile `full-01` PatchCore'a verir. Her model kendi görüntü ve piksel eşiğini kullanır. CSV'de aynı görüntünün iki sonuç satırını `inspection_id` ile eşleştirin. Otomatik veya Kablo seçildiğinde yerel MVTec AD dosyası varsa **Kablo hata örneğini incele** düğmesi görünür. Bu etiketli örnek, tamamlanan ölçümden bir hata vakasını gösterir. Sonuç geçmişi Türkçe başlıklar ve sütun açıklamaları gösterir.

## Kaynaklar ve dağıtım

MVTec AD verisi MVTec Software GmbH tarafından CC BY-NC-SA 4.0 ile yayımlanır. Veri, test maskeleri, indirilen ağırlıklar, checkpoint'ler ve yerel deney çıktıları Git dışında tutulur. İndirme betiği URL, boyut ve SHA-256 bilgisini yerel manifestlere kaydeder. [MVTec AD ve lisans](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [Veri ve ağırlık kaynakları](docs/DATA_AND_DOWNLOADS.md)

Yayın öncesi Git indeksini `python scripts/check_publish.py` ile kontrol edebilirsiniz. Denetim dosya yollarını, boyutları ve yaygın kimlik bilgisi kalıplarını kontrol eder.

| Dizin | İçerik |
| --- | --- |
| `configs/` | Kategoriler ve deney protokolü |
| `scripts/` | Veri hazırlama, eğitim, çıkarım, değerlendirme ve demo |
| `tests/` | Checkpoint yükleme, çevrimdışı çıkarım ve arayüz kontrolleri |
| `docs/` | Kapsam, kaynaklar ve değerlendirme protokolü |

## Dokuz geliştirme deneyi

Masaüstünde iki model farklı karar verdiğinde elle inceleme önerilir. Kalite ve kapsam uyarıları görüntüyü engellemez. Kapsam kontrolü otomatik full-01 sınıflandırıcısı ve yerel scope-centers.json gerektirir. Manuel kategoride kapsam ölçülmez. Deneysel eşikler, U-Net ve küçük PatchCore bellekleri normal uygulama kararlarını değiştirmez.

Kayıtlı ölçümlerden çevrimdışı raporu yeniden oluşturmak için proje kökünde aşağıdaki komutları çalıştırın.

```powershell
.venv-demo\Scripts\python.exe scripts/report_nine.py
.venv-demo\Scripts\python.exe tests/verify_nine.py
```

Rapor deliverables/VQI-dokuz-deney.html dosyasına yazılır. Yeniden üretim için arşivlenmiş full-01 ve efficientad-70k-01 ağırlıkları ile özgün split ve yerel değerlendirme JSON dosyaları gerekir. Kaynak kod tek başına veri veya model içermez.

Temiz bir deney alanında Python betiklerinin sırası aşağıdadır. Mevcut tamamlanmış çalışmaları koruyun. nine_data ve nine_unet_data önbellekleri veri veya model değişiminde yeni bir deney alanı gerektirir.

1. scripts/texture_audit.py ve scripts/nine_data.py
2. scripts/nine_calibration.py
3. scripts/nine_fusion.py ve yalnız donmuş kararlar için scripts/nine_retest.py
4. scripts/nine_stress.py
5. scripts/nine_tiles.py
6. scripts/nine_quality.py
7. scripts/nine_scope.py
8. scripts/nine_unet_data.py ve scripts/nine_unet.py
9. scripts/nine_backbones.py

Sabit modellerin ikincil ölçümü scripts/nine_secondary.py betiğine sırayla unet, resnet18 ve wide_resnet50_2 argümanları verilerek yapılır. Seçim için resmî test kullanmayın. Ayrıntılı kararlar ve sonuçlar docs/EVALUATION.md dosyasındadır.
