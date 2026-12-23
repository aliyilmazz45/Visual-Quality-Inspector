# Visual Quality Inspector

## Windows masaüstü uygulamasını açma

Proje klasöründe **VQI-Masaustu.cmd** dosyasına çift tıklayın. Uygulama kendi Windows penceresinde açılır. Yerel modellerle çalışır ve bir web sunucusu başlatmaz. Komut satırından açmak için `.venv-demo/Scripts/python.exe scripts/run_desktop.py` komutunu kullanın. Temiz kurulumda aşağıdaki bağımlılık adımlarıyla oluşturulan `.venv` de kabul edilir. Tkinter bulunmuyorsa Windows Python kurulumunda **tcl/tk and IDLE** bileşenini etkinleştirin.

**Görüntü seç** ile 1–12 PNG/JPEG dosyası seçin. **Cihaz** alanında CUDA kullanılabiliyorsa otomatik seçilir. CPU da kullanılabilir. **İncele** düğmesine basın. Sonuç listesinden görüntüler arasında geçiş yapın. Harita üzerinde gezinerek girdiyi yakından inceleyin. Bir tıklama noktayı sabitler. **Girdiyi büyüt** ayrıntılı görünümü açar.

Masaüstü otomatik ResNet18, EfficientAD 70K ve PatchCore full-01 kullanır. İki modelden biri kendi eşiğini aşarsa ortak karar **Kusurlu** olur. Modeller ayrışırsa uyarı görünür. Aydınlatma düzeltmesi kapalıdır. Model, kategori, eşik, çalışma ve maske ayarları arayüzden değiştirilemez.

**Kusur konumu** için [kategori tablosundaki](configs/category_masks.json) `first_routes` kullanılır. **İnceleme bilgisi** kartı, seçilen yöntemin beyaz alanı nasıl belirlediğini açıklar. Maske, modellerin görüntü düzeyindeki kararını değiştirmez. **Katmanlı harita** üzerinde ortak alanlar kırmızı, yalnız tek modelin odaklı alanları turuncu, kalan tek model alanları sarıdır. Renkler olasılık göstermez. Maskeler görüntü kararından ayrı hesaplanır. Aşağıdaki iki model kartı bireysel skorları ve ısı haritalarını gösterir. **Sonuç geçmişi** sekmesinden CSV kaydedilebilir. Her inceleme tek satırdır. **Kategori güveni** ResNet18’in ürün tahminine verdiği ham skoru yüzde olarak gösterir. Kalibre edilmiş bir olasılık değildir. CSV’de `category_score_uncalibrated` 0–1 aralığında saklanır. Alttaki oturum özeti normal ve kusurlu kararlarını sayar. Gözden geçir sayısı modellerin ayrıştığı incelemeleri belirtir ve toplama tekrar eklenmez. İki modelin kararları, anomali skorları ve kendi eşikleri yan yana gösterilir. Kapsam deneyi yalnız CSV'deki `scope` alanında tutulur. **Nihai sonuç** iki modelden en az biri kusur bulursa Kusurlu olur. **Gözden geçir** modellerin farklı karar verdiğini belirtir. CSV'de her incelemenin ayrı bir `inspection_id` değeri vardır. EfficientAD ve PatchCore kararları, skorları, eşikleri ve süreleri sırasıyla `ead_` ve `pc_` ile başlayan sütunlarda tutulur.

Tam çevrimdışı masaüstü için iki modelin 15 kategorilik yerel ağırlıkları, sınıflandırıcı, doğrulama raporları ve `results/localize-01` referansları gerekir. Yedi kategoride DINOv2-S kullanılır. Bu dosyalar Git ile dağıtılmaz. Eksik maske dosyaları sonuç ekranında belirtilir. Aşağıdaki pilot ve Streamlit komutları araştırma amaçlıdır.

## Modeller ve değerlendirme

| Görev | Yöntem |
| --- | --- |
| Ürün ve doku tanıma | ImageNet ön eğitimli ResNet18. Omurga dondurulur ve kategori başlığı normal eğitim görüntüleriyle eğitilir. |
| Görüntü ve bölge düzeyinde kusur tespiti | EfficientAD-S. Öğretmen sabit kalır, öğrenci ve autoencoder optimize edilir. |
| Karşılaştırma | PatchCore. Normal eğitim görüntülerinin özelliklerinden kategoriye özel referans belleği oluşturur. |

Normal `train/good` örnekleri, sabit seed ve görüntü kimliği denetimiyle eğitim ile normal validation bölümlerine ayrılır. Görüntü ve piksel eşikleri normal validation skorlarından belirlenir. Resmî test, modeller ve eşikler dondurulduktan sonra performans ölçümünde kullanılır. Anomali skoru olasılık değildir. Uygulama kusur türü adı vermez ve kapsam dışı fotoğraflarda güvenilir ret davranışı henüz doğrulanmamıştır. [Değerlendirme protokolü](docs/EVALUATION.md)

### Masaüstü uygulamasının sonuçları

Uygulama 15 kategoride EfficientAD-S (kategori başına 70.000 adım) ile PatchCore kararlarını **VEYA** kuralıyla birleştirir. Modellerden birinin kendi eşiğini aşması kusur kararı için yeterlidir. İki model farklı karar verdiğinde uygulama ayrıca insan incelemesi önerir.

| Yöntem | Doğruluk | Kusur duyarlılığı | Kesinlik | Kusur F1 | Kaçan kusur | Yanlış alarm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EfficientAD-S 70K | %90,61 | %92,85 | %94,19 | %93,51 | 90 | 72 |
| PatchCore | %91,07 | %93,16 | %94,52 | %93,84 | 86 | 68 |
| **VEYA** | **%92,46** | **%98,09** | **%92,09** | **%95,00** | **24** | **106** |

Bu karşılaştırmayı 1.725 resmî test görüntüsünün eşleşen otomatik kategori kayıtlarıyla yeniden hesapladık. Tabloda kusurlu sınıf için tüm görüntüleri birlikte saydık. VEYA kararında 15 kategorinin F1 ortalaması %94,89, görüntü AUROC ortalaması %98,44 oldu. Aynı test kayıtlarını yeniden kullandığımız için bağımsız bir doğrulama hâlâ gerekli.

İki model birlikte 1.106 kusuru buldu. Yalnız EfficientAD 62, yalnız PatchCore 66 kusuru yakaladı. Böylece 1.258 kusurlu görüntünün 1.234’ünü tespit ettik. Buna karşılık 467 sağlam görüntünün 106’sı yanlış alarm aldı. Deride 32 sağlam örneğin tamamı, halıda ise 28 sağlam örneğin 19’u yanlış alarm aldı.

**Konum ölçümü** için bilinen kategoriyle 1.258 kusurlu görüntüde 256 × 256 piksel maskeleri karşılaştırdık. Masaüstünün kullandığı `first_routes` için kategori ortalamaları Dice %52,60, IoU %38,38, piksel duyarlılığı %57,21 ve piksel kesinliği %65,64 oldu. Isı haritası ve maske, operatörün kusuru arayacağı alanı gösterir. İnce kusur sınırları eksik kalabilir.

Yerel deney kayıtları hazırsa [karar karşılaştırmasını](scripts/report_or.py) ve [maske karşılaştırmasını](scripts/report_mask_routes.py) aşağıdaki komutlarla yeniden oluşturabilirsiniz. Bu komutlar eğitim başlatmaz.

```powershell
.\.venv-demo\Scripts\python.exe scripts/report_or.py
.\.venv-demo\Scripts\python.exe scripts/report_mask_routes.py
```

### İlk deneyin resmî test sonuçları (EfficientAD 5.000 adım)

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

Araştırma arayüzünde aydınlatma deneyi için kalibrasyon komutları aşağıdadır. Sabit masaüstü özgün görüntüyü kullanır.

```powershell
.venv/Scripts/python.exe scripts/measure_lighting_correction.py --run-id full-01 --calibrate-only
```

Sentetik stres ölçümünü üretmek için `--calibrate-only` parametresini kaldırın. 70.000 adımlık EfficientAD `reference-budget` profili, yayımdaki adım bütçesiyle ayrı geliştirme koşusu açar. Resmî testte puanlanmış ilk koşu korunur.

Masaüstü `full-01` sınıflandırıcısının SHA-256 değerini doğrular. Tam model seti eksikse inceleme devre dışı kalır.

Masaüstünde eşleştirilmiş modeller ve otomatik kategori sabittir. Eğitim ve araştırma deneyleri için yukarıdaki komutları kullanın.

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
