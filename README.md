# Visual Quality Inspector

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

## Kaynaklar ve dağıtım

MVTec AD verisi MVTec Software GmbH tarafından CC BY-NC-SA 4.0 ile yayımlanır. Veri, test maskeleri, indirilen ağırlıklar, checkpoint'ler ve yerel deney çıktıları Git dışında tutulur. İndirme betiği URL, boyut ve SHA-256 bilgisini yerel manifestlere kaydeder. [MVTec AD ve lisans](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [Veri ve ağırlık kaynakları](docs/DATA_AND_DOWNLOADS.md)

Yayın öncesi Git indeksini `python scripts/check_publish.py` ile kontrol edebilirsiniz. Denetim dosya yollarını, boyutları ve yaygın kimlik bilgisi kalıplarını kontrol eder.

| Dizin | İçerik |
| --- | --- |
| `configs/` | Kategoriler ve deney protokolü |
| `scripts/` | Veri hazırlama, eğitim, çıkarım, değerlendirme ve demo |
| `tests/` | Checkpoint yükleme, çevrimdışı çıkarım ve arayüz kontrolleri |
| `docs/` | Kapsam, kaynaklar ve değerlendirme protokolü |
