# Visual Quality Inspector

Deep Learning dersi için geliştirilmekte olan bir görsel kalite kontrol uygulaması. Tek bir görüntü veya bir görüntü grubundan ürün ve doku kategorisini tahmin eder, kategoriye ait anomali modelini çalıştırır ve şüpheli bölgeleri görüntü üzerinde gösterir. Yerel Streamlit arayüzü otomatik ve manuel kategori seçimi, anomali haritası, eşik maskesi ve oturum geçmişinden CSV çıktısı sunar.

**Durum:** `bottle`, `capsule` ve `metal_nut` pilotunda eğitim, checkpoint yükleme, çıkarım ve arayüz doğrulandı. MVTec AD'nin 15 kategorisi hedefleniyor. Tam eğitim ve resmî testte model karşılaştırması sürüyor. Burada nihai performans skoru yayımlanmamıştır.

## Modeller ve değerlendirme

| Görev | Yöntem |
| --- | --- |
| Ürün ve doku tanıma | ImageNet ön eğitimli ResNet18. Omurga dondurulur ve kategori başlığı normal eğitim görüntüleriyle eğitilir. |
| Görüntü ve bölge düzeyinde kusur tespiti | EfficientAD-S. Öğretmen sabit kalır, öğrenci ve autoencoder optimize edilir. |
| Karşılaştırma | PatchCore. Normal eğitim görüntülerinin özelliklerinden kategoriye özel referans belleği oluşturur. |

Normal `train/good` örnekleri, sabit seed ve görüntü kimliği denetimiyle eğitim ile normal validation bölümlerine ayrılır. Görüntü ve piksel eşikleri normal validation skorlarından belirlenir. Resmî test, modeller ve eşikler dondurulduktan sonra performans ölçümünde kullanılır. Anomali skoru olasılık değildir. Uygulama kusur türü adı vermez ve kapsam dışı fotoğraflarda güvenilir ret davranışı henüz doğrulanmamıştır. [Değerlendirme protokolü](docs/EVALUATION.md)

## Kurulum ve pilot demo

Doğrulanan ortam Windows 11, Python 3.12, PyTorch 2.6.0 ve Anomalib 2.1.0. Kilit dosyası NVIDIA CUDA 12.4 sürümünü kullanır. Komutları proje kökünde PowerShell ile çalıştırın.

```powershell
uv venv --python 3.12 .venv
uv pip sync --python .venv/Scripts/python.exe requirements-win-cu124.lock.txt --index https://download.pytorch.org/whl/cu124 --default-index https://pypi.org/simple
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

Her deneme için yeni bir `--run-id` kullanın. Model, eşik, checkpoint ve koşu bilgileri `models/checkpoints/<run-id>/` altında bulunur. Checkpoint'ler çıkarım için yeniden yüklenebilir. Eğitim adımından otomatik devam henüz uygulanmamıştır.

Tam koşu tamamlanıp model ve eşikler dondurulduğunda kapalı test raporlarını üretin.

```powershell
.venv/Scripts/python.exe -u scripts/evaluate.py --scope all --run-id full-01 --model efficientad --final-test
.venv/Scripts/python.exe -u scripts/evaluate.py --scope all --run-id full-01 --model patchcore --final-test
```

## Kaynaklar ve dağıtım

MVTec AD verisi MVTec Software GmbH tarafından CC BY-NC-SA 4.0 ile yayımlanır. Veri, test maskeleri, indirilen ağırlıklar, checkpoint'ler ve yerel deney çıktıları Git dışında tutulur. İndirme betiği URL, boyut ve SHA-256 bilgisini yerel manifestlere kaydeder. [MVTec AD ve lisans](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [Veri ve ağırlık kaynakları](docs/DATA_AND_DOWNLOADS.md)

Yayın öncesi Git indeksini `python scripts/check_publish.py` ile kontrol edebilirsiniz. Denetim dosya yollarını, boyutları ve yaygın kimlik bilgisi kalıplarını kontrol eder.

| Dizin | İçerik |
| --- | --- |
| `configs/` | Kategoriler ve deney protokolü |
| `scripts/` | Veri hazırlama, eğitim, çıkarım, değerlendirme ve demo |
| `tests/` | Checkpoint yükleme, çevrimdışı çıkarım ve arayüz kontrolleri |
| `docs/` | Kapsam, kaynaklar ve değerlendirme protokolü |
