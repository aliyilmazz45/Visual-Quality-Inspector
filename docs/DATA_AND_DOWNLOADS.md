# Veri, modeller ve indirme rehberi
Resmî yayıncı sunucusundaki kategori arşivlerinin 15'i indirildi ve güvenli biçimde çıkarıldı. Tek tek arşivlerin toplam aktarımı 5.264.981.644 bayt. Yayıncının alternatif tek parça arşivi 5.264.982.680 bayt ve bu çalışmada indirilmedi. Kurum veya kişisel bilgi girmeden doğrudan yayıncı sunucusundan HTTP 200 yanıtı alındı.

## Resmî kaynaklar
- MVTec AD: https://www.mvtec.com/research-teaching/datasets/mvtec-ad
- MVTec kategori arşivleri: `https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/<category>.tar.xz`
- MVTec tek parça arşiv: https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz
- Imagenette ve Imagenette-320: https://github.com/fastai/imagenette
- Anomalib: https://github.com/open-edge-platform/anomalib
- EfficientAD uygulaması ve örnek komut: https://github.com/open-edge-platform/anomalib/blob/main/src/anomalib/models/image/efficient_ad/README.md
- Anomalib stable docs: https://anomalib.readthedocs.io/en/stable/
- PyTorch kurulum: https://pytorch.org/get-started/locally/
- Torchvision ResNet18: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
- PatchCore: https://anomalib.readthedocs.io/en/stable/markdown/guides/reference/models/image/patchcore.html

## Veri gerçekleri
MVTec AD: 15 kategori, 5000'den fazla görüntü; train/good normal; test/good ve test/kusur_türü; ground_truth/kusur_türü maskeleri.
Kaynak CC BY-NC-SA 4.0 koşullarını bildirir; güncel metin ve atıf kaydedilecek. Akademik kullanım mümkündür, ticari kullanım hakkı varsayılmaz.
Tanıtım sayfası bir form gösteriyor. Açık yayıncı URL'leri erişilebilir olduğu için form gönderilmedi. Kaynak atfı MVTec Software GmbH ve MVTec AD olarak korunacak. Kategori arşivlerinin SHA-256 değerleri yerelde hesaplandı. Yayıncı kategori başına checksum sunmadığı için bunlar yayıncı checksum doğrulaması sayılmaz.

## İndirilen model ve yardımcı kaynaklar

| Kaynak | Bayt | Bütünlük kanıtı |
| --- | ---: | --- |
| EfficientAD öğretmen paketi | 39.960.466 | Anomalib 2.1.0 tam SHA-256 ile eşleşti |
| TorchVision ResNet18 | 46.830.571 | Yayıncı dosya adındaki `f37072fd` SHA-256 ön ekiyle eşleşti |
| Imagenette2 | 1.557.161.267 | Anomalib 2.1.0 tam SHA-256 ile eşleşti |
| Imagenette2-320 | 341.663.724 | HTTP boyutu eşleşti, yerel SHA-256 kaydedildi |

Her kaynak için `data/manifests/resource-*.json` dosyasında URL, lisans, bayt, hash ve durum var. Disk alanı için arşiv kopyaları doğrulanmış çıkarımdan sonra temizlendi. Çıkarılan görseller ve ağırlıklar yerel çalışma alanında kaldı. EfficientAD öğretmen paketinin ağırlığa özgü yeniden dağıtım koşulu açıkça doğrulanmış değil. Ağırlık dosyaları Git dışında tutulur.

## İndirme sırası
1. Disk ve ağ kontrolü; küçük örnek ve paket erişim testi.
2. Manifest şeması: resource_id, source_url, retrieved_at, license, filename, expected_size/hash (yayımcı verirse), actual_size, sha256, status.
3. Önce pilot kategoriler; sonra tüm 15. Tam arşiv gerekiyorsa yeterli alanı doğrula.
4. .part indirme; ağ hatasında yeniden deneme; sadece destekleniyorsa Range ile devam. SHA256 yerel kimlik sağlar; resmi hash yoksa doğrulanmış resmi checksum diye yazma.
5. Arşiv üyelerinin hedef kökün dışına çıkmadığını doğrula; güvenli çıkar. Klasör sayımı, görüntü açılabilirliği ve maske eşlemesini denetle.
6. Ürün CNN ağırlıkları, EfficientAD öğretmen ağırlıkları, kurulu sürüm istiyorsa Imagenette yardımcı veri. Bunlar ayrı kaynak/lisans ve indirme kaydı.
7. Tüm runtime indirmelerini demo öncesi tamamla; çevrimdışı açılışı dene.

## Konumlar
data/raw/mvtec_ad/<category>/train/good
data/raw/mvtec_ad/<category>/test/{good,defect}
data/raw/mvtec_ad/<category>/ground_truth/<defect>
data/auxiliary: Imagenette yardımcı görüntüleri.
data/manifests: kaynak ve dosya listeleri.
data/splits: dondurulmuş train/normal-validation listeleri.
models/pretrained: indirilen ağırlıklar.
models/checkpoints: gerçek eğitim kayıtları.
models/exported: çıkarım ağırlıkları ve kategori eşikleri.
data/raw dizinine yazılmış test dosyaları veri erişimi demektir; içeriklerini model seçimi için inceleme izni değildir.

## Çalıştırılabilir araçlar
Kurulum, indirme, ayrım, arşiv temizleme, eğitim, kapalı test ve demo komutları README'dedir. Kaynaklar yerel dizinlerine otomatik konur.

### Ek kapsam kontrolü
Fashion-MNIST, Zalando Research, MIT. Kaynak https://github.com/zalandoresearch/fashion-mnist ve lisans https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE . Yalnız test görüntüleri, t10k-images-idx3-ubyte.gz (4.422.102 bayt), SHA256 346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073. Yerel data/auxiliary/fashion-test.gz. Görüntüler yeniden yayımlanmaz. Her 25. örnek kullanılır.

### Wide ResNet 50-2
Torchvision ImageNet1K V1, https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth . SHA256 95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8. Yerel Torch önbelleğindeki ağırlık kullanıldı. Torchvision kod lisansı BSD-3-Clause, https://github.com/pytorch/vision/blob/main/LICENSE . Model ve eğitim verisinin kullanım koşulları ayrıca geçerlidir. Ağırlıklar Git ile dağıtılmaz.

## 2026-12-23 · Kusur konumu araştırması

[DINOv2-S/14 timm model kartı](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m), Apache-2.0. [Sabit safetensors dosyası](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/4610ca143709d58a633b6397a74412c2c3842454/model.safetensors), 88.240.510 bayt, SHA256 04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081. scripts/localize_dino.py geçici dosyaya indirir, boyut sınırı ve hash doğrulaması yapar. models/dino-small-01 ve results/localize-01 yereldir. manifest.json seçilen 120 normal TRAIN dosyasını içerir. Demo bu ağırlığa bağlı değildir.
