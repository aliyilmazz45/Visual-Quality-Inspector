# Eğitim ve değerlendirme protokolü
İlk eğitim protokolü `configs/experiments.json` dosyasında kayıtlı. Seed 417. Her kategoride benzersiz RGB piksel kimliklerinin %20'si normal validation. Dosya hash'i split okunurken doğrulanır. Aynı piksel içeriği ayrı örneklere bölünmez. Piksel hash kontrolü yakın kopya veya fiziksel örnek kimliği analizi sağlamaz.

## Ayrımlar
MVTec resmi normal TRAIN'den sabit seed ile normal validation ayır. İlk aday %80/%20; kategori başına sayılar ve varsa korelasyonlu görüntüler incelenerek eğitim öncesi sabitle.
Ürün CNN ve anomali modelleri aynı korunmuş ayrım politikasını kullanır.
Resmi TEST (normal+kusur+maskeler) model mimarisi/epoch/eşik/augmentasyon seçimi için kullanılmaz.
Anomalib val_split_mode, test_split_mode ve threshold/normalization callback'leri kontrol edilir: testten otomatik val oluşturma kapatılmalı. Paket sürümüne göre gerçekten çalışan ayarlar doğrulanır.
Test kusur klasörleri train etiketi yapılamaz. Araştırma için ayrı etiketli geliştirme verisi gerekirse önce protokol değişikliği açıkça kaydedilir; sessizce resmi test kullanımı yok.

## Eğitim
EfficientAD eğitim kaybı, normal validation davranışı ve önceden belirlenen bütçe ile seçilir. Sadece normal validation ile kusur F1 optimize edilemez; bunu yaptık deme.
Karar eşiği normal validation skorlarının %95 yüzdeliğidir. Piksel eşiği, 256×256 anomali haritalarının her eksende dört pikselde bir örneklenmesiyle toplanan normal validation değerlerinin %99,5 yüzdeliğidir. Karar ve bölge maskesi eşik aşıldığında pozitiftir.
EfficientAD'nin iki harita bileşeni, aynı normal validation bölmesinden hesaplanan %90 ve %99,5 piksel yüzdelikleriyle normalize edilir. Öğretmen kanal istatistikleri yalnızca fit bölmesinden öğrenilir. Öğrenci kaybının yardımcı örnekleri kısa eğitimde Imagenette-320'nin, asıl eğitimde Imagenette2'nin TRAIN bölmesinden gelir.
Bölge maskesi için ayrı piksel eşiği kuralı önceden kaydedilir. Anomalib'in otomatik F1 eşiğinin etiketli testten öğrenilmesine izin verme.
PatchCore referans belleği sadece TRAIN'den. Ürün CNN validation'ı sadece normal validation kategorileri.
Augmentasyonlar fiziksel anlamı bozmaz; doğrulanmadan agresif dönüşüm/renk bozulması uygulama.
Seed/config/split hash ve bağımlılık sürümlerini sakla.

## Sabit 70.000 adımlık tekrar ölçümü

`efficientad-70k-01` 15 kategoride önceden sabitlenen 70.000 adımı tamamladığında `--report-reference-budget` ile ayrı raporlanabilir. Denetim, test görüntülerini okumadan önce tüm eğitim artefaktlarındaki adım, profil, seed ve bölmeyi ve `full-01` sınıflandırıcısının hash'ini doğrular. Mevcut normal validation kuralı eşikleri belirler. Rapor `secondary_fixed_budget_retest` olarak işaretlenir çünkü resmî test daha önce `full-01` için ölçüldü. Bu sonuç yeni bağımsız test veya model seçimi için kullanılmaz. PyTorch/CUDA ortamı da koşular arasında değiştiği için gözlenen fark tek başına eğitim adımına atfedilemez.

## Nihai ölçütler
- Ürün sınıflandırma: accuracy, macro F1, confusion matrix; normal/kusurlu test alt grupları ayrı.
- Görüntü kusur tespiti: AUROC, sabit eşikte precision/recall/F1/accuracy, false positive rate.
- Bölge: pixel AUROC, sabit eşikte Dice/IoU; kusurlu görüntü ve tüm görüntü paydalarını açıkla. Normal görüntülerde boş maskelerin Dice skoru genel sonucu şişirmesin.
- Kategori başına ve macro ortalama; ayrıca toplam örnek sayısıyla micro.
- Gerçek kategori verilmiş anomali modeli ile otomatik sınıflandırıcı üzerinden uçtan uca çıktıyı ayrı hesapla.
- Gecikme: aynı donanımda warmup, model yükleme hariç ve dahil süre ayrı; medyan/p95, CPU/GPU ve çözünürlük. GPU ölçümünde senkronizasyon.
- Dayanıklılık: bozuk dosya, yanlış kanal, küçük/büyük resim; blur/aydınlık bozulması ek değerlendirmesi ayrı rapor. Türetilmiş görüntü bağımsız test sayılmaz.

## Dürüstlük
AUROC=0.98 doğrudan %98 accuracy değildir. Anomali skoru olasılık değildir.
Referans yayın skorları bizim ölçümümüz değildir. Eğitim görüntülerindeki başarı final test başarısı değildir.
Kendi telefon fotoğrafı başarısı MVTec testinden çıkarılamaz; OOD reddi için ayrı tanımlanmış sınama gerekir.
Tüm test kategorileri raporlanır; zayıflar gizlenmez. Tamamlanmayan eğitim veya test 'tamamlandı' yazılmaz.

## Ek ölçümler

- Gecikme için 15 kategorinin her birinden üç normal validation görüntüsü seçilir. CPU ve CUDA aynı görüntüleri ve ağırlıkları kullanır. Üç ısınma geçişinden sonra üç tekrar alınır. Model süresi, dosya okuma ve çıktı bindirmesini kapsayan işlem süresi ve model yüklemeli ilk sonuç ayrı raporlanır. CUDA süreleri senkronize edilir.
- Kapsam deneyi, normal eğitim embedding'lerinden kategori merkezleri çıkarır. Normal validation her kategori içinde kalibrasyon ve değerlendirmeye ayrılır. Eşikler kalibrasyonun %95 yüzdeliğinden gelir. Kapsam dışı küme Imagenette2 validation'dan sınıf başına 40 örnektir. Bu deney otomatik ret kuralı olarak uygulamaya bağlanmadı.
- Bozulma deneyi, 45 normal validation görüntüsünü özgün veri, Gaussian bulanıklık (yarıçap 3) ve karartma (parlaklık katsayısı 0,7) altında eşleştirir. Sabit anomali eşikleri ve gerçek kategori kullanılır. Ölçülen oran normal görüntüde yanlış alarmdır.
- Aydınlatma düzeltmesi deneyi, ilk stres testinde kullanılan üç validation örneğini atlar ve sonraki sekiz örneği kategori başına sabitler. İlk 48 fit görüntüsünün medyan parlaklığı referanstır. Girdi parlaklığı referansın %85'inin altındaysa en fazla 1,5 katsayısıyla düzeltilir. Dondurulan eşikler, özgün ve 0,7 katsayısıyla karartılmış görüntülerde düzeltmeli ve düzeltmesiz uygulanır. Eşleştirilmiş sentetik kopyala-yapıştır yaması, gerçek kusur performansından ayrı bir kayıp kontrolüdür. Resmî test dosyaları bu deneye girmez.

## Maske odaklama deneyi — 2026-12-21

EfficientAD 70k ve PatchCore full-01 için tek katsayı, kategori başına TRAIN/val ilk 8 yapay yamanın ortalama Dice değeriyle seçildi. Sonraki 4 ayrı örnek kontrol içindir. Bu doğrulama fotoğrafları temel model kalibrasyonunda daha önce kullanılmıştır. Yeni karar sınırı, sabit piksel eşiği ve medyan + katsayı × (tepe − medyan) değerlerinin büyüğüdür. Adaylar ve sabit seçimler configs/mask_focus.json içinde saklanır. Standart maske varsayılan kalır. Odaklı görünüm isteğe bağlıdır. İki yöntemin de tüm 15 kategoride ve gerçek kategoriyle, 1258 kusurlu görüntüde eşleştirilmiş ikincil ölçümü raporlanır. Dice, IoU, piksel yakalama, piksel kesinliği ve tamamen kaçan maske sayısı izlenir. Teste göre ayar ya da kategori seçilmez.

## İki modelin aynı anda gösterimi
2026-12-21. Karşılaştırma modunda 70k EfficientAD ile full-01 PatchCore standart eşik maskelerinin kesişimi beyaz, yalnız EfficientAD mavi, yalnız PatchCore turuncu. Tüm renkli ve beyaz bölgeler birleşimi verir. Katsayı, kategori seçimi ve eşik ayarı yok. Görüntü kararı değişmez. Sabit karşılaştırma, daha önce kullanılan 1258 kusurlu test örneği ve 467 normal üzerinde gerçek kategoriyle yapılır. Örtüşme, yakalama, kesinlik, tamamen kaçan maske sayısı ve normal fotoğraflarda işaretlenen alan izlenir. İki görünüm ayrı ayrı raporlanır.

### 1. Doku dağılımı ve değerlendirme ayrımı
scripts/texture_audit.py ile normal deri doğrulama ve test medyan parlaklığı 74,57 → 86,77, kontrast 8,11 → 10,50. Halıda parlaklık 90,15 → 94,79. EfficientAD 70k deri ve halı yanlış alarmı 32/32 ve 16/28. Bu teşhis nedensellik kanıtlamaz. Model değişmedi.
scripts/nine_data.py yalnız TRAIN/val kullanır. Normal sırasındaki çift indeksler kalibrasyon, 1 mod 4 geliştirme, 3 mod 4 ayrılmış kontrol. Önceden temel model eşiklerinde kullanılmış olan bu veriler bağımsız test sayılmaz. Her normal için tek sentetik eş üretildi. Yeni görüntü kuralı için geliştirme kümesinde normal yanlış alarmı en fazla %10 olan adaylar içinde en yüksek dengeli doğruluk seçilir. Eşitlikte ilk aday korunur. Resmî testten seçim yapılmaz.

### 2. Normal kalibrasyon ve beş eşik kuralı
scripts/nine_calibration.py. Kalibrasyon 366 normal, geliştirme 182 çift, kontrol 178 çift. EfficientAD orijinal eşik korundu, dengeli doğruluk %96,63. İlk 64 piksel ortalaması %92,98'e geriledi. PatchCore geliştirmede seçilen q99 ile kontrol yanlış alarmı 11 → 6, sentetik yakalama 177/178 sabit, dengeli doğruluk %96,63 → %98,03. Yeni eşik deneysel. Yapay yamalar kolay olduğu için gerçek kusur kazanımı varsayılmadı.

### 3. Skor birleştirme ve uyuşmazlık uyarısı
scripts/nine_fusion.py ile 6 çiftli kural ve iki tek yöntem kıyaslandı. Geliştirmede minimum seçildi. Kontrolde dengeli doğruluk %98,88, 3 yanlış alarm, 1 kaçak. scripts/nine_retest.py kayıtlı resmî sonuçlarda sabit kuralın aktarım riskini gösterdi. PatchCore q99 yanlış alarm 68 → 53, kaçak 86 → 152. Minimum kuralı 30 yanlış alarm ama 204 kaçak. Bu nedenle deneyleri otomatik karar olarak dağıtmıyoruz. Masaüstü orijinal kararlar farklıysa inceleme uyarısı verir. Deney seçimi ve standart kararlar ayrı tutulur.

### 4. Çift yönlü aydınlatma ve bulanıklık
scripts/nine_stress.py, 15 kategoride 59 normal ve aynı fotoğraflara eklenmiş 59 sentetik kusur. EfficientAD 70k/PatchCore temiz yanlış alarm 5/5, 0,70× karanlık 56/14 → düzeltme sonrası 7/4, 1,35× parlak 58/24 → 28/14. Bulanıklıkta 52/54. Yapay kusur yakalama her koşulda 59/59. Bu kolay sentetik örnekler gerçek kusur güvencesi vermiyor. Otomatik düzeltme isteğe bağlı kaldı.

### 5. Örtüşmeli dört bölge pilotu
scripts/nine_tiles.py. Şişe, kapsül ve metal somunda 32 kontrol çifti. Dört örtüşmeli kırpım (1,6×) ile tam görüntüyü birleştirmek EfficientAD yanlış alarmını 1 → 4 ve PatchCore 3 → 6 yaptı. Dengeli doğruluk %98,44 → %93,75 ve %95,31 → %90,63. Sadece kırpımlarda 32 yapay kusurdan 15 ve 28 yakalandı. Mevcut modeller için tam görüntü korunur.

### 6. Uygulama ve CSV için görüntü kalitesi uyarıları
scripts/nine_quality.py her kategoride 32 normal eğitim fotoğrafından referans üretir. 178 temiz kontrolde 0 uyarı. Aynı örneklerde kontrollü karanlık, düşük kontrast, bulanıklık ve 96 px boyutta 178/178, aşırı parlaklıkta 165/178, gürültüde 135/178 herhangi bir uyarı üretildi. Bozulmanın doğru adlandırılması ve gerçek kusur etkisi ölçülmedi. Engelleme yok.

### 7. Kapsam uzaklığı ve gerçek kusur kontrolü
scripts/nine_scope.py otomatik sınıflandırıcının temsil uzayında 720 normal eğitim görüntüsü ile merkezleri kurar. 366 normal kalibrasyon sonrası eşik 0,08165. Fashion-MNIST 400/400 uyarı, normal kontrol 18/360, gerçek kusurlu ikincil ölçüm 269/1258 (%21,38) uyarı. Bu nedenle görüntüleri reddetmek güvenilir değil. Yalnızca elle doğrulama önerisi ve CSV kaydı var. Elle kategoride ölçülmediği belirtilir.

### 8. RGB ve iki anomali haritasından küçük U-Net eğitimi
scripts/nine_unet_data.py ve nine_unet.py, 15 kategoride 960 yapay kusur ve 240 normal TRAIN örneği (bazı kaynaklar tekrarlanır), 128 px, 12 dönem, 900 adım, AdamW, BCE + Dice, seed 417. Geliştirmede 12. dönem seçildi. Ayrı 178 yapay kusurda makro Dice %80,02, IoU %68,47 (standart EfficientAD %31,18 ve %19,47). scripts/nine_secondary.py unet ile sabit ağırlık 1258 gerçek kusurda %30,82 Dice, %20,86 IoU ve %24,08 piksel yakalama verdi. Standart EfficientAD %41,41 / %29,77 / %87,98. Örtüşmesiz maske 12 → 176. Sentetikten gerçeğe aktarım zayıf. Checkpoint ve optimizer yerelde saklandı. Standart karar yolu korunur.

### 9. İki PatchCore omurgası ve son ölçüm raporu
scripts/nine_backbones.py. ResNet18 ve WideResNet50-2 için her sınıfta aynı 48 normal ve 512 vektör. 178 yapay kontrol çiftinde iki omurganın dengeli doğruluğu %95,22. Makro Dice %21,79 → %18,18. Dondurulmuş ikincil ölçümde 1725 gerçek görüntüde doğruluk %77,45 → %83,65, kusur F1 %83,09 → %88,15, makro Dice %37,97 → %35,51. Tam eğitim bütçeli arşiv PatchCore %91,07 doğruluk ve %93,84 F1. Farklı bütçeler aynı deney sayılmaz. Deneyler uygulamada varsayılan yapılmadı. scripts/report_nine.py ve tests/verify_nine.py kontrolü geçti.

## 2026-12-22 · Tek modelle kategori yönlendirmesi

Önce full-01 ResNet18, sonra configs/fast_routes.json tablosundan bir model ve ilk maske görünümü. Metal somun, halı, ızgara ve deride EfficientAD 70K odaklı, karoda EfficientAD 70K standart, diğer on kategoride PatchCore full-01 standart. Elle kategori seçilirse sınıflandırıcı atlanır. Aydınlatma kapalı. Model ya da maske seçimi için resmî test okunmaz.

scripts/fit_routes.py ile seed 417 kullanıldı. TRAIN normal doğrulamasında kategori içinde sıfır tabanlı 4k+1 geliştirme, 4k+3 kontrol. Üç parlaklık ve yapay kusur şiddetiyle 182 × 3 ve 178 × 3 çift. Kontrol kaynakları önceki eşik kalibrasyonuyla kesişebilir. Geliştirme puanı %45 dengeli doğruluk, %20 F1, %15 görüntü AUROC, %10 Dice ve %10 IoU. Odaklı maske için Dice artmalı, IoU düşmemeli ve piksel duyarlılığı en fazla 10 puan azalmalı. Bu koruma yapay geliştirme örneklerinde geçerli. Kontrolde hızlı akış makro dengeli doğruluk %84,61 ve Dice %30,73. Gerçek kusurlara aynı kazanım garanti edilemez.

Arşivdeki 1725 otomatik kategori tahmininde iki yöntemin kategori ve örnek kimlikleri doğrulandı. İkincil değerlendirmede hızlı akış doğruluk %90,61, toplu kusur F1 %93,56, kategori makro F1 %94,19, görüntü AUROC %98,29, piksel AUROC %96,84, Dice %41,34, IoU %29,11. Kaçan 82, yanlış alarm 80. PatchCore 86 ve 68. Eşik ve model seçimi bu sonuçlara göre değiştirilmedi. Görünüm elle değişirse karar aynı kalır.

CUDA, bellekteki modeller, 15 normal doğrulama görüntüsü × 3 dönüşümlü tekrar. Dosya okuma, otomatik kategori ve önizleme dahil, ilk yükleme ve Tk çizimi hariç. Medyan / p95 ms olarak hızlı 120,4 / 166,2, aynı model elle 120,1 / 170,8, yan yana 161,7 / 251,5. Kategori geçişi yükleme gerektirebilir.

### WideResNet50-2 ek deneyi

scripts/fit_wide_all.py ile sabit ImageNet omurgası ve 512 vektör, toplam 720 yerine 2903 TRAIN kaynağı. Kalibrasyon yöntemi sabit. scripts/nine_secondary.py wide_resnet50_2 --wide-all ile bilinen kategoride ikincil doğruluk %83,65 → %86,38, F1 %88,15 → %90,52, makro Dice %35,51 → %33,45, IoU %24,65 → %22,77. Kaçan 209 → 136, yanlış alarm 73 → 99. Bu deney hızlı yol dışında tutuldu.

## 2026-12-23 · İkisi yan yana · VEYA

İki modelden biri kendi özgün görüntü eşiğini aşınca VEYA kusurlu der. Ayrışma ayrıca kontrol uyarısıdır. İki CSV satırı aynı inceleme kimliğini taşır. Ortak standart maskelerde renkli, birleşim ve kesişim görünümleri var. Tek model ve hızlı akış korunur. Ağırlık, kategori tablosu, eşik veya varsayılan model değişmedi.

scripts/report_or.py 1725 eşleşen otomatik tahmini yeniden hesaplar. Aydınlatma kapalı. İkincil arşiv karşılaştırması, bağımsız yeni test sayılmaz. Her skor kendi görüntü eşiğine bölünür. VEYA için maksimum oranın makro AUROC değeri %98,44, eşit ortalama için %98,52. VEYA doğruluk %92,46, kategori makro F1 %94,89, kusur F1 %95,00, kaçan 24, yanlış alarm 106. Hızlı akışta 82 ve 80. Modellerin ayrıştığı 200 görüntünün 128'i kusurlu. Deride 32/32 normal yanlış alarm. Bilinen test sonuçlarıyla kategoriye özel seçim yapılmadı. Yeni doğrulama için bağımsız gerçek kusur ve normal örnekleri gerekir.

## 2026-12-23 · Katmanlı görünüm

scripts/evaluate_agreement.py --layered ile sabit modeller, bilinen kategori, 256 px ve 1725 görüntüde ikincil ölçüm. 1258 kusurluda makro Dice / IoU / piksel recall / kesinlik yüzdeleri kırmızı için 47,49 / 34,65 / 84,07 / 40,60, kırmızı + turuncu için 47,32 / 34,51 / 88,96 / 38,33, tüm renkler için 32,15 / 22,02 / 96,44 / 22,65. Normal görüntüde makro alan sırasıyla %0,90, %2,63, %7,48. Tüm görüntülerde piksel sayıları toplandığında tekil kırmızı, turuncu, sarı isabeti %44,81, %10,55 ve %4,38. Renkler güven skoru değildir.

## 2026-12-23 · Kusur konumu araştırması

Önceki katmanlı maske ve odaklı EfficientAD referans olarak korundu. Yerel sıralama, mevcut deney arşivi ve results/nine haritaları hazırken scripts/localize_dino.py, scripts/localize_study.py validate, scripts/localize_study.py evaluate, scripts/localize_pca.py, scripts/localize_alarm.py, scripts/localize_report.py, tests/verify_localize.py. Mevcut deneyin üzerine yazmayın. Temel ortam timm 1.0.22, CUDA, DINOv2-S/14, 336 px, kategori başına seed 417 + sıra ile seçilmiş 8 normal görüntü. İlk uyumsuz 518 px sabit boyut denemesi sonrası dinamik pozisyon kodlaması kullanıldı.

366 TRAIN normal kaynağından %99,5 piksel tabanı. 182 yapay geliştirme ve 178 kontrol görüntüsü, her biri normal eşiyle birlikte. Eski deneylerle ortak kaynaklar var. Katsayılar 0, 0,20, 0,35, 0,50 ve 0,65. Altı yöntemin seçimi 0,55 Dice + 0,20 IoU + 0,25 piksel duyarlılığı eksi normal alan oranı. Önceden kaydedilen seçim üçlü geometrik birleşim. Bağımsız ek deneyde 6–8. blokların ortalaması ve %99 varyanslı PCA kullanıldı. Ağırlık optimizasyonu yok. Yedi yöntemde aynı 256 px maskeler, bilinen kategori, 1258 kusurluda görüntü sonra kategori ortalaması, 467 normalde alan ölçümü. Daha önce görülen resmî testin ikincil karşılaştırması. Görüntü sınıflandırma başarısı ölçülmedi.

| Yöntem | Dice % | IoU % | Piksel duyarlılığı % | Piksel kesinliği % | Normal alan % |
|---|---:|---:|---:|---:|---:|
| EfficientAD uyarlamalı |49,19|35,48|55,61|62,90|1,23|
| PatchCore uyarlamalı |50,56|36,47|64,30|55,88|0,71|
| Geometrik ikili |45,30|31,74|42,20|73,07|0,50|
| Konuma göre ikili |51,11|36,88|56,90|64,43|0,95|
| DINOv2-S komşuluk |47,70|34,47|59,29|57,31|0,27|
| Geometrik üçlü |51,06|36,84|50,12|72,09|0,53|
| DINOv2-S PCA |46,01|32,73|51,14|60,71|0,35|

Eski odaklı EfficientAD %51,17 Dice ve %37,36 IoU. Üçlü yöntemin kontrol Dice sonucu %65,18, gerçek kusurlarda %51,06. Ek alarm deneyi, normal TRAIN kalibrasyonunda maksimum skor oranının %95 yüzdeliğini tek oy durumunda ek koşul olarak kullandı. VEYA için kaçan 24, yanlış alarm 106 iken ek koşulla 36 ve 96. Uygulama ayarları korundu.

### Araştırma kaynakları ve karşılaştırma sınırları

- [PaDiM](https://arxiv.org/abs/2011.08785) konum başına özellik dağılımı modeller. Yerel denememiz mevcut skor haritalarının konuma bağlı ortalama ve yayılımını kullandı.
- [PatchCore](https://arxiv.org/abs/2106.08265) normal yama belleğine dayanır. [EfficientAD](https://arxiv.org/abs/2303.14535) öğrenci, öğretmen ve autoencoder kullanır. [DeSTSeg](https://openaccess.thecvf.com/content/CVPR2023/papers/Zhang_DeSTSeg_Segmentation_Guided_Denoising_Student-Teacher_for_Anomaly_Detection_CVPR_2023_paper.pdf) sentetik kusurlarla piksel düzeyinde birleştirmeyi öğrenir. Yerel mini U-Net önceki deneyde gerçek kusurlara zayıf aktarıldığından bu turda tekrar eğitilmedi.
- [AnomalyDINO](https://arxiv.org/abs/2405.14529) ve [SubspaceAD](https://openaccess.thecvf.com/content/CVPR2026/papers/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.pdf) iki küçük uyarlamaya ilham verdi. SubspaceAD çalışmasındaki büyük DINOv2-G yerine S kullandık. Özgün yayınların tam tekrarı yapılmadı.
- [Dinomaly CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Dinomaly_The_Less_Is_More_Philosophy_in_Multi-Class_Unsupervised_Anomaly_Detection_CVPR_2025_paper.pdf) MVTec AD tablosunda piksel AUROC %98,4, AP %69,3 ve F1-max %69,2 raporlar. [ANoCo CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Seo_Anomaly_as_Non-Conformity_via_Training-Free_Graph_Laplacian_Energy_Minimization_CVPR_2026_paper.pdf) tek referansla piksel F1-max %64,9 raporlar. F1-max eşik tarar. Projedeki sabit kurallı görüntü başına Dice ile doğrudan sıralanamaz. Bu iki model yerelde çalıştırılmadı.

## 2026-12-23 · Kategoriye özel maske

scripts/fit_mask_routes.py (PID 7556, CUDA, 91,3 saniye) her kategori için 14 adayı karşılaştırdı. TRAIN/val normal görüntülerinden 182 geliştirme, 178 kontrol. Kaynak başına yeni çizik, leke ve yama, toplam 1080 yapay kusur. Önceki deneylerde aynı kaynaklar kullanıldı. Gerçek kusurlar seçime girmedi. Geliştirme verisinde odaklı EfficientAD'ye göre Dice en az 1 puan artmalı, IoU düşmemeli, piksel duyarlılığı en çok 10 puan düşmeli ve normal işaretlenen alan en çok 1 puan artmalı. Uygun adaylarda puan 0,55 Dice + 0,20 IoU + 0,25 duyarlılık eksi normal alan. Kaydedilen results/mask-routes-01/policy.json, configs/category_masks.json ile eşleşir.

Yapay kontrol Dice %50,70 → %56,05. scripts/report_mask_routes.py mevcut 1258 gerçek kusur üzerinde bilinen kategoriyle arşivdeki sonuçları birleştirir. Yeniden eğitim veya yeni bağımsız test yok. Makro Dice %51,17 → %52,60, IoU %37,36 → %38,38, piksel duyarlılığı %65,32 → %57,21, piksel kesinliği %57,26 → %65,64. Sekiz kategoride Dice arttı, ikisinde aynı, beşinde düştü. tests/verify_mask_routes.py, 15 normal örnekte CUDA ile otomatik kategori, VEYA kararı ve masaüstü gösterimini doğruladı. Her kategori için bir sıcak çağrı medyanı kutu kapalı 98,9 ms, açık 110,9 ms. Arayüz çizimi ve ilk yükleme hariç. tests/verify_agreement.py geçti.

## 2026-12-23 · Sıkı maske seçimi

14 adayın boş olmayan her alt kümesinde tüm maskelerin birleşimi ve tüm maskelerin kesişimi ölçüldü. Tekli tekrarlar hariç 2 × (2^14 − 1) − 14 = 32.752 kural/kategori, 491.280 toplam. Mantıksal olarak eşdeğer sonuçlar olabilir. İç içe karma formüller ve eşik araması dahil değil. scripts/cache_mask_grid.py normal TRAIN doğrulamasındaki 360 kaynaktan 1080 sentetik kusur ve normal eşlerini üretir. scripts/strict_mask_grid.py piksel bit kümeleri üzerinde alt/üst küme toplamlarıyla tüm kuralları ölçer. Referans odaklı EfficientAD. Her iki grupta Dice artmalı, IoU, piksel duyarlılığı ve kesinliği düşmemeli, normal görüntü alanı artmamalı. İki Dice artışından küçük olanı en yüksek aday seçildi. İki grup da seçimde kullanıldı, bağımsız kontrol sayılmaz.

11 kategoride referans kaldı. Kapsülde EfficientAD odaklı ∩ PatchCore standart, ızgara ve fayans için DINOv2 ∪ PCA, ahşapta PatchCore odaklı ∪ ikili geometrik ∪ üçlü geometrik. scripts/audit_mask_grid.py yalnız değişen dört kategoriyi yeniden çalıştırır. scripts/report_mask_grid.py diğer 11 kategori için arşivi kullanır. Bilinen kategori, 256 px ikincil test makro Dice / IoU / piksel duyarlılığı / kesinliği (%) referansta 51,17 / 37,36 / 65,32 / 57,26, ilk seçimde 52,60 / 38,38 / 57,21 / 65,64, sıkı seçimde 52,05 / 38,12 / 67,20 / 56,71. Test sonucu ile seçim yapılmadı. Yerel results/mask-grid-01/policy.json alanları configs/category_masks.json içinde, önceki tablo first_routes alanında. tests/verify_mask_grid.py doğrudan piksel işlemleri ve her ölçüt için ret koşullarını doğrular.
