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
