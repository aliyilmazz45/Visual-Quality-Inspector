# Kapsam
Tarih: 2026-12-13. Çalışma adı: Visual Quality Inspector.
Ders: Deep Learning; ekip: üç kişi. PDF'teki CV/ML ve CNN eğitim/segmentasyon içeriğiyle uyum amaçlanıyor. Öğretmenin projeyi ayrıca onayladığı iddia edilmez.
Amaç: hazır veri ve önceden eğitilmiş modellerden yararlanarak gerçek eğitim içeren, ölçülebilir, çalışan görsel kalite kontrol uygulaması.

## Zorunlu hedef
15 MVTec AD kategorisi (configs/categories.json); otomatik kategori seçimi ve manuel düzeltme; kategoriye özel anomali modeli; normal/kusurlu kararı; renkli harita/maske bindirmesi; tekli/toplu görsel; gecikme ve geçmiş; CSV dışa aktarma; model karşılaştırma; internetsiz canlı demo.
Önce 3 kategoride pilot, sonra kalan 12. Kullanıcı henüz sayısal başarı eşiği veya süre taahhüdü vermedi.
Tahmin sözleşmesi: category_id, category_score (kalibrasyon durumu açık), model_id, anomaly_score (olasılık değil), threshold, decision, anomaly_map, mask, inference_ms, warnings, model_version.
Girdi: PNG/JPEG gibi desteklenen görüntüler; boyut/kanal/bozuk dosya doğrulanır. Nesne/doku görüntüsü uygun olmalı; çok nesneli sahne analizi kapsamda değil.

## Modeller
Ürün tanıma: ImageNet ön eğitimli ResNet18 veya donanıma göre MobileNetV3. Sadece normal TRAIN görüntülerindeki klasör etiketleriyle transfer öğrenme. Başlangıçta manuel kategori seçimi entegrasyon için kullanılabilir.
Kusur: EfficientAD-S ilk aday. Öğretmen hazır, öğrenci+autoencoder optimize edilir. Her kategorinin ayrı modeli/kalibrasyonu.
Karşılaştırma: PatchCore. Önceden eğitilmiş ağdan özellik ve normal örnek belleği; aynı eğitim/validation listeleri. En az üç pilot kategoride iki yöntem karşılaştırması; tam 15 kategoride EfficientAD hedef. Kaynak yetiyorsa PatchCore da tümünde.
Arayüz önerisi: Streamlit yerel uygulama. Çalışırken internet/API gerektirmeyen paket ve önceden önbelleğe alınmış ağırlıklar.

## Sınırlar
Dünyadaki tüm şişe/somun vb. ürünlerin her çekiminde genelleme garantisi yok. Yeni arka plan, açı, ürün tasarımı anomali sanılabilir.
Kusur tipi adlandırması zorunlu değil; test kusur klasörlerini eğitim etiketi yapmak yasak.
Genel amaçlı bilinmeyen nesne reddi hazır gelmez. Girdi uygunluk kontrolü ve açık uyarı hedeflenir; başarı iddiası ayrı OOD veri ve ölçüm gerektirir.
Canlı kamera, video, LLM açıklama, TTS/STT, tıbbi tanı, mobil uygulama, cloud servis kapsam dışı. Canlı ders demosu dosya üzerinden gerçek çıkarımla yapılabilir.
Ek veri seti ilk aşamada yok; 15 kategorinin sayısını büyütmekten önce bilimsel değerlendirme tamamlanır.

## Ekip
1: veri, split, ürün CNN.
2: EfficientAD, PatchCore, piksel değerlendirme.
3: UI, entegrasyon, performans, paketleme.
Herkes kod ve teknik sunum katkısı verir.

## Teslim
PPTX <=10 slayt, PDF <=3 sayfa, GitHub URL, GROUP_MEMBERS.txt, herkesin katıldığı canlı demo. Teslim tarihi bilinmiyor.
