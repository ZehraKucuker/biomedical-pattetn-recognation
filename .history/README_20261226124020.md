# Meme Ultrasonu Görüntülerinin Sınıflandırılmasında Klasik ve Derin Özniteliklerin Seçimi: Kararlılık ve Dış Veri Genellemesi

## Projenin amacı

Uzman tarafından işaretlenen meme ultrasonu lezyonlarının iyi huylu ve kötü huylu olarak sınıflandırılması incelendi. Klasik, ResNet-18 ve DeiT-Tiny öznitelikleri aynı hasta bölmeleri ve doğrusal destek vektör makinesi (SVM) ile karşılaştırıldı. Öznitelik sayısı 20’ye indirildiğinde dış test ROC-AUC’sinin ve seçilen özniteliklerin kararlılığının nasıl değiştiği değerlendirildi.

## Veri setleri ve uygulanan yöntem

| Veri seti | Kullanım | Analiz birimi ve örneklem |
|---|---|---|
| [BUS-BRA](https://zenodo.org/records/8231412) | Model geliştirme ve beş katlı iç değerlendirme | 1.064 hasta, 1.875 görüntü. Hasta başına görüntü skorları ortalandı. |
| [BrEaST](https://doi.org/10.7937/9WKK-Q141) | Birincil dış test | 252 vaka. Ana lezyon maskesi kullanıldı. |
| [BUSI](https://doi.org/10.1016/j.dib.2019.104863) | Destekleyici dış test | 451 görüntü. Hasta kimliği bulunmadığından görüntü düzeyinde değerlendirildi. |

1. Görüntüler, etiketler ve maskeler denetlendi. Normal görüntüler ikili görevden çıkarıldı. BUSI’de yayımlanmış [kalite incelemesi](https://doi.org/10.1016/j.dib.2023.109247) ve [ek liste](https://doi.org/10.17632/k8t3gnx9h6.1) kullanıldı. BUS-BRA’nın resmî beş katında hasta ayrıklığı doğrulandı.
2. Uzman maskesinin çevresindeki kutu her yönde ilgili kenarın %10’u kadar genişletildi. Gri tonlu lezyon bölgesi (ROI) kırpıldı ve 224 × 224 piksele ölçeklendi. Yoğunluk, GLCM, LBP, DCT ve Haar-DWT ile 59 klasik öznitelik çıkarıldı. ImageNet ağırlıkları sabit tutulan [ResNet-18](https://huggingface.co/timm/resnet18.a1_in1k) ve [DeiT-Tiny](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k) ile sırasıyla 512 ve 192 boyutlu temsiller üretildi.
3. Her temsil üç koşulda değerlendirildi. Tüm öznitelikler, tek seferlik [mRMR-FCQ](https://doi.org/10.1142/S0219720005001004) ile seçilen 20 öznitelik ve sınıf katmanlı 50 hasta bootstrap tekrarında en sık seçilen 20 öznitelik kullanıldı. Seçim öncesinde hasta başına öznitelikler ortalandı. Her temsil için SVM’nin `C` değeri tüm özniteliklerle üç iç katta belirlendi ve üç seçim koşuluna ortak uygulandı. Ölçekleme, seçim ve karar eşiği ilgili eğitim bölümüyle sınırlandırıldı. BUS-BRA’nın tamamıyla eğitilen son modeller BrEaST ve BUSI’ye sabit biçimde uygulandı.
4. Başarı ROC-AUC, doğruluk, dengeli doğruluk, duyarlılık, özgüllük ve F1 gibi ölçütlerle özetlendi. Öznitelik kümelerinin katlar arası kararlılığı Jaccard ve [Nogueira](https://www.jmlr.org/papers/v18/17-514.html) ile raporlandı. Dış test AUC farkları için 2.000 eşleştirilmiş ve sınıf katmanlı bootstrap tekrarı kullanıldı. Deney, önceki dış sonuçlar görüldükten sonra planlandığı için bulgular keşifsel olarak yorumlandı.

## Çalıştırma

Komutlar Windows PowerShell’de `run.py` dosyasının bulunduğu proje klasöründen çalıştırılır. Python 3.12 kullanılır. Raporu mevcut kayıtlarla yeniden üretmek veya hazır özniteliklerden modelleri eğitmek için ham görüntü arşivlerine ihtiyaç duyulmaz.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
```

Mevcut deney kayıtlarından tabloların ve grafiklerin yeniden üretilmesi için aşağıdaki komut çalıştırılır. Model eğitimi veya öznitelik çıkarımı yapılmaz.

```powershell
& $python run.py shared-svm --report-only
```

Teslimde bulunan klasik öznitelik matrisi ve derin temsil dosyalarıyla dokuz deney koşulunun yeniden eğitilmesi için aşağıdaki komut çalıştırılır. Sonuç dosyaları yeniden yazılır.

```powershell
& $python run.py shared-svm
```

### Ham veriden yeniden üretim

Üç veri arşivi `datasets/` altına açılır. BUS-BRA için `bus_data.csv`, `5-fold-cv.csv`, `Images/` ve `Masks/` birlikte yerleştirilir. BrEaST için görüntüler, maskeler ve `BrEaST*clinical-data*.xlsx` dosyası kullanılır. BUSI’nin `benign/`, `malignant/` ve `normal/` dizinleri özgün adlarıyla korunur. Projede kullanılan BrEaST kopyasına [arşiv sayfasından](https://www.kaggle.com/datasets/rabeasaleh2/breast-lesions-usg) erişilebilir.

```powershell
# Veri envanteri ve analiz listesi oluşturulur.
& $python run.py audit

# ROI görüntüleri ve klasik öznitelikler çıkarılır.
& $python run.py features

# Derin öznitelikler sabit ImageNet ağırlıklarıyla çıkarılır.
& $python run.py embed resnet18
& $python run.py embed deit_tiny

# Doğrusal SVM koşulları eğitilir ve sonuçlar raporlanır.
& $python run.py shared-svm
```

Derin öznitelikler varsayılan olarak CPU’da çıkarılır. İlk çalıştırmada ön eğitimli ağırlıklar indirilir. Ham veriler başka bir konuma açılmışsa `audit` ve `features` komutlarından önce `--datasets` ile aynı dizin belirtilir. Sonuçlar başka bir konumda tutulacaksa her aşamada alt komuttan önce `--out` ile aynı çıktı dizini belirtilir.

```powershell
& $python run.py --datasets 'D:\MemeUltrasonuVerileri' --out '.\yeniden_uretim' audit
```

## Çıktılar

### Bildiri için yöntem akış şeması

Bildiri için hazırlanan sade akış şemalarında ([Türkçe](outputs/shared_svm/figures/yontem/Sekil_1_Sade_TR.svg), [İngilizce](outputs/shared_svm/figures/yontem/Figure_1_Simple_EN.svg)) dokuz deney koşulu ile iç değerlendirme ve dış test aşamaları özetlenir. Ayrıntılı şemalara da [Türkçe](outputs/shared_svm/figures/yontem/Sekil_1_Yontem_TR.svg) ve [İngilizce](outputs/shared_svm/figures/yontem/Figure_1_Workflow_EN.svg) olarak erişilebilir. Her iki sürüm [outputs/shared_svm/figures/yontem/](outputs/shared_svm/figures/yontem/) klasöründe SVG, PDF ve 600 dpi PNG biçimlerinde sunulur. Bu dosyalar `--report-only` komutuyla yeniden üretilmez.

### Bildiri tabloları

[Düzenlenebilir Word tabloları](outputs/shared_svm/tables/Bildiri_Tablolari.docx), [outputs/shared_svm/tables/](outputs/shared_svm/tables/) klasöründe oluşturulur. İlk dört tabloda veri seti ve sınıf dağılımı, dokuz koşulun ROC-AUC değerleri, öznitelik indirgeme ve kararlılık ölçütleri ile dış test AUC farklarının %95 güven aralıkları verilir. Son üç tabloda BUS-BRA, BrEaST ve BUSI için doğruluk, dengeli doğruluk, duyarlılık, özgüllük ve F1 ayrı ayrı verilir.

### Sonuç kayıtları

| Yol | İçerik |
|---|---|
| [outputs/shared_svm/SONUCLAR_ORTAK_SVM.md](outputs/shared_svm/SONUCLAR_ORTAK_SVM.md) | Deney bulguları, sonuç tabloları ve yorum sınırları |
| [outputs/shared_svm/sunum_auc_tablosu.csv](outputs/shared_svm/sunum_auc_tablosu.csv) | Dokuz koşulun üç veri setindeki ROC-AUC değerleri |
| [outputs/shared_svm/metrics_summary.csv](outputs/shared_svm/metrics_summary.csv) ve [metrics_by_fold.csv](outputs/shared_svm/metrics_by_fold.csv) | Başarı ölçütlerinin özeti, iç kat ve dış test sonuçları |
| [outputs/shared_svm/selection_stability.csv](outputs/shared_svm/selection_stability.csv) ve [final_selected_features.csv](outputs/shared_svm/final_selected_features.csv) | Katlar arası kararlılık ve son eğitimde seçilen öznitelikler |
| [outputs/shared_svm/external_selection_auc_differences.csv](outputs/shared_svm/external_selection_auc_differences.csv) ve [external_representation_auc_differences.csv](outputs/shared_svm/external_representation_auc_differences.csv) | Dış test AUC farkları ve %95 güven aralıkları |
| [outputs/shared_svm/predictions.csv](outputs/shared_svm/predictions.csv) ve [fitted_models/](outputs/shared_svm/fitted_models/) | Değerlendirme birimi başına skorlar ve BUS-BRA’nın tamamıyla eğitilen son modeller |
| [outputs/data/](outputs/data/) | Veri denetimi, analiz listesi, ROI örnekleri ve yeniden eğitimde kullanılan öznitelik dosyaları |
| [outputs/environment.txt](outputs/environment.txt) | Sunulan deneyde kullanılan yazılım sürümleri |

### Grafikler

Grafikler [outputs/shared_svm/figures/](outputs/shared_svm/figures/) altında PNG biçiminde kaydedilir. Her veri seti için dokuz deney koşulu gösterilir.

| Dosya | İçerik |
|---|---|
| [01_auc_karsilastirma.png](outputs/shared_svm/figures/01_auc_karsilastirma.png) | Üç veri setinde ROC-AUC karşılaştırması |
| [02_secim_kararliligi.png](outputs/shared_svm/figures/02_secim_kararliligi.png) | Jaccard ve Nogueira karşılaştırması |
| [03_breast_roc.png](outputs/shared_svm/figures/03_breast_roc.png) | BrEaST dış testinde dokuz koşulun ROC eğrileri |
| [04_breast_konfuzyon.png](outputs/shared_svm/figures/04_breast_konfuzyon.png) | BrEaST dış testinde karışıklık matrisleri |
| [07_breast_auc_farki.png](outputs/shared_svm/figures/07_breast_auc_farki.png) | BrEaST dış testinde AUC farkları ve güven aralıkları |
| [08_breast_metrik_tablosu.png](outputs/shared_svm/figures/08_breast_metrik_tablosu.png) | BrEaST dış testinde sabit eşikle elde edilen ölçütler |
| [09_busbra_roc.png](outputs/shared_svm/figures/09_busbra_roc.png) | BUS-BRA iç değerlendirmesinde dokuz koşulun beş dış kat üzerinden ortalanan ROC eğrileri |
| [10_busbra_konfuzyon.png](outputs/shared_svm/figures/10_busbra_konfuzyon.png) | BUS-BRA’da beş dış katın hasta düzeyindeki tahminleri birleştirilerek oluşturulan dokuz karışıklık matrisi |
| [11_busi_roc.png](outputs/shared_svm/figures/11_busi_roc.png) | BUSI dış testinde görüntü düzeyinde dokuz koşulun ROC eğrileri |
| [12_busi_konfuzyon.png](outputs/shared_svm/figures/12_busi_konfuzyon.png) | BUSI dış testinde görüntü düzeyinde dokuz karışıklık matrisi |

BUS-BRA ROC eğrileri, beş dış katın eğrileri ortak bir yanlış pozitif oranı ızgarasında eşit ağırlıkla ortalanarak çizilir. Lejantta katlara ait AUC değerlerinin ortalaması ve standart sapması verilir. BUS-BRA karışıklık matrislerinde her hastanın kendi test katındaki tahmini ve ilgili kat için belirlenen eşik esas alınır. BrEaST ve BUSI dış testlerinde son BUS-BRA modellerinin eşikleri sabit tutulur. Matrislerde satırlarda gerçek sınıf, sütunlarda tahmin edilen sınıf gösterilir. Hücre yüzdeleri gerçek sınıfın toplamına göre hesaplanır.

Ham veriden çalıştırıldığında ara ROI görüntüleri `outputs/data/roi_images/` altında oluşturulur.
