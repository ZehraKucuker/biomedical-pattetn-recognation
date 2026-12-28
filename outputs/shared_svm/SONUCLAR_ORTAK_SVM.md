# Ortak SVM ile klasik ve derin öznitelik karşılaştırması

Deney, ilk dış test sonuçları görüldükten sonra planlandı. Klasik (59),
ResNet-18 (512) ve DeiT-Tiny (192) öznitelikleri doğrusal SVM ile değerlendirildi.
Her temsil için tüm öznitelikler, tek mRMR-FCQ ile seçilen 20 öznitelik ve
50 hasta bootstrap tekrarındaki sıklığa göre seçilen 20 öznitelik karşılaştırıldı.
Her temsilin C değeri seçimsiz koşulda üç iç katta belirlendi ve ilgili temsilin
tüm koşullarında kullanıldı. Ölçekleme, seçim, ağırlıklandırma ve karar eşiği
ilgili BUS-BRA eğitim bölümüyle sınırlandırıldı.

## AUC sonuçları

| Temsil | Seçim | Öznitelik sayısı | BUS-BRA | BrEaST | BUSI |
| --- | --- | --- | --- | --- | --- |
| Klasik | Tümü | 59 | 0.862 | 0.722 | 0.831 |
| Klasik | mRMR-FCQ | 20 | 0.836 | 0.697 | 0.837 |
| Klasik | Bootstrap mRMR | 20 | 0.835 | 0.709 | 0.838 |
| ResNet-18 | Tümü | 512 | 0.877 | 0.744 | 0.864 |
| ResNet-18 | mRMR-FCQ | 20 | 0.851 | 0.803 | 0.886 |
| ResNet-18 | Bootstrap mRMR | 20 | 0.851 | 0.794 | 0.884 |
| DeiT-Tiny | Tümü | 192 | 0.879 | 0.802 | 0.901 |
| DeiT-Tiny | mRMR-FCQ | 20 | 0.835 | 0.760 | 0.900 |
| DeiT-Tiny | Bootstrap mRMR | 20 | 0.830 | 0.753 | 0.898 |

BUS-BRA: beş hasta bazlı dış kat ortalaması (1.064 hasta).
BrEaST: 252 vaka, ana dış test. BUSI: 451 görüntü, destekleyici dış test.
Bu testlerde eğitilmiş modeller sabit tutuldu.

## Seçim kararlılığı

| representation | selection | initial_p | k | reduction_percent | jaccard | nogueira |
| --- | --- | --- | --- | --- | --- | --- |
| Klasik | mRMR-FCQ | 59 | 20 | 66.102 | 0.871 | 0.894 |
| Klasik | Bootstrap mRMR | 59 | 20 | 66.102 | 0.914 | 0.932 |
| ResNet-18 | mRMR-FCQ | 512 | 20 | 96.094 | 0.535 | 0.683 |
| ResNet-18 | Bootstrap mRMR | 512 | 20 | 96.094 | 0.608 | 0.745 |
| DeiT-Tiny | mRMR-FCQ | 192 | 20 | 89.583 | 0.569 | 0.693 |
| DeiT-Tiny | Bootstrap mRMR | 192 | 20 | 89.583 | 0.583 | 0.704 |

Beş eğitim katından seçilen kümeler için Jaccard ve rastlantıya göre düzeltilmiş
Nogueira değerleri hesaplandı. Eğitim örneklemlerinin örtüşmesi nedeniyle
değerler betimsel olarak raporlandı. Her havuzda 20 öznitelik seçildi.

## BrEaST: seçim etkilerinin eşleştirilmiş güven aralıkları

| representation | variant | baseline | auc_difference | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- |
| texture_frequency | mrmr | all | -0.024 | -0.076 | 0.029 |
| texture_frequency | stable_mrmr | all | -0.012 | -0.057 | 0.034 |
| texture_frequency | stable_mrmr | mrmr | 0.012 | -0.007 | 0.029 |
| resnet18.a1_in1k | mrmr | all | 0.060 | 0.010 | 0.109 |
| resnet18.a1_in1k | stable_mrmr | all | 0.050 | 0.002 | 0.100 |
| resnet18.a1_in1k | stable_mrmr | mrmr | -0.010 | -0.027 | 0.007 |
| deit_tiny_patch16_224.fb_in1k | mrmr | all | -0.042 | -0.092 | 0.005 |
| deit_tiny_patch16_224.fb_in1k | stable_mrmr | all | -0.049 | -0.097 | -0.000 |
| deit_tiny_patch16_224.fb_in1k | stable_mrmr | mrmr | -0.007 | -0.024 | 0.010 |

Farklar karşılaştırılan koşuldan referans koşulunun AUC’si çıkarılarak hesaplandı.
Sabit modellerin skorlarına sınıf katmanlı 2.000 eşleştirilmiş bootstrap tekrarı
uygulandı. Karşılaştırmalar keşifsel olarak yorumlandı. Çoklu test düzeltmesi
yapılmadı. BUSI’de görüntü, BrEaST’te vaka düzeyi esas alındı.

## Bu çalıştırmanın temel bulguları

- **Klasik**: BrEaST AUC (tümü / tek mRMR / bootstrap) 0.722 / 0.697 / 0.709; Jaccard 0.871 → 0.914; Nogueira 0.894 → 0.932. Bootstrap eksi tek mRMR AUC farkı +0.012, %95 GA [-0.007, +0.029]. Aralıkta sıfır yer aldı.
- **ResNet-18**: BrEaST AUC (tümü / tek mRMR / bootstrap) 0.744 / 0.803 / 0.794; Jaccard 0.535 → 0.608; Nogueira 0.683 → 0.745. Bootstrap eksi tek mRMR AUC farkı -0.010, %95 GA [-0.027, +0.007]. Aralıkta sıfır yer aldı.
- **DeiT-Tiny**: BrEaST AUC (tümü / tek mRMR / bootstrap) 0.802 / 0.760 / 0.753; Jaccard 0.569 → 0.583; Nogueira 0.693 → 0.704. Bootstrap eksi tek mRMR AUC farkı -0.007, %95 GA [-0.024, +0.010]. Aralıkta sıfır yer aldı.

Seçim kararlılığı ve dış test AUC’si ayrı sonuçlar olarak yorumlandı.

## Kaynaklar ve sınırlar

- [Ding ve Peng: mRMR-FCQ](https://ranger.uta.edu/~chqding/papers/mRMR_JBCB.pdf)
- [Nogueira vd.: seçim kararlılığı](https://www.jmlr.org/papers/v18/17-514.html)
- Öznitelik temsilleri ortak sınıflandırma protokolüyle karşılaştırıldı.
  Lezyon bölgesi uzman maskesiyle belirlendi. BUSI için görüntü düzeyinde değerlendirme yapıldı.
