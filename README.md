# Meme Kanseri Tanı Sınıflandırması

Bu proje, **Türkiye Yapay Zeka Akademisi Makine Öğrenmesi Final Ödevi** kapsamında hazırlanmıştır.

## Projenin Amacı

Amaç, bir tümör örneğinin **malign (kötü huylu)** olup olmadığını temel makine öğrenmesi yöntemleriyle tahmin eden uçtan uca bir sınıflandırma projesi oluşturmaktır.

Proje; veri inceleme, veri ön işleme, aykırı değer analizi, öznitelik mühendisliği, öznitelik seçimi, model karşılaştırma, çapraz doğrulama, hiperparametre ayarlama ve model açıklanabilirliği adımlarını içermektedir.

> Bu çalışma yalnızca eğitim amaçlıdır ve tıbbi tanı amacıyla kullanılamaz.

## Veri Seti

Projede `scikit-learn` içindeki **Wisconsin Diagnostic Breast Cancer** veri seti kullanılmıştır.

- 569 gözlem
- 30 temel sayısal öznitelik
- Problem türü: Sınıflandırma
- Hedef değişken: `malignant`
- `0 = benign (iyi huylu)`
- `1 = malignant (kötü huylu)`

Veri seti doğrudan `sklearn.datasets.load_breast_cancer` fonksiyonu ile yüklendiği için ayrıca bir CSV dosyası gerekmemektedir.

## Uygulanan Adımlar

1. Veri setinin yüklenmesi
2. İlk satırların, veri boyutunun, veri tiplerinin ve temel istatistiklerin incelenmesi
3. Eksik değer kontrolü
4. IQR yöntemi ile aykırı değer analizi
5. Öznitelik mühendisliği
6. Kategorik değişken için One-Hot Encoding
7. Sayısal değişkenler için StandardScaler
8. ANOVA F-test (`SelectKBest`) ile öznitelik seçimi
9. Train / validation / test ayrımı
10. Logistic Regression eğitimi
11. KNN eğitimi
12. Decision Tree eğitimi
13. Random Forest eğitimi
14. Validation metrikleriyle model karşılaştırması
15. 5-Fold çapraz doğrulama
16. En iyi model için GridSearchCV
17. Test seti değerlendirmesi
18. Permutation Importance ile açıklanabilirlik

## Üretilen Öznitelikler

Projede en az iki yeni öznitelik üretilmiştir:

- `radius_perimeter_ratio`: Ortalama yarıçap / ortalama çevre oranı
- `area_compactness_interaction`: Ortalama alan ile kompaktlık etkileşimi
- `radius_group`: Ortalama yarıçapa göre small / medium / large kategorisi

`radius_group` değişkeni One-Hot Encoding ile sayısal forma dönüştürülmektedir.

## Kullanılan Modeller

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest

Ana model seçim metriği **F1-score** olarak belirlenmiştir. Bunun yanında Accuracy, Precision ve Recall değerleri de raporlanmaktadır.

## Hiperparametre Ayarlama

Validation F1-score'a göre en başarılı model seçildikten sonra `GridSearchCV` ile basit bir hiperparametre araması yapılmaktadır.

Grid Search sırasında 5-fold stratified cross-validation kullanılmaktadır.

## Kurulum

Gerekli kütüphaneleri yüklemek için:

```bash
pip install -r requirements.txt
```

## Çalıştırma

Projeyi çalıştırmak için:

```bash
python main.py
```

## Örnek Sonuç

Sabit `random_state` ile yapılan test çalışmasında model karşılaştırmasında **Random Forest** en başarılı validation F1-score değerini vermiştir.

GridSearchCV sonrasında test setinde yaklaşık olarak:

- Accuracy: **0.965**
- Precision: **0.939**
- Recall: **0.969**
- F1-score: **0.954**

elde edilmiştir.

Sonuçlar kullanılan `scikit-learn` sürümüne göre çok küçük farklılıklar gösterebilir.

## Model Açıklanabilirliği

Bonus bölümünde `Permutation Importance` kullanılmıştır. Böylece en iyi modelin tahminlerinde hangi değişkenlerin daha etkili olduğu incelenmektedir.

## Sınırlılıklar

- Veri seti yalnızca 569 gözlem içermektedir.
- Sonuçlar farklı veri kaynaklarında değişebilir.
- Üretilen öznitelikler temel seviyededir.
- Bu proje gerçek bir klinik karar sistemi değildir.
