"""
Türkiye Yapay Zeka Akademisi - Makine Öğrenmesi Final Ödevi

Proje:
Meme Kanseri Tanı Sınıflandırması

Amaç:
Scikit-learn içindeki Wisconsin Diagnostic Breast Cancer veri setini
kullanarak bir örneğin malign (kötü huylu) olup olmadığını tahmin eden
uçtan uca bir makine öğrenmesi akışı kurmak.

Uygulanan adımlar:
- Veri inceleme
- Eksik değer kontrolü
- Aykırı değer analizi
- Öznitelik mühendisliği
- Kategorik encoding
- Ölçekleme
- Öznitelik seçimi
- Train / validation / test bölme
- Dört farklı modelin eğitilmesi ve karşılaştırılması
- 5-fold çapraz doğrulama
- GridSearchCV ile hiperparametre ayarlama
- Test metrikleri
- Permutation Importance ile açıklanabilirlik

Kullanılan kütüphaneler:
- pandas
- numpy
- scikit-learn

Çalıştırma:
1. pip install -r requirements.txt
2. python main.py

Not:
Bu proje yalnızca eğitim amaçlıdır ve tıbbi tanı amacıyla kullanılamaz.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 21


# ---------------------------------------------------------
# 1) VERİ SETİNİ YÜKLEME
# ---------------------------------------------------------

data = load_breast_cancer(as_frame=True)
df = data.frame.copy()

# Scikit-learn veri setinde target:
# 0 = malignant, 1 = benign
# Bu projede pozitif sınıfın malign olması için hedefi yeniden tanımlıyoruz.
df["malignant"] = (df["target"] == 0).astype(int)
df.drop(columns="target", inplace=True)

print("=" * 75)
print("VERİ SETİ VE PROBLEM TÜRÜ")
print("=" * 75)
print("Veri seti: Wisconsin Diagnostic Breast Cancer")
print("Problem türü: Sınıflandırma")
print("Hedef değişken: malignant")
print("0 = benign (iyi huylu), 1 = malignant (kötü huylu)")


# ---------------------------------------------------------
# 2) TEMEL VERİ İNCELEME
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("TEMEL VERİ İNCELEME")
print("=" * 75)

print("\nİlk 5 satır:")
print(df.head())

print("\nVeri setinin boyutu (satır, sütun):")
print(df.shape)

print("\nVeri tipleri:")
print(df.dtypes)

print("\nTemel istatistikler:")
print(df.describe().T)

print("\nHedef değişken dağılımı:")
print(df["malignant"].value_counts())

print("\nHedef değişken oranları:")
print(df["malignant"].value_counts(normalize=True).round(3))


# ---------------------------------------------------------
# 3) EKSİK DEĞER KONTROLÜ
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("EKSİK DEĞER KONTROLÜ")
print("=" * 75)

missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])

if missing_values.sum() == 0:
    print("Veri setinde eksik değer bulunmamaktadır.")
else:
    print(
        "Eksik değerler model Pipeline'ında sayısal değişkenler için "
        "median, kategorik değişkenler için en sık değer ile doldurulacaktır."
    )


# ---------------------------------------------------------
# 4) AYKIRI DEĞER ANALİZİ
# ---------------------------------------------------------

def iqr_outlier_counts(dataframe, columns):
    """IQR yöntemine göre sütunlardaki aykırı değer sayılarını döndürür."""
    counts = {}

    for column in columns:
        q1 = dataframe[column].quantile(0.25)
        q3 = dataframe[column].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        count = (
            (dataframe[column] < lower_bound)
            | (dataframe[column] > upper_bound)
        ).sum()

        counts[column] = int(count)

    return pd.Series(counts).sort_values(ascending=False)


original_numeric_columns = [
    column for column in df.columns if column != "malignant"
]

outlier_counts = iqr_outlier_counts(df, original_numeric_columns)

print("\n" + "=" * 75)
print("AYKIRI DEĞER ANALİZİ")
print("=" * 75)

print("\nEn fazla aykırı değer içeren ilk 10 değişken:")
print(outlier_counts.head(10))

print(
    "\nYorum: Veri seti küçük ve ölçümler gerçek biyolojik farklılıkları "
    "temsil edebileceği için aykırı gözlemler silinmemiştir. "
    "Modelleme aşamasında sayısal değişkenler ölçeklenmektedir."
)


# ---------------------------------------------------------
# 5) ÖZNİTELİK MÜHENDİSLİĞİ
# ---------------------------------------------------------

# Öznitelik 1: Ortalama yarıçap / ortalama çevre oranı
df["radius_perimeter_ratio"] = (
    df["mean radius"] / (df["mean perimeter"] + 1e-8)
)

# Öznitelik 2: Ortalama alan ve kompaktlık etkileşimi
df["area_compactness_interaction"] = (
    df["mean area"] * df["mean compactness"]
)

# Öznitelik 3: Kategorik yarıçap grubu
# Bu değişken daha sonra One-Hot Encoding ile sayısal forma dönüştürülecek.
df["radius_group"] = pd.cut(
    df["mean radius"],
    bins=[-np.inf, 12, 16, np.inf],
    labels=["small", "medium", "large"],
).astype("object")

print("\n" + "=" * 75)
print("ÖZNİTELİK MÜHENDİSLİĞİ")
print("=" * 75)

print(
    df[
        [
            "mean radius",
            "mean perimeter",
            "radius_perimeter_ratio",
            "area_compactness_interaction",
            "radius_group",
        ]
    ].head()
)


# ---------------------------------------------------------
# 6) X VE y AYIRMA
# ---------------------------------------------------------

X = df.drop(columns="malignant")
y = df["malignant"]


# ---------------------------------------------------------
# 7) TRAIN - VALIDATION - TEST BÖLME
#    %70 Train - %15 Validation - %15 Test
# ---------------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp,
)

print("\n" + "=" * 75)
print("VERİ BÖLME")
print("=" * 75)

print("Train boyutu     :", X_train.shape)
print("Validation boyutu:", X_val.shape)
print("Test boyutu      :", X_test.shape)

print("\nTrain hedef dağılımı:")
print(y_train.value_counts(normalize=True).round(3))


# ---------------------------------------------------------
# 8) ÖN İŞLEME
#    - Sayısal: median + StandardScaler
#    - Kategorik: en sık değer + One-Hot Encoding
# ---------------------------------------------------------

numeric_features = [
    column for column in X.columns if column != "radius_group"
]

categorical_features = ["radius_group"]

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)


# ---------------------------------------------------------
# 9) ÖZNİTELİK SEÇİMİ
# ---------------------------------------------------------

# ANOVA F-test ile en anlamlı öznitelikler seçiliyor.
# İlk model karşılaştırmasında k=18 kullanıyoruz.
selector = SelectKBest(
    score_func=f_classif,
    k=18,
)


# ---------------------------------------------------------
# 10) MODELLER
# ---------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42,
        class_weight="balanced",
    ),
    "KNN": KNeighborsClassifier(
        n_neighbors=7,
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42,
        class_weight="balanced",
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        class_weight="balanced",
    ),
}


# ---------------------------------------------------------
# 11) MODEL EĞİTİMİ + VALIDATION KARŞILAŞTIRMASI
#     + 5-FOLD ÇAPRAZ DOĞRULAMA
# ---------------------------------------------------------

validation_results = {}
trained_pipelines = {}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

print("\n" + "=" * 75)
print("MODEL KARŞILAŞTIRMA")
print("=" * 75)

for model_name, model in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("selector", clone(selector)),
            ("model", model),
        ]
    )

    pipeline.fit(X_train, y_train)
    validation_pred = pipeline.predict(X_val)

    accuracy = accuracy_score(y_val, validation_pred)
    precision = precision_score(
        y_val,
        validation_pred,
        zero_division=0,
    )
    recall = recall_score(
        y_val,
        validation_pred,
        zero_division=0,
    )
    f1 = f1_score(
        y_val,
        validation_pred,
        zero_division=0,
    )

    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )

    validation_results[model_name] = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cv_f1_mean": cv_scores.mean(),
    }

    trained_pipelines[model_name] = pipeline

    print(f"\n{model_name}")
    print("-" * len(model_name))
    print(f"Validation Accuracy : {accuracy:.3f}")
    print(f"Validation Precision: {precision:.3f}")
    print(f"Validation Recall   : {recall:.3f}")
    print(f"Validation F1-score : {f1:.3f}")
    print(f"5-Fold CV F1 Ort.   : {cv_scores.mean():.3f}")


results_df = pd.DataFrame(validation_results).T
results_df = results_df.sort_values(
    by="f1",
    ascending=False,
)

print("\nValidation karşılaştırma tablosu:")
print(results_df.round(3))

best_model_name = results_df.index[0]

print(
    f"\nValidation F1-score'a göre seçilen model: "
    f"{best_model_name}"
)


# ---------------------------------------------------------
# 12) EN İYİ MODEL İÇİN HİPERPARAMETRE AYARLAMA
# ---------------------------------------------------------

# Train ve validation verisini birleştiriyoruz.
# Test seti bu aşamada kesinlikle kullanılmıyor.
X_train_val = pd.concat(
    [X_train, X_val],
    axis=0,
)

y_train_val = pd.concat(
    [y_train, y_val],
    axis=0,
)

base_pipeline = Pipeline(
    steps=[
        ("preprocessor", clone(preprocessor)),
        (
            "selector",
            SelectKBest(
                score_func=f_classif,
                k=18,
            ),
        ),
        ("model", clone(models[best_model_name])),
    ]
)

param_grids = {
    "Logistic Regression": {
        "selector__k": [12, 18, 24, "all"],
        "model__C": [0.01, 0.1, 1, 10],
        "model__class_weight": [None, "balanced"],
    },
    "KNN": {
        "selector__k": [12, 18, 24, "all"],
        "model__n_neighbors": [3, 5, 7, 9, 11],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    },
    "Decision Tree": {
        "selector__k": [12, 18, 24, "all"],
        "model__max_depth": [3, 5, 8, None],
        "model__min_samples_split": [2, 5, 10],
        "model__criterion": ["gini", "entropy"],
    },
    "Random Forest": {
        "selector__k": [12, 18, 24, "all"],
        "model__n_estimators": [150, 250],
        "model__max_depth": [None, 6, 10],
        "model__min_samples_split": [2, 5],
        "model__max_features": ["sqrt"],
    },
}

grid_search = GridSearchCV(
    estimator=base_pipeline,
    param_grid=param_grids[best_model_name],
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)

print("\n" + "=" * 75)
print("GRID SEARCH")
print("=" * 75)

grid_search.fit(
    X_train_val,
    y_train_val,
)

print("En iyi CV F1-score:", round(grid_search.best_score_, 3))
print("En iyi parametreler:")

for parameter, value in grid_search.best_params_.items():
    print(f"  {parameter}: {value}")

best_model = grid_search.best_estimator_


# ---------------------------------------------------------
# 13) TEST SETİ DEĞERLENDİRMESİ
# ---------------------------------------------------------

test_pred = best_model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_pred)
test_precision = precision_score(
    y_test,
    test_pred,
    zero_division=0,
)
test_recall = recall_score(
    y_test,
    test_pred,
    zero_division=0,
)
test_f1 = f1_score(
    y_test,
    test_pred,
    zero_division=0,
)
test_cm = confusion_matrix(y_test, test_pred)

print("\n" + "=" * 75)
print("TEST SONUÇLARI")
print("=" * 75)

print("Seçilen model:", best_model_name)
print(f"Accuracy : {test_accuracy:.3f}")
print(f"Precision: {test_precision:.3f}")
print(f"Recall   : {test_recall:.3f}")
print(f"F1-score : {test_f1:.3f}")

print("\nConfusion Matrix:")
print(test_cm)


# ---------------------------------------------------------
# 14) BONUS: AÇIKLANABİLİRLİK
#     PERMUTATION IMPORTANCE
# ---------------------------------------------------------

importance_result = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="f1",
    n_repeats=10,
    random_state=42,
    n_jobs=-1,
)

feature_importance_df = pd.DataFrame(
    {
        "feature": X_test.columns,
        "importance": importance_result.importances_mean,
    }
).sort_values(
    by="importance",
    ascending=False,
)

print("\n" + "=" * 75)
print("BONUS - PERMUTATION IMPORTANCE")
print("=" * 75)

print("\nEn önemli ilk 10 değişken:")
print(feature_importance_df.head(10).to_string(index=False))


# ---------------------------------------------------------
# 15) SONUÇ YORUMU
# ---------------------------------------------------------

top_features = feature_importance_df.head(3)["feature"].tolist()

print("\n" + "=" * 75)
print("SONUÇ YORUMU")
print("=" * 75)

print(
    f"Validation sonuçlarında en yüksek F1-score "
    f"{best_model_name} modeli tarafından elde edilmiştir. "
    f"GridSearchCV sonrasında model test verisi üzerinde "
    f"{test_f1:.3f} F1-score ve {test_accuracy:.3f} accuracy "
    f"değerine ulaşmıştır."
)

print(
    "\nPermutation Importance sonucunda öne çıkan değişkenlerden bazıları: "
    + ", ".join(top_features)
    + "."
)

print(
    "\nSınırlılıklar: Veri seti yalnızca 569 örnekten oluşmaktadır. "
    "Bu nedenle sonuçlar daha büyük ve farklı kaynaklardan gelen veri "
    "setlerinde değişebilir. Ayrıca üretilen yeni öznitelikler basit "
    "ilişkilere dayanmaktadır. Model gerçek bir klinik karar sistemi "
    "olarak kullanılmamalıdır."
)
