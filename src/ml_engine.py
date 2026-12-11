"""10 sınıflandırma algoritması, hiperparametre şemaları, QThread eğitim işçisi ve metrikler."""
from __future__ import annotations

import ast
import copy
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from PySide6.QtCore import QThread, Signal
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data_processor import RANDOM_STATE, prepare_target_dataset

try:
    from lightgbm import LGBMClassifier

    HAS_LIGHTGBM = True
except ImportError:
    LGBMClassifier = None
    HAS_LIGHTGBM = False

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except ImportError:
    CatBoostClassifier = None
    HAS_CATBOOST = False

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None
    HAS_XGBOOST = False


@dataclass(frozen=True)
class ModelSpec:
    """Bir sınıflandırma algoritmasının arayüz ve çalışma zamanı tanımı."""

    name: str
    available: bool
    default_checked: bool
    auto_scale: bool
    install_hint: str = ""


@dataclass(frozen=True)
class ParamSpec:
    """Tek bir model hiperparametresinin tip, aralık, seçenek ve açıklama tanımı."""

    key: str
    label: str
    kind: str  # "int", "float", "choice"
    default: Any
    description: str
    min_val: float = 0.0
    max_val: float = 100.0
    step: float = 1.0
    decimals: int = 2
    special_zero_text: str = ""  # Örn. "Sınırsız (None)"
    choices: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ModelGuide:
    """Bir modelin genel açıklaması ve tüm düzenlenebilir parametreleri."""

    overview: str
    params: Tuple[ParamSpec, ...]


MODEL_SPECS: List[ModelSpec] = [
    ModelSpec("LightGBM", HAS_LIGHTGBM, True, False, "pip install lightgbm"),
    ModelSpec("CatBoost", HAS_CATBOOST, False, False, "pip install catboost"),
    ModelSpec("XGBoost", HAS_XGBOOST, False, False, "pip install xgboost"),
    ModelSpec("HistGradientBoosting", True, True, False),
    ModelSpec("Random Forest", True, True, False),
    ModelSpec("Extra Trees", True, False, False),
    ModelSpec("Decision Tree", True, False, False),
    ModelSpec("Lojistik Regresyon", True, False, True),
    ModelSpec("K-En Yakın Komşu (KNN)", True, False, True),
    ModelSpec("Yapay Sinir Ağı (MLP)", True, False, True),
]

SCALE_SENSITIVE_MODELS = {spec.name for spec in MODEL_SPECS if spec.auto_scale}

MODEL_GUIDES: Dict[str, ModelGuide] = {
    "LightGBM": ModelGuide(
        overview=(
            "Yaprak odaklı (leaf-wise) büyüyen hızlı bir Gradyan Artırma (Gradient Boosting) "
            "algoritmasıdır. Büyük veri setlerinde çok hızlı eğitilir ve yüksek doğruluk sunar."
        ),
        params=(
            ParamSpec(
                "n_estimators",
                "Ağaç Sayısı (n_estimators)",
                "int",
                200,
                "Ardışık olarak kurulacak karar ağacı sayısı. Artırmak öğrenme kapasitesini artırır "
                "ancak çok yüksek değerler eğitim süresini uzatır ve aşırı öğrenmeye (overfitting) yol açabilir.",
                50, 1500, 25,
            ),
            ParamSpec(
                "learning_rate",
                "Öğrenme Hızı (learning_rate)",
                "float",
                0.06,
                "Her yeni ağacın toplam tahmine katkı oranı. Küçük değerler (0.01–0.05) daha iyi genelleme "
                "sağlar ancak daha fazla ağaç (n_estimators) gerektirir.",
                0.01, 0.50, 0.01, decimals=3,
            ),
            ParamSpec(
                "num_leaves",
                "Yaprak Sayısı (num_leaves)",
                "int",
                31,
                "Bir ağaçtaki maksimum yaprak sayısı. LightGBM'de model karmaşıklığını belirleyen ana "
                "parametredir; artırılması karmaşık örüntüleri yakalar ama overfitting riskini yükseltir.",
                7, 255, 4,
            ),
            ParamSpec(
                "max_depth",
                "Maksimum Derinlik (max_depth)",
                "int",
                0,
                "Her ağacın inebileceği maksimum seviye. 'Sınırsız' bırakıldığında derinliği num_leaves "
                "belirler; aşırı öğrenmeyi dizginlemek için 5–15 arası sınır koyabilirsiniz.",
                0, 50, 1, special_zero_text="Sınırsız (-1)",
            ),
            ParamSpec(
                "min_child_samples",
                "Yaprak Başına Min. Örnek (min_child_samples)",
                "int",
                20,
                "Bir yaprak düğümde bulunması gereken en az veri sayısı. Büyük veri setlerinde yükseltmek "
                "gürültüye karşı korur; küçük veri setlerinde düşürülmelidir.",
                5, 200, 5,
            ),
            ParamSpec(
                "subsample",
                "Alt Örnekleme Oranı (subsample)",
                "float",
                1.0,
                "Her ağaç kurulurken eğitim verisinin yüzde kaçının rastgele kullanılacağını belirler. "
                "1.0'dan küçük değerler çeşitlilik katar ve ezberlemeyi azaltır.",
                0.40, 1.00, 0.05, decimals=2,
            ),
            ParamSpec(
                "class_weight",
                "Sınıf Ağırlıklandırma (class_weight)",
                "choice",
                "balanced",
                "'balanced' seçildiğinde azınlık sınıflara otomatik olarak daha yüksek ağırlık verilir; "
                "dengesiz veri setlerinde Macro F1 ve Recall değerini iyileştirir.",
                choices=("balanced", "Yok (None)"),
            ),
        ),
    ),
    "CatBoost": ModelGuide(
        overview=(
            "Simetrik (oblivious) karar ağaçları kullanan, varsayılan ayarlarıyla bile kararlı ve "
            "aşırı öğrenmeye karşı dirençli bir Gradyan Artırma algoritmasıdır."
        ),
        params=(
            ParamSpec(
                "iterations",
                "İterasyon / Ağaç Sayısı (iterations)",
                "int",
                300,
                "Eğitilecek toplam karar ağacı sayısı. Daha yüksek değerler modeli güçlendirir fakat "
                "eğitim süresini doğrusal olarak artırır.",
                50, 1500, 50,
            ),
            ParamSpec(
                "learning_rate",
                "Öğrenme Hızı (learning_rate)",
                "float",
                0.08,
                "Her iterasyonda hata düzeltme adımının büyüklüğü. Küçük değerler daha hassas öğrenme sağlar.",
                0.01, 0.50, 0.01, decimals=3,
            ),
            ParamSpec(
                "depth",
                "Ağaç Derinliği (depth)",
                "int",
                6,
                "Simetrik ağaçların derinliği. 4–8 arası çoğu problemde idealdir; 8 üzeri eğitim süresini "
                "ve bellek kullanımını ciddi oranda artırır.",
                3, 10, 1,
            ),
            ParamSpec(
                "l2_leaf_reg",
                "L2 Düzenlileştirme (l2_leaf_reg)",
                "float",
                3.0,
                "Yaprak ağırlıklarına uygulanan L2 ceza katsayısı. Artırıldığında aşırı öğrenme (overfitting) azalır.",
                1.0, 20.0, 0.5, decimals=1,
            ),
            ParamSpec(
                "auto_class_weights",
                "Otomatik Sınıf Ağırlığı (auto_class_weights)",
                "choice",
                "Balanced",
                "'Balanced' sınıf sıklığına göre ters orantılı ağırlık verir; 'SqrtBalanced' daha yumuşak "
                "dengeleme yapar.",
                choices=("Balanced", "SqrtBalanced", "Yok (None)"),
            ),
        ),
    ),
    "XGBoost": ModelGuide(
        overview=(
            "Düzenlileştirilmiş (L1/L2) hızlı histogram tabanlı Gradyan Artırma kütüphanesidir. "
            "Yarışmalarda ve tablo verilerinde yüksek performansıyla öne çıkar."
        ),
        params=(
            ParamSpec(
                "n_estimators",
                "Ağaç Sayısı (n_estimators)",
                "int",
                180,
                "Modelin oluşturacağı toplam ağaç sayısı. Yüksek değerler öğrenmeyi artırır ancak süreyi uzatır.",
                50, 1500, 25,
            ),
            ParamSpec(
                "learning_rate",
                "Öğrenme Hızı (learning_rate)",
                "float",
                0.10,
                "Her ağacın katkısını ölçekler. Düşük değerler daha fazla ağaçla birlikte genellemeyi iyileştirir.",
                0.01, 0.50, 0.01, decimals=3,
            ),
            ParamSpec(
                "max_depth",
                "Maksimum Derinlik (max_depth)",
                "int",
                6,
                "Her ağacın maksimum derinliği. 3–8 arası dengelidir; yüksek değerler karmaşık etkileşimleri "
                "öğrenir ancak ezberleme riski taşır.",
                2, 16, 1,
            ),
            ParamSpec(
                "subsample",
                "Satır Alt Örnekleme (subsample)",
                "float",
                1.0,
                "Her ağaç için eğitim satırlarının ne kadarının rastgele seçileceği (0.4–1.0 arası).",
                0.40, 1.00, 0.05, decimals=2,
            ),
            ParamSpec(
                "colsample_bytree",
                "Öznitelik Alt Örnekleme (colsample_bytree)",
                "float",
                1.0,
                "Her ağaç kurulurken sütunların (özniteliklerin) yüzde kaçının dikkate alınacağı.",
                0.40, 1.00, 0.05, decimals=2,
            ),
            ParamSpec(
                "reg_lambda",
                "L2 Düzenlileştirme (reg_lambda)",
                "float",
                1.0,
                "Ağaç ağırlıkları üzerindeki L2 ceza terimi. Büyük değerler modeli daha tutucu kılar.",
                0.0, 20.0, 0.5, decimals=1,
            ),
        ),
    ),
    "HistGradientBoosting": ModelGuide(
        overview=(
            "Scikit-learn'ün LightGBM'den esinlenen, sürekli verileri histogram kutularına bölerek "
            "büyük veri setlerinde çok hızlı çalışan yerel Gradyan Artırma modelidir."
        ),
        params=(
            ParamSpec(
                "max_iter",
                "Maksimum İterasyon (max_iter)",
                "int",
                180,
                "Oluşturulacak maksimum ağaç sayısı. Erken durdurma açıksa bundan önce de durabilir.",
                30, 800, 20,
            ),
            ParamSpec(
                "learning_rate",
                "Öğrenme Hızı (learning_rate)",
                "float",
                0.06,
                "Her ağacın adımdaki ağırlığı. Küçük değerler daha pürüzsüz öğrenme sağlar.",
                0.01, 0.50, 0.01, decimals=3,
            ),
            ParamSpec(
                "max_leaf_nodes",
                "Maksimum Yaprak Sayısı (max_leaf_nodes)",
                "int",
                31,
                "Her ağaçtaki maksimum yaprak düğüm sayısı. Küçük değerler ağaçları sade tutar.",
                7, 255, 4,
            ),
            ParamSpec(
                "max_depth",
                "Maksimum Derinlik (max_depth)",
                "int",
                0,
                "Ağaç derinliği üst sınırı. 'Sınırsız' bırakılırsa yaprak sayısı sınırı belirleyici olur.",
                0, 50, 1, special_zero_text="Sınırsız (None)",
            ),
            ParamSpec(
                "min_samples_leaf",
                "Yaprak Başına Min. Örnek (min_samples_leaf)",
                "int",
                20,
                "Bir yaprakta bulunabilecek en az örnek sayısı. Gürültüyü azaltmak için artırılabilir.",
                5, 200, 5,
            ),
            ParamSpec(
                "l2_regularization",
                "L2 Düzenlileştirme (l2_regularization)",
                "float",
                0.0,
                "Yaprak değerlerine uygulanan L2 cezası. Aşırı öğrenmeyi azaltmaya yardımcı olur.",
                0.0, 10.0, 0.5, decimals=1,
            ),
            ParamSpec(
                "early_stopping",
                "Erken Durdurma (early_stopping)",
                "choice",
                "True (Açık)",
                "Doğrulama kümesinde iyileşme durduğunda eğitimi otomatik keser (küçük veri setlerinde "
                "güvenlik için otomatik kapatılır).",
                choices=("True (Açık)", "False (Kapalı)"),
            ),
            ParamSpec(
                "class_weight",
                "Sınıf Ağırlıklandırma (class_weight)",
                "choice",
                "balanced",
                "Dengesiz sınıflarda azınlık sınıfların etkisini dengelemek için 'balanced' seçilebilir.",
                choices=("balanced", "Yok (None)"),
            ),
        ),
    ),
    "Random Forest": ModelGuide(
        overview=(
            "Verinin farklı rastgele alt kümeleri üzerinde çok sayıda bağımsız karar ağacı eğitip "
            "çoğunluk oylaması yapan (Bagging) güçlü ve yorumlanabilir bir topluluk algoritmasıdır."
        ),
        params=(
            ParamSpec(
                "n_estimators",
                "Ağaç Sayısı (n_estimators)",
                "int",
                200,
                "Ormandaki toplam karar ağacı sayısı. Genellikle arttıkça tahmin varyansı düşer ve doğruluk "
                "istikrarlı hale gelir; ancak süre ve bellek artar.",
                20, 600, 20,
            ),
            ParamSpec(
                "criterion",
                "Bölünme Kriteri (criterion)",
                "choice",
                "gini",
                "Dalların kalitesini ölçen safsızlık işlevi. 'gini' daha hızlıdır; 'entropy' ve 'log_loss' "
                "bilgi kazancı temelli bölünmeler üretir.",
                choices=("gini", "entropy", "log_loss"),
            ),
            ParamSpec(
                "max_depth",
                "Maksimum Derinlik (max_depth)",
                "int",
                0,
                "Ağaçların büyüyebileceği en fazla seviye. 'Sınırsız' durumda ağaçlar yapraklar saf olana kadar "
                "büyür; büyük veri setlerinde 15–30 arası sınır vermek belleği korur ve overfitting'i azaltır.",
                0, 60, 2, special_zero_text="Sınırsız (None)",
            ),
            ParamSpec(
                "min_samples_split",
                "Bölünme İçin Min. Örnek (min_samples_split)",
                "int",
                2,
                "Bir iç düğümün ikiye bölünebilmesi için gereken minimum örnek sayısı. Artırmak ağacı sadeleştirir.",
                2, 50, 1,
            ),
            ParamSpec(
                "min_samples_leaf",
                "Yaprak Başına Min. Örnek (min_samples_leaf)",
                "int",
                2,
                "Son yaprak düğümde kalması gereken minimum örnek sayısı. 1 bırakılırsa gürültüyü ezberleyebilir; "
                "2–10 arası daha pürüzsüz karar sınırları verir.",
                1, 50, 1,
            ),
            ParamSpec(
                "max_features",
                "Bölünmede Aday Öznitelik (max_features)",
                "choice",
                "sqrt",
                "Her bölünmede incelenecek rastgele öznitelik sayısı. 'sqrt' sınıflandırma için standarttır; "
                "'Tümü (1.0)' ağaçları birbirine benzetir, 'log2' çeşitliliği artırır.",
                choices=("sqrt", "log2", "Tümü (1.0)"),
            ),
            ParamSpec(
                "class_weight",
                "Sınıf Ağırlıklandırma (class_weight)",
                "choice",
                "balanced",
                "'balanced' tüm veri setine göre, 'balanced_subsample' ise her ağacın kendi alt örneğine göre "
                "sınıf ağırlıklarını dengeler.",
                choices=("balanced", "balanced_subsample", "Yok (None)"),
            ),
        ),
    ),
    "Extra Trees": ModelGuide(
        overview=(
            "Random Forest'a benzer ancak eşik değerlerini en iyi noktadan değil rastgele seçtiği için "
            "daha hızlı eğitilen ve varyansı azaltabilen Ekstra Rastgeleleştirilmiş Ağaçlar topluluğudur."
        ),
        params=(
            ParamSpec(
                "n_estimators",
                "Ağaç Sayısı (n_estimators)",
                "int",
                200,
                "Topluluktaki ağaç sayısı. Yüksek değerler daha kararlı sonuç üretir.",
                20, 600, 20,
            ),
            ParamSpec(
                "criterion",
                "Bölünme Kriteri (criterion)",
                "choice",
                "gini",
                "Düğüm bölünme kalitesi ölçütü ('gini', 'entropy' veya 'log_loss').",
                choices=("gini", "entropy", "log_loss"),
            ),
            ParamSpec(
                "max_depth",
                "Maksimum Derinlik (max_depth)",
                "int",
                0,
                "Ağaç derinliği üst sınırı. 'Sınırsız' durumda tam derinliğe iner.",
                0, 60, 2, special_zero_text="Sınırsız (None)",
            ),
            ParamSpec(
                "min_samples_split",
                "Bölünme İçin Min. Örnek (min_samples_split)",
                "int",
                2,
                "Düğüm bölünmesi için gereken minimum örnek sayısı.",
                2, 50, 1,
            ),
            ParamSpec(
                "min_samples_leaf",
                "Yaprak Başına Min. Örnek (min_samples_leaf)",
                "int",
                2,
                "Yaprak düğümlerdeki minimum örnek sayısı.",
                1, 50, 1,
            ),
            ParamSpec(
                "max_features",
                "Bölünmede Aday Öznitelik (max_features)",
                "choice",
                "sqrt",
                "Her düğümde denenecek rastgele öznitelik alt kümesi boyutu.",
                choices=("sqrt", "log2", "Tümü (1.0)"),
            ),
            ParamSpec(
                "class_weight",
                "Sınıf Ağırlıklandırma (class_weight)",
                "choice",
                "balanced",
                "Dengesiz sınıf dağılımında azınlık sınıfları destekler.",
                choices=("balanced", "balanced_subsample", "Yok (None)"),
            ),
        ),
    ),
    "Decision Tree": ModelGuide(
        overview=(
            "Öznitelik eşiklerine göre veriyi kurallarla bölen tekil Karar Ağacı modelidir. "
            "Çok hızlıdır ve yorumlanması kolaydır ancak derinliği sınırlanmazsa kolayca ezberleyebilir."
        ),
        params=(
            ParamSpec(
                "criterion",
                "Bölünme Kriteri (criterion)",
                "choice",
                "gini",
                "Bölünme noktası seçilirken kullanılan safsızlık metriği.",
                choices=("gini", "entropy", "log_loss"),
            ),
            ParamSpec(
                "splitter",
                "Bölünme Stratejisi (splitter)",
                "choice",
                "best",
                "'best' her adımda en iyi bölünmeyi seçer; 'random' rastgele eşikler arasında en iyisini seçer.",
                choices=("best", "random"),
            ),
            ParamSpec(
                "max_depth",
                "Maksimum Derinlik (max_depth)",
                "int",
                0,
                "Tek bir ağaçta genelleme için en kritik ayardır. Aşırı öğrenmeyi önlemek için 5–20 arası "
                "değerler denenebilir.",
                0, 60, 1, special_zero_text="Sınırsız (None)",
            ),
            ParamSpec(
                "min_samples_split",
                "Bölünme İçin Min. Örnek (min_samples_split)",
                "int",
                2,
                "Bir düğümün dallanabilmesi için gereken minimum örnek sayısı.",
                2, 100, 1,
            ),
            ParamSpec(
                "min_samples_leaf",
                "Yaprak Başına Min. Örnek (min_samples_leaf)",
                "int",
                2,
                "Son yapraklarda bulunması gereken en az örnek sayısı. Artırmak ağacı budamaya benzer etki yapar.",
                1, 50, 1,
            ),
            ParamSpec(
                "class_weight",
                "Sınıf Ağırlıklandırma (class_weight)",
                "choice",
                "balanced",
                "Sınıf sıklığına göre ağırlık dengeler.",
                choices=("balanced", "Yok (None)"),
            ),
        ),
    ),
    "Lojistik Regresyon": ModelGuide(
        overview=(
            "Özniteliklerin doğrusal birleşimleri üzerinden sınıf olasılıklarını tahmin eden hızlı ve "
            "temel doğrusal sınıflandırıcıdır. Ölçek duyarlılığı nedeniyle StandardScaler otomatik uygulanır."
        ),
        params=(
            ParamSpec(
                "C",
                "Düzenlileştirme Tersi (C)",
                "float",
                1.0,
                "Düzenlileştirme gücünün tersidir. Küçük değerler (0.01–0.5) katsayıları küçülterek aşırı öğrenmeyi "
                "azaltır; büyük değerler eğitim verisine daha sıkı oturur.",
                0.01, 50.0, 0.1, decimals=2,
            ),
            ParamSpec(
                "solver",
                "Optimizasyon Çözücüsü (solver)",
                "choice",
                "lbfgs",
                "'lbfgs' orta/küçük boyutlu çok sınıflı verilerde hızlıdır; 'saga' çok büyük veri setlerinde "
                "tercih edilir; 'newton-cg' yakınsamada kararlıdır.",
                choices=("lbfgs", "saga", "newton-cg"),
            ),
            ParamSpec(
                "max_iter",
                "Maksimum İterasyon (max_iter)",
                "int",
                1000,
                "Optimizasyonun yakınsaması için izin verilen en fazla adım sayısı.",
                100, 5000, 100,
            ),
            ParamSpec(
                "class_weight",
                "Sınıf Ağırlıklandırma (class_weight)",
                "choice",
                "balanced",
                "'balanced' azınlık sınıflara kayıp fonksiyonunda daha fazla önem verir.",
                choices=("balanced", "Yok (None)"),
            ),
        ),
    ),
    "K-En Yakın Komşu (KNN)": ModelGuide(
        overview=(
            "Eğitim aşamasında kural çıkarmak yerine test örneğine uzayda en yakın K adet komşunun "
            "sınıfına bakarak karar veren örnek-tabanlı algoritmadır. StandardScaler otomatik uygulanır."
        ),
        params=(
            ParamSpec(
                "n_neighbors",
                "Komşu Sayısı K (n_neighbors)",
                "int",
                15,
                "Tahmin yapılırken oylamaya katılacak en yakın komşu sayısı. Çok küçük K (1–3) gürültüden "
                "etkilenir; büyük K sınırları yumuşatır fakat yerel detayları kaçırabilir.",
                1, 100, 1,
            ),
            ParamSpec(
                "weights",
                "Komşu Ağırlığı (weights)",
                "choice",
                "distance",
                "'uniform' tüm K komşuya eşit oy hakkı verir; 'distance' daha yakın olan komşuların oyunu "
                "uzaklara göre daha ağır sayar.",
                choices=("distance", "uniform"),
            ),
            ParamSpec(
                "metric",
                "Uzaklık Metriği (metric)",
                "choice",
                "minkowski",
                "Noktalar arası mesafe ölçütü. 'manhattan' mutlak farkları, 'euclidean' düz çizgi mesafesini, "
                "'minkowski' ise p parametresine göre genelleştirilmiş mesafeyi kullanır.",
                choices=("minkowski", "euclidean", "manhattan", "chebyshev"),
            ),
            ParamSpec(
                "p",
                "Minkowski Güç Parametresi (p)",
                "int",
                2,
                "Yalnızca metric='minkowski' iken kullanılır. p=1 Manhattan uzaklığına, p=2 Öklid uzaklığına eşittir.",
                1, 5, 1,
            ),
        ),
    ),
    "Yapay Sinir Ağı (MLP)": ModelGuide(
        overview=(
            "Çok Katmanlı Algılayıcı (Multi-Layer Perceptron) yapay sinir ağı modelidir. Gizli katmanlardaki "
            "doğrusal olmayan aktivasyonlarla karmaşık ilişkileri öğrenir. StandardScaler otomatik uygulanır."
        ),
        params=(
            ParamSpec(
                "hidden_layer_sizes",
                "Gizli Katman Mimarisi (hidden_layer_sizes)",
                "choice",
                "(128, 64)",
                "Gizli katmanların sayısı ve her katmandaki nöron adetleri. Daha geniş/derin mimariler karmaşık "
                "örüntüleri öğrenir ancak eğitim süresini uzatır.",
                choices=(
                    "(128, 64)",
                    "(64,)",
                    "(128,)",
                    "(64, 32)",
                    "(256, 128)",
                    "(256, 128, 64)",
                ),
            ),
            ParamSpec(
                "activation",
                "Aktivasyon Fonksiyonu (activation)",
                "choice",
                "relu",
                "'relu' modern sinir ağlarında hızlı ve etkilidir; 'tanh' (-1, 1) aralığında simetrik çıktı "
                "üretir; 'logistic' klasik sigmoid fonksiyonudur.",
                choices=("relu", "tanh", "logistic"),
            ),
            ParamSpec(
                "solver",
                "Optimizasyon Algoritması (solver)",
                "choice",
                "adam",
                "'adam' büyük veri setlerinde hızlı ve uyarlanabilir öğrenme sağlar; 'sgd' stokastik gradyan "
                "inişi, 'lbfgs' ise küçük veri setlerinde güçlüdür.",
                choices=("adam", "sgd", "lbfgs"),
            ),
            ParamSpec(
                "alpha",
                "L2 Ağırlık Cezası (alpha)",
                "float",
                0.0001,
                "Aşırı öğrenmeyi engellemek için ağ ağırlıklarına uygulanan düzenlileştirme katsayısı. "
                "Overfitting görülürse 0.001–0.05 aralığına artırılabilir.",
                0.0001, 1.0, 0.001, decimals=4,
            ),
            ParamSpec(
                "learning_rate_init",
                "Başlangıç Öğrenme Hızı (learning_rate_init)",
                "float",
                0.001,
                "adam ve sgd çözücülerinde ağırlık güncelleme adım boyutu. Çok büyük seçilirse eğitim kararsızlaşabilir.",
                0.0001, 0.1, 0.0005, decimals=4,
            ),
            ParamSpec(
                "max_iter",
                "Maksimum Epoch Sayısı (max_iter)",
                "int",
                200,
                "Ağın tüm eğitim verisi üzerinden geçeceği en fazla tur (epoch) sayısı.",
                50, 1000, 25,
            ),
            ParamSpec(
                "early_stopping",
                "Erken Durdurma (early_stopping)",
                "choice",
                "True (Açık)",
                "Eğitimin %10'luk doğrulama diliminde başarı iyileşmediğinde eğitimi erken durdurur "
                "(çok küçük veri setlerinde otomatik kapatılır).",
                choices=("True (Açık)", "False (Kapalı)"),
            ),
        ),
    ),
}


def get_default_model_params(model_name: Optional[str] = None) -> Dict[str, Any]:
    """Bir model veya tüm modeller için varsayılan parametre sözlüğünü döndürür."""
    if model_name is not None:
        guide = MODEL_GUIDES[model_name]
        return {p.key: p.default for p in guide.params}
    return {
        name: {p.key: p.default for p in guide.params}
        for name, guide in MODEL_GUIDES.items()
    }


def is_model_customized(model_name: str, current_params: Dict[str, Any]) -> bool:
    """Kullanıcının model parametrelerini varsayılandan değiştirip değiştirmediğini kontrol eder."""
    defaults = get_default_model_params(model_name)
    for key, def_val in defaults.items():
        cur_val = current_params.get(key, def_val)
        if isinstance(def_val, float):
            if abs(float(cur_val) - def_val) > 1e-6:
                return True
        elif cur_val != def_val:
            return True
    return False


def _parse_choice_value(val: Any) -> Any:
    """Arayüzdeki okunaklı seçenek metinlerini Python/sklearn değerlerine dönüştürür."""
    if val in ("Yok (None)", "None", None):
        return None
    if val == "Tümü (1.0)":
        return 1.0
    if val == "True (Açık)":
        return True
    if val == "False (Kapalı)":
        return False
    return val


def _build_base_estimator(
    model_name: str,
    n_classes: int,
    train_rows: int,
    params: Optional[Dict[str, Any]] = None,
) -> Any:
    """Seçilen algoritma adı ve kullanıcı parametrelerine göre sınıflandırıcıyı kurar."""
    cfg = copy.deepcopy(get_default_model_params(model_name))
    if params:
        cfg.update(params)

    small_data = train_rows < 150

    if model_name == "LightGBM":
        if not HAS_LIGHTGBM:
            raise ImportError("LightGBM kurulu değil (pip install lightgbm).")
        max_depth = int(cfg["max_depth"])
        min_child = min(int(cfg["min_child_samples"]), max(2, train_rows // 4))
        return LGBMClassifier(
            n_estimators=int(cfg["n_estimators"]),
            learning_rate=float(cfg["learning_rate"]),
            num_leaves=int(cfg["num_leaves"]),
            max_depth=-1 if max_depth <= 0 else max_depth,
            min_child_samples=min_child,
            subsample=float(cfg["subsample"]),
            subsample_freq=1 if float(cfg["subsample"]) < 1.0 else 0,
            class_weight=_parse_choice_value(cfg["class_weight"]),
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )

    if model_name == "CatBoost":
        if not HAS_CATBOOST:
            raise ImportError("CatBoost kurulu değil (pip install catboost).")
        return CatBoostClassifier(
            iterations=int(cfg["iterations"]),
            learning_rate=float(cfg["learning_rate"]),
            depth=int(cfg["depth"]),
            l2_leaf_reg=float(cfg["l2_leaf_reg"]),
            auto_class_weights=_parse_choice_value(cfg["auto_class_weights"]),
            verbose=0,
            random_seed=RANDOM_STATE,
            thread_count=-1,
        )

    if model_name == "XGBoost":
        if not HAS_XGBOOST:
            raise ImportError("XGBoost kurulu değil (pip install xgboost).")
        return XGBClassifier(
            n_estimators=int(cfg["n_estimators"]),
            learning_rate=float(cfg["learning_rate"]),
            max_depth=int(cfg["max_depth"]),
            subsample=float(cfg["subsample"]),
            colsample_bytree=float(cfg["colsample_bytree"]),
            reg_lambda=float(cfg["reg_lambda"]),
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            eval_metric="mlogloss",
        )

    if model_name == "HistGradientBoosting":
        max_depth = int(cfg["max_depth"])
        early_stop = bool(_parse_choice_value(cfg["early_stopping"])) and not small_data
        min_leaf = min(int(cfg["min_samples_leaf"]), max(2, train_rows // 4))
        return HistGradientBoostingClassifier(
            max_iter=int(cfg["max_iter"]),
            learning_rate=float(cfg["learning_rate"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            max_depth=None if max_depth <= 0 else max_depth,
            min_samples_leaf=min_leaf,
            l2_regularization=float(cfg["l2_regularization"]),
            early_stopping=early_stop,
            n_iter_no_change=10,
            class_weight=_parse_choice_value(cfg["class_weight"]),
            random_state=RANDOM_STATE,
        )

    if model_name == "Random Forest":
        max_depth = int(cfg["max_depth"])
        return RandomForestClassifier(
            n_estimators=int(cfg["n_estimators"]),
            criterion=str(cfg["criterion"]),
            max_depth=None if max_depth <= 0 else max_depth,
            min_samples_split=int(cfg["min_samples_split"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            max_features=_parse_choice_value(cfg["max_features"]),
            class_weight=_parse_choice_value(cfg["class_weight"]),
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )

    if model_name == "Extra Trees":
        max_depth = int(cfg["max_depth"])
        return ExtraTreesClassifier(
            n_estimators=int(cfg["n_estimators"]),
            criterion=str(cfg["criterion"]),
            max_depth=None if max_depth <= 0 else max_depth,
            min_samples_split=int(cfg["min_samples_split"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            max_features=_parse_choice_value(cfg["max_features"]),
            class_weight=_parse_choice_value(cfg["class_weight"]),
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )

    if model_name == "Decision Tree":
        max_depth = int(cfg["max_depth"])
        return DecisionTreeClassifier(
            criterion=str(cfg["criterion"]),
            splitter=str(cfg["splitter"]),
            max_depth=None if max_depth <= 0 else max_depth,
            min_samples_split=int(cfg["min_samples_split"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            class_weight=_parse_choice_value(cfg["class_weight"]),
            random_state=RANDOM_STATE,
        )

    if model_name == "Lojistik Regresyon":
        return LogisticRegression(
            C=float(cfg["C"]),
            solver=str(cfg["solver"]),
            max_iter=int(cfg["max_iter"]),
            class_weight=_parse_choice_value(cfg["class_weight"]),
            random_state=RANDOM_STATE,
        )

    if model_name == "K-En Yakın Komşu (KNN)":
        req_k = int(cfg["n_neighbors"])
        safe_k = min(req_k, max(1, train_rows - 1))
        return KNeighborsClassifier(
            n_neighbors=safe_k,
            weights=str(cfg["weights"]),
            metric=str(cfg["metric"]),
            p=int(cfg["p"]),
            n_jobs=-1,
        )

    if model_name == "Yapay Sinir Ağı (MLP)":
        layers_val = cfg["hidden_layer_sizes"]
        if isinstance(layers_val, str):
            layers_tuple = ast.literal_eval(layers_val)
        else:
            layers_tuple = tuple(layers_val)
        early_stop = bool(_parse_choice_value(cfg["early_stopping"])) and not small_data
        return MLPClassifier(
            hidden_layer_sizes=layers_tuple,
            activation=str(cfg["activation"]),
            solver=str(cfg["solver"]),
            alpha=float(cfg["alpha"]),
            learning_rate_init=float(cfg["learning_rate_init"]),
            max_iter=int(cfg["max_iter"]),
            early_stopping=early_stop,
            n_iter_no_change=10,
            random_state=RANDOM_STATE,
        )

    raise ValueError(f"Bilinmeyen model adı: {model_name}")


def build_model(
    model_name: str,
    n_classes: int,
    train_rows: int,
    numeric_cols: List[str],
    categorical_cols: List[str],
    use_scaler: bool = False,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[Pipeline, bool, List[str]]:
    """Sayısal ve kategorik ön işleme + sınıflandırıcı boru hattını oluşturur."""
    estimator = _build_base_estimator(model_name, n_classes, train_rows, params=params)
    scaled = bool(use_scaler or model_name in SCALE_SENSITIVE_MODELS)

    transformers = []
    transformed_names: List[str] = []

    if numeric_cols:
        num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scaled:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric_cols))
        transformed_names.extend(numeric_cols)

    if categorical_cols:
        cat_steps: List[Tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            ),
        ]
        if scaled:
            cat_steps.append(("scaler", StandardScaler()))
        transformers.append(("cat", Pipeline(cat_steps), categorical_cols))
        transformed_names.extend(categorical_cols)

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    pipeline = Pipeline([("prep", preprocessor), ("clf", estimator)])
    return pipeline, scaled, transformed_names


def _compute_feature_importance(
    pipeline: Pipeline,
    transformed_names: List[str],
    X_test: pd.DataFrame,
    y_test_enc: np.ndarray,
) -> Tuple[List[Tuple[str, float]], str]:
    """Tüm modeller için öznitelik önem sıralamasını yüzde (%) ağırlık olarak döndürür."""
    estimator = pipeline.named_steps["clf"]

    if hasattr(estimator, "feature_importances_"):
        raw_values = np.asarray(estimator.feature_importances_, dtype=float)
        feature_names = transformed_names
        method = "Model Yerleşik Önem (feature_importances_)"
    elif hasattr(estimator, "coef_"):
        coefs = np.asarray(estimator.coef_, dtype=float)
        raw_values = np.abs(coefs).mean(axis=0) if coefs.ndim > 1 else np.abs(coefs)
        feature_names = transformed_names
        method = "Ortalama Mutlak Katsayı (|coef_|)"
    else:
        sample_n = min(1500, len(X_test))
        sample_idx = X_test.sample(n=sample_n, random_state=RANDOM_STATE).index
        X_sub = X_test.loc[sample_idx]
        y_sub = y_test_enc[X_test.index.get_indexer(sample_idx)]
        perm = permutation_importance(
            pipeline,
            X_sub,
            y_sub,
            n_repeats=3,
            random_state=RANDOM_STATE,
            scoring="accuracy",
            n_jobs=-1,
        )
        raw_values = np.asarray(perm.importances_mean, dtype=float)
        feature_names = X_test.columns.tolist()
        method = "Permütasyon Önemi (permutation_importance)"

    raw_values = np.clip(raw_values, 0.0, None)
    total = float(raw_values.sum())
    if total > 0:
        percentages = (raw_values / total) * 100.0
    else:
        percentages = np.zeros_like(raw_values, dtype=float)

    ranked = sorted(
        zip(feature_names, [round(float(v), 2) for v in percentages]),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked, method


def train_and_evaluate(
    df: pd.DataFrame,
    features: List[str],
    feature_types: Dict[str, str],
    model_names: List[str],
    target_col: str,
    mode_code: str,
    target_mode_label: str,
    dataset_name: str = "dataset.csv",
    test_size: float = 0.2,
    use_scaler: bool = False,
    model_params: Optional[Dict[str, Dict[str, Any]]] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """Seçilen modelleri eğitir, değerlendirir ve sonuç sözlüğünü döndürür."""
    if not features:
        raise ValueError("En az bir öznitelik seçmelisiniz.")
    if not model_names:
        raise ValueError("En az bir sınıflandırma modeli seçmelisiniz.")

    def report(percent: int, message: str) -> None:
        if progress_callback is not None:
            progress_callback(percent, message)

    report(2, "Hedef sınıflar ve eğitim/test bölünmesi hazırlanıyor...")
    subset, y_series = prepare_target_dataset(df, target_col, mode_code)

    counts = y_series.value_counts()
    valid_classes = counts[counts >= 2].index
    mask = y_series.isin(valid_classes)
    subset = subset.loc[mask].reset_index(drop=True)
    y_series = y_series.loc[mask].reset_index(drop=True)

    n_classes = int(y_series.nunique())
    if n_classes < 2:
        raise ValueError(
            "Sınıflandırma için en az 2 geçerli sınıf (ve her sınıfta en az 2 örnek) gereklidir."
        )
    if n_classes > 250:
        raise ValueError(
            f"Seçilen hedef sütunda {n_classes} benzersiz değer var; bu sütun sürekli sayısal veya ID olabilir. "
            "Lütfen sınıflandırma için uygun bir hedef sütunu seçin."
        )

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_series.astype(str))
    class_labels = label_encoder.classes_.tolist()
    class_indices = np.arange(len(class_labels))

    min_test_rows = max(int(len(subset) * test_size), n_classes)
    if min_test_rows >= len(subset):
        raise ValueError(
            "Veri seti bu sınıf sayısı ve test oranı için çok küçük. Test oranını veya sınıf sayısını azaltın."
        )
    effective_test_size = min_test_rows / len(subset)

    X_train, X_test, y_train, y_test = train_test_split(
        subset[list(features)],
        y_encoded,
        test_size=effective_test_size,
        stratify=y_encoded,
        random_state=RANDOM_STATE,
    )

    numeric_cols = [f for f in features if feature_types.get(f, "numeric") != "categorical"]
    categorical_cols = [f for f in features if feature_types.get(f, "numeric") == "categorical"]

    model_results: Dict[str, Dict[str, Any]] = {}
    best_model_name: Optional[str] = None
    best_model_obj: Any = None
    best_score_tuple = (-1.0, -1.0)

    total_models = len(model_names)
    for idx, name in enumerate(model_names):
        base_pct = int(5 + (idx / total_models) * 90)
        report(base_pct, f"[{idx + 1}/{total_models}] {name} eğitiliyor...")

        user_cfg = model_params.get(name) if model_params else None
        pipeline, was_scaled, transformed_names = build_model(
            model_name=name,
            n_classes=n_classes,
            train_rows=len(X_train),
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            use_scaler=use_scaler,
            params=user_cfg,
        )
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        eval_pct = int(base_pct + (45 / total_models))
        report(
            eval_pct,
            f"[{idx + 1}/{total_models}] {name} test ediliyor ve öznitelik ağırlıkları hesaplanıyor...",
        )

        y_pred = pipeline.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        bal_acc = float(balanced_accuracy_score(y_test, y_pred))
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test,
            y_pred,
            labels=class_indices,
            zero_division=0,
        )
        macro_p = float(precision.mean())
        macro_r = float(recall.mean())
        macro_f1 = float(f1.mean())
        cm = confusion_matrix(y_test, y_pred, labels=class_indices)
        importance, imp_method = _compute_feature_importance(
            pipeline, transformed_names, X_test, y_test
        )

        per_class = [
            (
                class_labels[i],
                float(precision[i]),
                float(recall[i]),
                float(f1[i]),
                int(support[i]),
            )
            for i in range(len(class_labels))
        ]

        model_results[name] = {
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_precision": macro_p,
            "macro_recall": macro_r,
            "macro_f1": macro_f1,
            "train_time": float(train_time),
            "scaled": was_scaled,
            "confusion": cm,
            "per_class": per_class,
            "importance": importance,
            "importance_method": imp_method,
            "params": copy.deepcopy(user_cfg) if user_cfg else get_default_model_params(name),
        }

        score_tuple = (macro_f1, acc)
        if score_tuple > best_score_tuple:
            best_score_tuple = score_tuple
            best_model_name = name
            best_model_obj = pipeline

    report(100, "Eğitim ve değerlendirme tamamlandı.")

    best_bundle = {
        "dataset_name": dataset_name,
        "target_col": target_col,
        "model_name": best_model_name,
        "model": best_model_obj,
        "label_encoder": label_encoder,
        "features": list(features),
        "labels": class_labels,
        "target_mode": target_mode_label,
        "metrics": {
            k: v
            for k, v in model_results[best_model_name].items()
            if k
            in (
                "accuracy",
                "balanced_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "train_time",
            )
        }
        if best_model_name
        else {},
    }

    return {
        "dataset_name": dataset_name,
        "target_col": target_col,
        "models": model_results,
        "best_model_name": best_model_name,
        "best_bundle": best_bundle,
        "labels": class_labels,
        "features": list(features),
        "target_mode": target_mode_label,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }


def export_model_joblib(bundle: Dict[str, Any], file_path: str | Path) -> Path:
    """En iyi eğitilmiş model paketini .joblib olarak diske kaydeder."""
    target = Path(file_path)
    joblib.dump(bundle, target, compress=3)
    return target


class TrainingWorker(QThread):
    """Arayüzü dondurmadan arka planda veri işleme, skorlama veya eğitim yürüten QThread işçisi."""

    progress_changed = Signal(int, str)
    finished_payload = Signal(object)
    error_occurred = Signal(str)

    def __init__(self, task_fn: Callable[..., Any], with_progress: bool = False, parent=None):
        super().__init__(parent)
        self.task_fn = task_fn
        self.with_progress = with_progress

    def run(self) -> None:
        try:
            if self.with_progress:
                result = self.task_fn(self.progress_changed.emit)
            else:
                result = self.task_fn()
            self.finished_payload.emit(result)
        except MemoryError:
            self.error_occurred.emit(
                "Bellek yetersiz kaldı. Daha az sınıf veya daha hafif modeller seçmeyi deneyin."
            )
        except Exception as exc:
            traceback.print_exc()
            self.error_occurred.emit(f"{type(exc).__name__}: {exc}")
