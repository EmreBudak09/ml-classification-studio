# 🎵 ML Sınıflandırma ve Öznitelik Analiz Stüdyosu

Kod yazmadan, birkaç tıklamayla bir **CSV veri setini temizleyen, birden fazla makine öğrenmesi modelini eğiten ve sonuçlarını karşılaştıran** masaüstü uygulaması.
Python, PySide6 (Qt) ve scikit-learn ile geliştirilmiştir. Proje başlangıçta **Spotify şarkı verisiyle müzik türü tahmini** için tasarlandı; ancak sınıflandırma problemi içeren herhangi bir CSV ile de çalışır.

![Ana pencere](docs/images/02_ana_pencere_hazir.png)

> ℹ️ **Not:** Bu README'deki ekran görüntüleri, gerçek veri seti repoya eklenmediği için **sentetik (rastgele üretilmiş) örnek veriyle** alınmıştır. Bu yüzden görüntülerdeki skorlar gerçek Spotify sonuçlarını temsil etmez; yalnızca arayüzün nasıl göründüğünü gösterir.

---

## 📌 İçindekiler

- [Projenin Amacı](#-projenin-amacı)
- [Özellikler](#-özellikler)
- [Ekran Görüntüleri ve Kullanım Akışı](#-ekran-görüntüleri-ve-kullanım-akışı)
- [Kullanılan Modeller](#-kullanılan-modeller)
- [Arka Planda Neler Oluyor?](#-arka-planda-neler-oluyor)
- [Kurulum](#-kurulum)
- [Proje Yapısı](#-proje-yapısı)
- [Kullanılan Teknolojiler](#-kullanılan-teknolojiler)
- [Sınırlılıklar ve Gelecek Çalışmalar](#-sınırlılıklar-ve-gelecek-çalışmalar)

---

## 🎯 Projenin Amacı

Makine öğrenmesi projelerinde her seferinde aynı adımlar tekrar edilir: veriyi okumak, temizlemek, özellik seçmek, birkaç model denemek, sonuçları karşılaştırmak. Bu proje bu akışı **tek bir grafik arayüzde** toplar ve şu sorulara hızlıca cevap vermeyi hedefler:

- Verimde eksik, hatalı veya tekrar eden kayıtlar var mı? Nasıl temizlerim?
- Hangi öznitelikler (sütunlar) hedef sınıfı tahmin etmek için en bilgi vericidir?
- Hangi model bu veri üzerinde en iyi sonucu verir?
- Model hangi sınıfları birbirine karıştırıyor?

Spotify veri setinde (`track_genre` sütunu) örnek soru şudur: *"Bir şarkının dans edilebilirlik, enerji, akustiklik gibi ses özelliklerine bakarak türünü tahmin edebilir miyiz?"*

---

## ✨ Özellikler

| | Özellik | Açıklama |
|---|---|---|
| 📂 | **Esnek CSV yükleme** | Ayırıcıyı (`,` `;`) ve karakter kodlamasını (UTF-8, cp1254 vb.) otomatik algılar. Hedef sütunu ve ID sütununu tahmin eder. |
| 🧹 | **Ayarlanabilir veri temizleme** | Eksik değer stratejisi, tekrar eden kayıtlar, sabit/boş sütunlar, aykırı değerler ve sütun bazlı sıfır/negatif kuralları arayüzden seçilir. |
| 📊 | **Sütun profili** | Her sütun için eksik / sıfır / negatif sayısı, benzersiz değer sayısı, min-maks değerleri tablo halinde gösterilir. |
| ⭐ | **Öznitelik önerisi** | *Mutual Information* ile her özniteliğe 0-100 arası skor verilir; en bilgi verici olanlar tek tıkla seçilir. |
| 🎚️ | **Hedef sınıf modları** | Sınıf sayısı çok fazlaysa ilk 10 / 20 sınıfa indirgeme; Spotify için 114 türü 10 ana kategoriye gruplama. |
| 🤖 | **10 farklı model** | Aynı anda birden fazla model seçilip yan yana karşılaştırılır. |
| ⚙️ | **Hiperparametre rehberi** | Her modelin parametreleri ve ne işe yaradıkları açıklamalarıyla birlikte arayüzden düzenlenebilir. |
| 📈 | **Zengin sonuç ekranı** | Karşılaştırma tablosu/grafiği, karmaşıklık matrisi, öznitelik önemi ve sınıf bazlı rapor. |
| 💾 | **Modeli dışa aktarma** | En iyi model `.joblib` dosyası olarak kaydedilir; başka bir projede tekrar kullanılabilir. |
| 🧵 | **Donmayan arayüz** | Ağır işlemler `QThread` ile arka planda çalışır, ilerleme çubuğu gösterilir. |

---

## 🖼️ Ekran Görüntüleri ve Kullanım Akışı

### 1. Başlangıç
Uygulama açıldığında yalnızca **"Veri Seti Ekle / Yükle (CSV)"** butonu ile başlanır.

![Başlangıç ekranı](docs/images/01_ana_pencere_bos.png)

### 2. Veri yükleme ve özet kartları
CSV seçildiğinde veri otomatik temizlenir ve üstteki dört kart güncellenir: ham satır sayısı, tekilleştirilmiş kayıt sayısı, temizlenen hatalı/eksik kayıt sayısı ve aktif sınıf sayısı. Sol panelde her özniteliğin **Mutual Information skoru** görünür; **"En Değerli Öznitelikleri Öner"** butonu en yüksek skorlu özellikleri işaretler (★). Sağ panelden hedef sınıf modu, modeller ve test oranı seçilir.

### 3. Veri temizleme ve sütun profili
**"Veri Temizleme & Profil"** butonu, temizlik kurallarını ve her sütunun istatistiklerini gösteren pencereyi açar. Örneğin `duration_ms` sütununda 0 veya negatif süre hatalı olabilir; bu satırlar sütun bazlı kuralla silinebilir.

![Veri temizleme penceresi](docs/images/03_veri_temizleme.png)

### 4. Hiperparametre rehberi
Model satırlarının yanındaki ⚙ butonu, o modele ait parametre sayfasını açar. Her parametrenin varsayılan değeri ve model davranışına etkisi açıklanmıştır; öğrenmek isteyenler için mini bir rehber görevi görür.

![Hiperparametre rehberi](docs/images/04_hiperparametre_rehberi.png)

### 5. Sonuçlar
**"Modeli Eğit ve Sonuçları Aç"** dedikten sonra dört sekmeli bir sonuç penceresi açılır.

**① Model karşılaştırması** — Accuracy, Balanced Accuracy, Macro Precision / Recall / F1 ve eğitim süresi; en iyi model ★ ile işaretlenir.

![Model karşılaştırması](docs/images/05_model_karsilastirma.png)

**② Karmaşıklık (confusion) matrisi** — Modelin hangi sınıfı hangisiyle karıştırdığını gösterir. Köşegen ne kadar koyuysa model o kadar doğru tahmin etmiştir.

![Karmaşıklık matrisi](docs/images/06_karmasiklik_matrisi.png)

**③ Öznitelik ağırlıkları** — Modelin kararında hangi özelliğin yüzde kaç etkili olduğu.

![Öznitelik önemi](docs/images/07_oznitelik_onemi.png)

**④ Sınıf bazlı rapor** — Her sınıf için precision, recall, F1 ve örnek sayısı; ayrıca en iyi modeli `.joblib` olarak dışa aktarma butonu.

![Sınıf raporu](docs/images/08_sinif_raporu.png)

---

## 🤖 Kullanılan Modeller

| Model | Kütüphane | Otomatik ölçekleme |
|---|---|:---:|
| LightGBM | `lightgbm` | – |
| CatBoost | `catboost` | – |
| XGBoost | `xgboost` | – |
| HistGradientBoosting | `scikit-learn` | – |
| Random Forest | `scikit-learn` | – |
| Extra Trees | `scikit-learn` | – |
| Decision Tree | `scikit-learn` | – |
| Lojistik Regresyon | `scikit-learn` | ✅ |
| K-En Yakın Komşu (KNN) | `scikit-learn` | ✅ |
| Yapay Sinir Ağı (MLP) | `scikit-learn` | ✅ |

Uzaklık veya gradyan tabanlı çalışan modeller (Lojistik Regresyon, KNN, MLP) özelliklerin ölçeğine duyarlı olduğu için bunlarda `StandardScaler` **otomatik** uygulanır. Ağaç tabanlı modellerde istenirse "Tüm modeller için ölçekle" kutusu işaretlenebilir. LightGBM, CatBoost veya XGBoost kurulu değilse uygulama çökmez; o model seçilemez olarak işaretlenir.

---

## 🔍 Arka Planda Neler Oluyor?

Proje üç ana parçadan oluşur: **veri işleme**, **model eğitimi** ve **arayüz**.

### 1) Veri işleme (`src/data_processor.py`)
1. **Okuma:** CSV, birkaç farklı kodlama denenerek okunur.
2. **Eksik değer yakalama:** `?`, `N/A`, `null` gibi metinler gerçek eksik (NaN) değere çevrilir.
3. **Tekilleştirme:** ID sütunu seçiliyse aynı ID'li satırlar silinir. Aynı şarkının hem eğitimde hem testte bulunması *veri sızıntısına (data leakage)* ve olduğundan yüksek skora yol açar; bu adım onu önler.
4. **Temizlik:** Seçilen stratejiye göre eksik satırlar silinir ya da doldurulur (sayısalda **medyan**, kategorikte **mod**). İstenirse **IQR** yöntemiyle aykırı değerler kırpılır/silinir.
5. **Öznitelik türü tespiti:** Sütunlar sayısal / kategorik / bool olarak sınıflandırılır; ID, indeks ve yüksek çeşitlilikli metin sütunları (şarkı adı gibi) aday listeden çıkarılır.
6. **Öznitelik skorlama:** `mutual_info_classif` ile her öznitelik ile hedef arasındaki bilgi ilişkisi ölçülür ve en yüksek skor 100 olacak şekilde normalize edilir. Hız için 25.000 satırlık örneklem kullanılır.

### 2) Model eğitimi (`src/ml_engine.py`)
1. Hedef sınıf moduna göre etiketler hazırlanır; **tek örnekli sınıflar** elenir.
2. Veri **tabakalı (stratified)** olarak eğitim/test'e ayrılır (varsayılan %80 / %20, `random_state=42`). Böylece her sınıf test setinde de aynı oranda temsil edilir ve sonuçlar tekrarlanabilir olur.
3. Her model için bir **scikit-learn `Pipeline`** kurulur:
   `ColumnTransformer (eksik doldurma → [ölçekleme] → kodlama)  →  Sınıflandırıcı`
   Kategorik sütunlar `OrdinalEncoder` ile sayıya çevrilir.
4. Modeller sırayla eğitilir; test setinde şu metrikler hesaplanır: **Accuracy, Balanced Accuracy, Macro Precision / Recall / F1**, ayrıca eğitim süresi ve karmaşıklık matrisi.
5. **En iyi model**, önce *Macro F1*, eşitlikte *Accuracy* değerine göre seçilir. Sınıflar dengesiz olduğunda (ör. az sayıda komedi şarkısı) yalnızca accuracy yanıltıcı olabileceği için ana ölçüt Macro F1'dir.
6. **Öznitelik önemi**, modelin türüne göre hesaplanır:
   - Ağaç tabanlı modeller → `feature_importances_`
   - Lojistik Regresyon → ortalama mutlak katsayı `|coef_|`
   - KNN, MLP gibi diğerleri → `permutation_importance`

   Hepsi yüzdeye çevrilerek aynı grafikte gösterilir.

### 3) Hedef sınıf modları
| Mod | Ne yapar? |
|---|---|
| Tüm sınıflar | Hedef sütundaki tüm değerleri sınıf olarak kullanır. |
| En sık görülen 10 / 20 sınıf | Sınıf sayısı çok olan veride problemi küçültür. (Spotify türlerinde "en popüler" türler seçilir.) |
| **10 Ana Üst Kategori** *(yalnızca Spotify)* | 114 müzik türünü Rock & Metal, Electronic & Dance, Pop & Indie, Hip-Hop R&B & Funk, Latin & Brazilian, Classical & Ambient, Acoustic & Folk, Jazz & Blues, Kids & Musical, Comedy olmak üzere 10 gruba toplar. Benzer türler (ör. `rock` ve `alt-rock`) birbirine çok yakın olduğundan bu gruplama doğruluğu belirgin biçimde artırır. |

---

## 🚀 Kurulum

**Gereksinimler:** Python 3.10 veya üzeri (proje Python 3.12 ile geliştirilmiştir).

```bash
# 1. Projeyi indirin ve klasöre girin
cd ml_project

# 2. (Önerilir) Sanal ortam oluşturun
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Kütüphaneleri kurun
pip install -r requirements.txt

# 4. Uygulamayı başlatın
python main.py
```

### Veri seti
Uygulama açıldıktan sonra **"Veri Seti Ekle / Yükle (CSV)"** ile kendi CSV dosyanızı seçin. İlk hedef Spotify olduğu için [Kaggle'daki *Spotify Tracks Dataset*](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) ile denemeniz önerilir (`track_genre` sütunu hedef olarak otomatik seçilir). Veri seti dosyası repoya dahil değildir; dosya yolunu arayüzden seçebilirsiniz.

Başka bir veri seti kullanırsanız:
- Hedef sütun `Hedef Sütun` açılır listesinden seçilir (`target`, `label`, `class`, `species` gibi adlar otomatik tahmin edilir).
- Benzersiz kimlik sütunu varsa `Tekilleştirme ID` kısmından seçilmesi önerilir.
- Hedef sütun sınıf (kategori) içermelidir; sürekli bir sayı (ör. fiyat) için bu araç uygun değildir.

---

## 🗂️ Proje Yapısı

```
ml_project/
├── main.py                      # Uygulama girişi ve tema (QSS) ayarları
├── requirements.txt             # Gerekli kütüphaneler
├── docs/images/                 # README ekran görüntüleri
└── src/
    ├── main_window.py           # Ana pencere: veri yükleme, öznitelik/model seçimi
    ├── data_cleaning_dialog.py  # Temizlik ayarları ve sütun profili penceresi
    ├── model_params_dialog.py   # Hiperparametre düzenleme ve rehber penceresi
    ├── results_window.py        # 4 sekmeli sonuç penceresi (grafikler, tablolar)
    ├── data_processor.py        # Okuma, temizleme, hedef modları, MI skorlama
    └── ml_engine.py             # Model tanımları, eğitim, değerlendirme, dışa aktarma
```

---

## 🛠️ Kullanılan Teknolojiler

- **Python 3.12**
- **PySide6** – masaüstü arayüzü ve `QThread` ile arka plan işlemleri
- **pandas / NumPy** – veri işleme
- **scikit-learn** – ön işleme, modeller, metrikler, öznitelik skorlama
- **LightGBM, XGBoost, CatBoost** – gradyan artırmalı ağaç modelleri
- **Matplotlib** – grafikler ve karmaşıklık matrisi
- **joblib** – eğitilmiş modeli kaydetme

---

## 🔮 Sınırlılıklar ve Gelecek Çalışmalar

Bu proje bir öğrenci projesi olduğundan bazı sınırlılıkları vardır; geliştirilebilecek noktalar:

- [ ] Sadece **sınıflandırma** desteklenir; regresyon (sayı tahmini) eklenebilir.
- [ ] Modeller **çapraz doğrulama (k-fold)** yerine tek bir eğitim/test ayrımıyla değerlendirilir.
- [ ] Hiperparametreler elle girilir; `GridSearchCV` / `Optuna` ile otomatik arama eklenebilir.
- [ ] Dışa aktarılan `.joblib` modelini kullanarak yeni şarkı tahmin eden bir ekran eklenebilir.
- [ ] Birim testleri (`pytest`) yazılabilir.
- [ ] Kategorik sütunlar için `OneHotEncoder` seçeneği sunulabilir (şu an sıralı kodlama kullanılır).

---

## 👤 Hazırlayan

**Ad Soyad:** _Emre Budak_  
**Ders / Okul:** _Burdur Mehmet Akif Ersoy Üniversitesi_  
**İletişim:** _esnb06@gmail.com_
