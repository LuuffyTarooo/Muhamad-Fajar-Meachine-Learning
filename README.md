# Prediksi Average Playtime Game Steam Menggunakan Random Forest Regressor

Proyek *Machine Learning* ini bertujuan untuk memprediksi durasi rata-rata waktu bermain (*Average Playtime Forever*) pada game di platform **Steam** berdasarkan karakteristik teknis dan kategori game (seperti harga, jumlah DLC, achievement, batas usia, platform OS, genre, serta kategori gameplay).

---

## 📌 Identitas Proyek
- **Nama Pengembang** : Muhamad Fajar
- **NIM** : 241011400752
- **Mata Kuliah** : Machine Learning (Semester 5)
- **Topik Proyek** : Regresi Prediksi *Playtime* Game Steam & Model Persistence

---

## 📂 Struktur Direktori Proyek

```plaintext
steam-playtime-prediction/
│
├── games.csv                   # Dataset mentah game Steam
├── Machine_Learning.ipynb      # Notebook eksperimen ML (EDA, Preprocessing, Modeling, Evaluasi)
├── random_forest_model.pkl     # Model terlatih (Random Forest Regressor + StandardScaler + Metadata)
└── README.md                   # Dokumentasi lengkap proyek
```

### Penjelasan File:
1. **`games.csv`**: Dataset mentah yang berisi data ribuan judul game Steam beserta atribut seperti harga, genre, platform OS, rating, dan waktu bermain.
2. **`Machine_Learning.ipynb`**: Notebook utama yang memuat keseluruhan kode analisis, pembersihan data, visualisasi EDA, rekayasa fitur (*feature engineering*), pelatihan model, hingga evaluasi performa regresi.
3. **`random_forest_model.pkl`**: Berkas model biner hasil serialisasi (*pickle*) yang memuat objek estimator `RandomForestRegressor`, `StandardScaler` ter-fit, serta daftar nama fitur yang siap digunakan untuk inferensi.
4. **`README.md`**: Panduan dan dokumentasi teknis menyeluruh mengenai alur kerja dan penggunaan model.

---

## ⚙️ Tahapan & Alur Metodologi Machine Learning

```
[games.csv]
     │
     ▼
1. Data Cleaning & Transformation  ──► Imputasi/hapus missing value, perbaikan tipe data, pembersihan teks
     │
     ▼
2. Exploratory Data Analysis (EDA) ──► Analisis distribusi playtime, korelasi fitur numerik, tren genre
     │
     ▼
3. Feature Engineering & Splitting ──► StandardScaler (fitur numerik) + One-Hot Encoding (genre & mode)
     │                                 Train-Test Split (80% Train, 20% Test)
     ▼
4. Model Training & Evaluation     ──► Random Forest Regressor (100 Trees, Max Depth: 15)
     │                                 Evaluasi: MAE, RMSE, R² Score
     ▼
5. Model Persistence (Export)      ──► Serialisasi artefak ke random_forest_model.pkl
```

### 1. Data Cleaning & Transformation
- **Pembersihan Missing Values & Duplikasi**: Menangani nilai kosong pada kolom genre, kategori, dan deskripsi, serta menghapus rekaman data yang redundan.
- **Transformasi Tipe Data**: Mengonversi kolom numerik (*Price*, *DLC count*, *Achievements*, *Required age*) ke format float/integer.
- **Ekstraksi Fitur Platform**: Mengekstraksi kolom biner untuk sistem operasi: `Windows`, `Mac`, dan `Linux`.

### 2. Exploratory Data Analysis (EDA)
- Menganalisis distribusi variabel target (`Average playtime forever`), yang memiliki distribusi menceng ke kanan (*skewed*).
- Meneliti hubungan antara harga game (*Price*) dan ketersediaan *DLC* terhadap durasi pemain memainkan game.
- Mengidentifikasi genre-genre yang memiliki rata-rata retensi bermain paling lama (seperti RPG, Simulasi, dan Multiplayer).

### 3. Feature Engineering & Data Splitting
- **Standarisasi Numerik**: Menggunakan `StandardScaler` dari Scikit-Learn pada fitur `Price`, `DLC count`, `Achievements`, dan `Required age` agar memiliki skala rata-rata 0 dan variansi 1.
- **One-Hot Encoding**:
  - Mengambil **Top 10 Genre terpopuler**: *Indie*, *Action*, *Adventure*, *Casual*, *Simulation*, *RPG*, *Strategy*, *Early Access*, *Free To Play*, dan *Sports*.
  - Mengambil **Kategori Gameplay utama**: *Single-player*, *Multi-player*, *Co-op*, *Steam Achievements*, dan *Steam Cloud*.
- **Data Splitting**: Membagi dataset menjadi data latih (*training set*) dan data uji (*test set*) dengan rasio **80% : 20%**.

### 4. Pelatihan & Evaluasi Model
- Model dilatih menggunakan algoritma ensemble **Random Forest Regressor** dengan konfigurasi:
  - `n_estimators`: 100 pohon keputusan (*decision trees*)
  - `max_depth`: 15 (untuk mengontrol kompleksitas dan mencegah *overfitting*)
  - `random_state`: 42 (menjamin reproduktifitas eksperimen)
- Evaluasi performa model diuji menggunakan metrik regresi:
  - **MAE (Mean Absolute Error)**: Mengukur rata-rata deviasi absolut prediksi terhadap nilai aktual.
  - **RMSE (Root Mean Squared Error)**: Mengukur deviasi prediksi dengan bobot penalti lebih besar pada error yang ekstrem.
  - **R² Score (Koefisien Determinasi)**: Mengukur proporsi variansi variabel target yang berhasil dijelaskan oleh model.

---

## 📊 Daftar 22 Fitur Input Model

Model menggunakan **22 fitur** input yang telah ditransformasi:

| No | Nama Kolom Fitur | Tipe Data | Deskripsi |
|:---:|---|:---:|---|
| 1 | `Required age` | Float (Scaled) | Batas usia minimum pemain |
| 2 | `Price` | Float (Scaled) | Harga game dalam satuan USD |
| 3 | `DLC count` | Float (Scaled) | Jumlah konten tambahan (DLC) |
| 4 | `Windows` | Integer (0/1) | Dukungan untuk sistem operasi Windows |
| 5 | `Mac` | Integer (0/1) | Dukungan untuk sistem operasi MacOS |
| 6 | `Linux` | Integer (0/1) | Dukungan untuk sistem operasi Linux |
| 7 | `Achievements` | Float (Scaled) | Jumlah achievement/prestasi dalam game |
| 8 | `Genre_Indie` | Integer (0/1) | Game memiliki genre Indie |
| 9 | `Genre_Action` | Integer (0/1) | Game memiliki genre Action |
| 10 | `Genre_Adventure` | Integer (0/1) | Game memiliki genre Adventure |
| 11 | `Genre_Casual` | Integer (0/1) | Game memiliki genre Casual |
| 12 | `Genre_Simulation` | Integer (0/1) | Game memiliki genre Simulation |
| 13 | `Genre_RPG` | Integer (0/1) | Game memiliki genre RPG (Role-Playing Game) |
| 14 | `Genre_Strategy` | Integer (0/1) | Game memiliki genre Strategy |
| 15 | `Genre_Early Access` | Integer (0/1) | Game berstatus Early Access |
| 16 | `Genre_Free To Play` | Integer (0/1) | Game bersifat Free To Play (Gratis) |
| 17 | `Genre_Sports` | Integer (0/1) | Game memiliki genre Sports |
| 18 | `Mode_Single-player` | Integer (0/1) | Mendukung mode bermain Single-player |
| 19 | `Mode_Multi-player` | Integer (0/1) | Mendukung mode bermain Multi-player |
| 20 | `Mode_Co-op` | Integer (0/1) | Mendukung mode bermain Co-op |
| 21 | `Mode_Steam Achievements` | Integer (0/1) | Terintegrasi dengan Steam Achievements |
| 22 | `Mode_Steam Cloud` | Integer (0/1) | Terintegrasi dengan penyimpanan Steam Cloud |

---

## 📦 Isi Bundel Model (`random_forest_model.pkl`)

File `random_forest_model.pkl` menyimpan dictionary artefak lengkap agar proses inferensi pada data baru dapat dilakukan tanpa kehilangan konteks preprocessing:

```python
{
    'model': <RandomForestRegressor>,            # Objek model yang sudah di-training
    'scaler': <StandardScaler>,                  # Objek scaler yang sudah di-fit pada data train
    'features_to_scale': [...],                  # ['Price', 'DLC count', 'Achievements', 'Required age']
    'feature_columns': [...],                    # Urutan 22 kolom fitur yang diharapkan model
    'top_10_genres': [...],                      # Daftar 10 genre utama
    'available_modes': [...]                     # Daftar mode gameplay utama
}
```

---

## 💻 Panduan Menjalankan & Memuat Model

### 1. Prasyarat Instalasi
Pastikan dependensi Python telah terpasang:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### 2. Membuka Notebook Eksperimen
Jalankan Jupyter Notebook untuk melihat seluruh proses analitis:
```bash
jupyter notebook Machine_Learning.ipynb
```

### 3. Menggunakan Model untuk Prediksi (Inference via Script Python)
Anda dapat memuat model dan melakukan prediksi pada data game baru menggunakan kode Python berikut:

```python
import pickle
import pandas as pd
import numpy as np

# 1. Memuat bundel model
with open('random_forest_model.pkl', 'rb') as f:
    bundle = pickle.load(f)

model = bundle['model']
scaler = bundle['scaler']
scale_cols = bundle['features_to_scale']
feat_cols = bundle['feature_columns']

# 2. Contoh data game baru
new_game = {
    'Required age': 0,
    'Price': 19.99,
    'DLC count': 2,
    'Windows': 1,
    'Mac': 1,
    'Linux': 0,
    'Achievements': 30,
    'Genre_Indie': 0,
    'Genre_Action': 1,
    'Genre_Adventure': 1,
    'Genre_Casual': 0,
    'Genre_Simulation': 0,
    'Genre_RPG': 1,
    'Genre_Strategy': 0,
    'Genre_Early Access': 0,
    'Genre_Free To Play': 0,
    'Genre_Sports': 0,
    'Mode_Single-player': 1,
    'Mode_Multi-player': 1,
    'Mode_Co-op': 0,
    'Mode_Steam Achievements': 1,
    'Mode_Steam Cloud': 1
}

# 3. Scaling fitur numerik
num_df = pd.DataFrame([{col: new_game[col] for col in scale_cols}])
scaled_values = scaler.transform(num_df)[0]
for idx, col in enumerate(scale_cols):
    new_game[col] = scaled_values[idx]

# 4. Melakukan prediksi
input_df = pd.DataFrame([new_game])[feat_cols]
pred_minutes = model.predict(input_df)[0]

print(f"Prediksi Average Playtime: {pred_minutes:.2f} menit ({pred_minutes/60:.2f} jam)")
```

---

## 🎓 Kesimpulan

Proyek ini telah berhasil mengimplementasikan alur kerja pemodelan regresi Machine Learning menggunakan algoritma **Random Forest Regressor** pada dataset game Steam. Dengan melakukan serialisasi model beserta seluruh artefak *preprocessing* ke dalam file `random_forest_model.pkl`, model siap diintegrasikan atau digunakan untuk analisis prediktif lebih lanjut secara konsisten dan terstandardisasi.


## MSE, MAE, dan R²

MSE dan MAE mengukur selisih antara nilai aktual dan nilai prediksi. MSE mengkuadratkan selisih tersebut, sedangkan MAE memakai selisih absolut (Rosyid dkk., 2024, hlm. 336; Sanjaya, 2024, hlm. 97–98). Karena yang diukur adalah kesalahan, nilai yang lebih kecil, atau semakin mendekati nol, menunjukkan model yang lebih baik. Sanjaya (2024, hlm. 101) menyatakan hal ini secara eksplisit untuk MAE, MSE, dan RMSE, dan Muhammady dkk. (2024, hlm. 154) juga menyebut MAE yang lebih kecil berarti model yang lebih baik. Nilai 1 bukan patokan ideal, karena besar kecilnya MAE dan MSE bergantung pada satuan variabel target. Rosyid dkk. (2024, hlm. 336) menyebut RMSE berfungsi menstandarkan satuan pengukuran, sehingga MSE sendiri memakai satuan kuadrat.

Beberapa penelitian menunjukkan bahwa MSE dan MAE yang jauh di atas 1 tetap dinilai baik selama paling kecil dibanding model pembanding. Rosyid dkk. (2024, hlm. 337) menilai Random Forest berkinerja sangat baik dengan MSE 9,78 dan MAE 2,78, lebih kecil dari Regresi Linear (MSE 28,02) dan SVM (MSE 51,98). Setelah penyetelan hiperparameter, XGBoost mencapai MSE 8,33 dan MAE 1,83 (hlm. 339) dan dinyatakan terbaik karena kesalahannya terendah (hlm. 340). Kurniawan dkk. (2025, hlm. 1425 dan 1430) memilih ARIMA–SVM sebagai model hybrid terbaik dengan MSE 13.341,72 dan MAE 89,69, nilai yang besar karena skala harga saham memang besar. Sebaliknya, Muhammady dkk. (2024, hlm. 161–162) memilih LGBM karena memiliki MAE, MSE, dan RMSE terendah setelah penyetelan, yaitu 0,223; 0,145; dan 0,381. Nilai ini jauh di bawah 1, sedangkan nilai pada Rosyid dkk. di atas 1, padahal keduanya dinilai baik. Perbedaan itu mengikuti skala data target masing-masing. Dengan demikian, MAE dan MSE dinilai dengan membandingkannya terhadap model lain dan terhadap skala data target, bukan terhadap angka 1.

Berbeda dengan keduanya, R² dinilai semakin baik jika semakin mendekati 1. R² menunjukkan proporsi variasi target yang dapat dijelaskan oleh model (Rosyid dkk., 2024, hlm. 336), dengan rumus R² = 1 − (jumlah kuadrat kesalahan ÷ total variasi data) (Rosyid dkk., 2024, hlm. 336; Sanjaya, 2024, hlm. 98). Semakin kecil kesalahan model, semakin dekat R² ke 1. Sanjaya (2024, hlm. 101) menyimpulkan bahwa R² yang lebih dekat dengan 1 menunjukkan model yang lebih baik. Pada Rosyid dkk. (2024, hlm. 337), R² 0,70 dinilai menunjukkan akurasi prediksi yang tinggi, R² 0,15 dan 0,09 dinilai berkesalahan relatif besar dan kurang efektif, dan R² negatif (−0,57) menunjukkan model tidak mampu memprediksi dengan baik. XGBoost hasil penyetelan memperoleh R² tertinggi, yaitu 0,74, dan dipilih sebagai model terbaik (hlm. 339–340). Pada Muhammady dkk. (2024, hlm. 161–162), R² ketiga model naik dari kisaran 0,828–0,831 sebelum penyetelan menjadi 0,8361–0,8442 setelah penyetelan, dengan LGBM tertinggi (0,8442), seiring turunnya MAE dan MSE. Setiawan dkk. (2024, abstrak) melaporkan R² 0,99 dengan MAE 0,35 kg pada estimasi bobot sapi. R² tidak terikat satuan target, sehingga lebih mudah dibaca daripada MAE dan MSE. Sanjaya (2024, hlm. 98) menyebut rentang R² antara 0 dan 1, tetapi Rosyid dkk. (2024, hlm. 337) menunjukkan bahwa R² dapat bernilai negatif.

Pada penelitian ini, MAE sebesar 215,84 menit dan MSE sebesar 82.127,93 jauh dari 1, yang wajar karena satuan targetnya menit. Nilai tersebut perlu dinilai terhadap rentang playtime (sekitar 0–1.000 menit setelah capping) dan terhadap model pembanding. R² sebesar 0,2369 masih jauh dari 1 dan berada di kisaran Regresi Linear (0,15) dan KNN (0,09) pada Rosyid dkk. (2024, hlm. 337) yang dinilai kurang efektif. Nilai ini masih positif, sehingga model lebih baik daripada selalu memprediksi nilai rata-rata, tetapi kemampuan prediksinya tergolong lemah.

## Referesnsi
Kurniawan, P. D., Surjono, H. D., & Jati, H. (2025). Pengembangan model hybrid ARIMA-machine learning untuk prediksi harga saham BCA. Jurnal Teknologi Informasi dan Ilmu Komputer (JTIIK), 12(6), 1425–1432. https://jtiik.ub.ac.id/index.php/jtiik/article/view/9938

Muhammady, D. N., Nugraha, H. A. E., Nastiti, V. R. S., & Aditya, C. S. K. (2024). Students final academic score prediction using boosting regression algorithms. Jurnal Ilmiah Teknik Elektro Komputer dan Informatika (JITEKI), 10(1), 154–165. https://doi.org/10.26555/jiteki.v10i1.28352

Rosyid, M. R., Mawaddah, L., & Akrom, M. (2024). Investigasi model machine learning regresi pada senyawa obat sebagai inhibitor korosi. Jurnal Algoritma, 21(1), 332–342. https://doi.org/10.33364/algoritma/v.21-1.1598

Sanjaya, K. D. (2024). Prediksi harga rumah dengan metode regresi linear dan support vector regression di daerah Tebet Jakarta Selatan. Jurnal Komputer dan Informatika, 19(2), 95–102. https://journal.untar.ac.id/index.php/JKI/article/view/34588

Setiawan, A., Utami, E., & Ariatmanto, D. (2024). Cattle weight estimation using linear regression and random forest regressor. Jurnal RESTI, 8(1). https://doi.org/10.29207/resti.v8i1.5494