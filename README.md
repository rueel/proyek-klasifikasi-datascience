# Proyek Data Science: Klasifikasi Prediksi Customer Churn Telekomunikasi (CRISP-DM)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rueel/proyek-klasifikasi-datascience/blob/main/notebooks/proyek_klasifikasi_crispdm.ipynb)

Repositori ini berisi implementasi proyek Data Science untuk klasifikasi biner prediksi *customer churn* pada layanan telekomunikasi menggunakan dataset publik Kaggle (`blastchar/telco-customer-churn`). Pengembangan mengikuti enam tahapan metodologi **CRISP-DM (*Cross-Industry Standard Process for Data Mining*)**, mulai dari *Business Understanding* hingga *Deployment*.

---

## Identitas Mahasiswa

| Atribut | Keterangan |
| :--- | :--- |
| **Nama Mahasiswa** | Made Krisna Hery Gunawan |
| **NIM** | 2401010397 |
| **Institusi** | Institut Bisnis dan Teknologi Indonesia (INSTIKI) |
| **Sumber Dataset** | Kaggle Public Dataset - [Telco Customer Churn (`blastchar/telco-customer-churn`)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| **Perangkat Kerja** | Google Colab, Python (`scikit-learn`, `pandas`, `seaborn`), Streamlit, dan GitHub |

---

## Ringkasan Metodologi CRISP-DM

1. **Business Understanding:** Merumuskan masalah tingginya proporsi pelanggan berhenti berlangganan (**26,54%** atau 1.869 dari 7.043 pelanggan) ke dalam tugas klasifikasi biner dengan target evaluasi **ROC-AUC $\ge$ 0.83** dan **Recall kelas positif $\ge$ 0.70**.
2. **Data Understanding:** Menelaah struktur 7.043 baris dan 21 kolom. Audit kualitas data mengidentifikasi 0 duplikasi `customerID`, 0 nilai `NaN` eksplisit, 0 *outlier* menurut batas $1.5 \times \text{IQR}$, serta **11 baris string spasi kosong (`" "`)** pada kolom `TotalCharges` yang seluruhnya berasal dari pelanggan baru dengan `tenure = 0` bulan.
3. **Data Preparation:** Mengonversi `TotalCharges` menjadi tipe `float64`, mengimputasi 11 nilai kosong (`tenure = 0`) dengan `0.0`, membentuk lima fitur turunan (`TotalServices`, `AvgMonthlySpend`, `ChargeDiffFromAvg`, `HasProtectionOrSupport`, `IsAutoPay`), mengodekan target `Churn` menjadi `0`/`1`, serta menerapkan `StandardScaler` dan `OneHotEncoder` di dalam `ColumnTransformer`.
4. **Modeling:** Membagi data secara terstratifikasi dengan rasio 80:20 (`5.634` data latih dan `1.409` data uji), membandingkan lima algoritma klasifikasi (*K-Nearest Neighbors*, *Decision Tree*, *Logistic Regression*, *Random Forest*, dan *Gradient Boosting*) melalui *5-Fold Stratified Cross-Validation*, serta melakukan penalaan parameter (*hyperparameter tuning*) pada *Gradient Boosting* dengan `GridSearchCV`.
5. **Evaluation:** Mengevaluasi model pada data uji menggunakan *Accuracy*, *Precision*, *Recall*, *F1-Score*, *ROC-AUC*, *PR-AUC*, *Confusion Matrix*, *Feature Importance*, dan analisis perubahan ambang probabilitas (*threshold* `0.50` vs `0.33`).
6. **Deployment:** Menyimpan objek `Pipeline` terlatih ke `models/best_model.joblib` dan menyediakan antarmuka simulasi prediksi individu serta skoring CSV massal berbasis Streamlit pada `app/app.py`.

---

## Hasil Evaluasi Model Klasifikasi

Evaluasi pada data latih (*5-Fold Stratified CV*, $N = 5.634$) dan data uji ($N = 1.409$):

| Model Klasifikasi | 5-Fold CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Tuned, t = 0.50)** | **0.8500 +/- 0.0118** | 0.8041 | 0.6713 | 0.5134 | 0.5818 | **0.8450** | **0.6630** |
| **Gradient Boosting (Tuned, t = 0.33)** | **0.8500 +/- 0.0118** | 0.7786 | 0.5630 | **0.7406** | **0.6397** | **0.8450** | **0.6630** |
| Gradient Boosting (Baseline, t = 0.50) | 0.8479 +/- 0.0119 | 0.7984 | 0.6585 | 0.5000 | 0.5684 | 0.8448 | 0.6595 |
| Random Forest (t = 0.50) | 0.8464 +/- 0.0095 | 0.8062 | **0.6772** | 0.5160 | 0.5857 | 0.8420 | 0.6561 |
| Logistic Regression (t = 0.50) | 0.8457 +/- 0.0135 | **0.8077** | 0.6645 | 0.5561 | 0.6055 | 0.8417 | 0.6306 |
| Decision Tree (t = 0.50) | 0.8261 +/- 0.0090 | 0.7984 | 0.6347 | 0.5668 | 0.5989 | 0.8263 | 0.6228 |
| K-Nearest Neighbors (t = 0.50) | 0.8297 +/- 0.0090 | 0.7786 | 0.5866 | 0.5615 | 0.5738 | 0.8161 | 0.5662 |

---

## Keterbatasan Model

1. **Trade-off Precision dan Recall:** Penurunan ambang keputusan dari `0.50` ke `0.33` pada `Gradient Boosting (Tuned)` menaikkan *Recall* kelas `Churn` dari `0.5134` (192 dari 374 terdeteksi) menjadi `0.7406` (277 dari 374 terdeteksi), tetapi menurunkan *Precision* dari `0.6713` menjadi `0.5630` dan menaikkan *False Positive* dari 94 menjadi 215 pelanggan.
2. **Selisih Antarmodel Linear dan Ensemble:** Perbedaan Test ROC-AUC antara `Gradient Boosting (Tuned)` (`0.8450`), `Random Forest` (`0.8420`), dan `Logistic Regression` (`0.8417`) berada pada kisaran `0.0030` - `0.0033`, menunjukkan bahwa hubungan fitur utama terhadap log-odds *churn* sebagian besar bersifat monotonik/aditif.
3. **Cakupan Fitur Observasi:** Dataset tidak menyertakan riwayat gangguan layanan teknis, interaksi keluhan pelanggan (*customer support logs*), maupun histori perubahan harga kompetitor.

---

## Struktur Direktori Proyek

```text
proyek-klasifikasi-datascience/
├── referensi/                # Materi praktik dan template dari Google Drive dosen
├── data/
│   ├── raw/                  # Dataset asli Kaggle (WA_Fn-UseC_-Telco-Customer-Churn.csv)
│   └── processed/            # Dataset bersih hasil preprocessing dan konstruksi fitur
├── notebooks/
│   └── proyek_klasifikasi_crispdm.ipynb   # Notebook utama CRISP-DM (Google Colab ready)
├── models/
│   ├── best_model.joblib     # Pipeline preprocessing dan model Gradient Boosting (Tuned)
│   └── model_metadata.json   # Parameter evaluasi, hyperparameter, dan threshold
├── app/
│   └── app.py                # Aplikasi simulasi deployment (Streamlit)
├── reports/
│   ├── figures/              # Grafik analisis EDA dan evaluasi model (300 DPI)
│   ├── screenshots/          # Bukti tangkapan layar eksekusi dan repositori
│   ├── Laporan_Proyek_Data_Science.md     # Laporan proyek format Markdown
│   └── Laporan_Proyek_Data_Science.docx   # Laporan proyek format Microsoft Word
├── requirements.txt          # Daftar dependensi pustaka Python
├── .gitignore                # Daftar pengecualian pelacakan Git
└── README.md                 # Dokumentasi repositori
```

---

## Panduan Menjalankan Proyek

### 1. Eksekusi melalui Google Colab
1. Buka notebook langsung di Google Colab melalui tautan berikut:
   https://colab.research.google.com/github/rueel/proyek-klasifikasi-datascience/blob/main/notebooks/proyek_klasifikasi_crispdm.ipynb
2. Pilih menu **Runtime -> Run all**. Sel pemuatan data akan mengunduh dataset secara otomatis melalui `kagglehub` atau repositori publik IBM apabila berkas lokal belum tersedia.

### 2. Eksekusi Aplikasi Streamlit secara Lokal
```bash
pip install -r requirements.txt
streamlit run app/app.py
```
Akses antarmuka web pada alamat `http://localhost:8501`.
