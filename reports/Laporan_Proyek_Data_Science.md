# LAPORAN PROYEK DATA SCIENCE

## PENERAPAN DATA SCIENCE UNTUK KLASIFIKASI PREDIKSI CUSTOMER CHURN TELEKOMUNIKASI MENGGUNAKAN DATASET PUBLIK KAGGLE DENGAN METODOLOGI CRISP-DM

**Dosen Pengampu:**
Ir. I Made Dwi Putra Asana, S.Kom., M.T.

**Disusun Oleh:**
Made Krisna Hery Gunawan (2401010397)

**PROGRAM STUDI INFORMATIKA**
**INSTITUT BISNIS DAN TEKNOLOGI INDONESIA**
**INSTIKI**
**2026**

---

## KATA PENGANTAR

Puji syukur penulis panjatkan ke hadapan Tuhan Yang Maha Esa karena atas rahmat-Nya, laporan proyek yang berjudul "Penerapan Data Science untuk Klasifikasi Prediksi Customer Churn Telekomunikasi Menggunakan Dataset Publik Kaggle dengan Metodologi CRISP-DM" dapat diselesaikan sesuai ruang lingkup penugasan akademik.

Laporan ini disusun untuk memenuhi tugas proyek pada mata kuliah Business Intelligence di Program Studi Informatika, Institut Bisnis dan Teknologi Indonesia (INSTIKI). Pembahasan dalam laporan ini berfokus pada penerapan teknik *Supervised Learning - Binary Classification* secara menyeluruh mulai dari tahap *Business Understanding*, *Data Understanding*, *Data Preparation*, *Modeling*, *Evaluation*, hingga simulasi *Deployment* menggunakan dataset publik Kaggle *IBM Telco Customer Churn*.

Penulis menyadari bahwa penyusunan laporan dan pemodelan ini masih memiliki keterbatasan, baik dari sisi cakupan variabel observasi maupun asumsi parameter simulasi biaya-manfaat. Oleh karena itu, masukan dan saran akademik diharapkan sebagai bahan perbaikan pada pengembangan selanjutnya.

Penulis menyampaikan terima kasih kepada Bapak Ir. I Made Dwi Putra Asana, S.Kom., M.T. selaku dosen pengampu mata kuliah Business Intelligence beserta seluruh pihak yang mendukung penyusunan laporan proyek ini.

Denpasar, Desember 2026

Made Krisna Hery Gunawan

---

## DAFTAR ISI

- KATA PENGANTAR
- DAFTAR ISI
- BAB I PENDAHULUAN
  - 1.1 Latar Belakang
  - 1.2 Rumusan Masalah
  - 1.3 Tujuan Penulisan
  - 1.4 Manfaat Penulisan
- BAB II PEMBAHASAN
  - 2.1 Business Understanding
  - 2.2 Data Understanding
  - 2.3 Data Preparation
  - 2.4 Modeling
  - 2.5 Evaluation
  - 2.6 Deployment
- BAB III PENUTUP
  - 3.1 Kesimpulan
  - 3.2 Saran
- DAFTAR PUSTAKA
- LAMPIRAN DOKUMENTASI

---

## BAB I PENDAHULUAN

### 1.1 Latar Belakang

Industri layanan telekomunikasi dan penyedia jaringan internet beroperasi dengan model bisnis pendapatan berulang bulanan (*Monthly Recurring Revenue* / MRR). Dalam model bisnis berlangganan, berhentinya pelanggan dari layanan (*customer churn*) secara langsung menurunkan pendapatan periodik perusahaan serta menimbulkan kebutuhan biaya akuisisi pelanggan baru untuk mempertahankan pangsa pasar. Pada dataset publik *IBM Telco Customer Churn* yang dihimpun melalui platform Kaggle (`blastchar/telco-customer-churn`), tercatat sebanyak 1.869 pelanggan (26,54%) berhenti berlangganan dari total 7.043 pelanggan aktif dan nonaktif yang diamati (BlastChar, 2018).

Upaya penanganan *churn* yang dilakukan setelah pelanggan mengajukan permohonan pemutusan kontrak memiliki tingkat keberhasilan terbatas karena keputusan berpindah layanan umumnya telah terbentuk sebelumnya. Sebaliknya, pemberian diskon atau insentif retensi secara merata kepada seluruh basis pelanggan membebani biaya operasional karena sebagian besar anggaran terpakai pada segmen pelanggan yang sebenarnya tetap bertahan tanpa intervensi. Kondisi tersebut membutuhkan mekanisme estimasi risiko *churn* pada tingkat individu pelanggan berdasarkan data historis profil langganan, jenis kontrak, pemakaian layanan tambahan, metode pembayaran, serta nilai tagihan.

Pendekatan *Data Science* melalui teknik *Supervised Learning - Binary Classification* memungkinkan pemetaan atribut historis pelanggan ke dalam estimasi probabilitas *churn* secara terukur. Agar proses pengembangan terstruktur dan dapat diaudit dari sisi kebutuhan bisnis hingga kesiapan operasional, pelaksanaan proyek ini mengadopsi metodologi *Cross-Industry Standard Process for Data Mining* (CRISP-DM) yang mencakup enam tahapan: *Business Understanding*, *Data Understanding*, *Data Preparation*, *Modeling*, *Evaluation*, dan *Deployment* (Chapman dkk., 2000). Seluruh proses analisis dan eksperimen diimplementasikan menggunakan bahasa pemrograman Python pada lingkungan Google Colab, dikelola melalui sistem kontrol versi GitHub, serta disimulasikan ke dalam aplikasi antarmuka web berbasis Streamlit.

### 1.2 Rumusan Masalah

Berdasarkan latar belakang tersebut, rumusan masalah dalam proyek ini adalah sebagai berikut:

1. Bagaimana merumuskan permasalahan retensi pelanggan telekomunikasi ke dalam definisi masalah analitik, tujuan bisnis, kriteria keberhasilan terukur (*measurable outcomes*), serta pendekatan klasifikasi berdasarkan tahapan *Business Understanding* pada CRISP-DM?
2. Bagaimana karakteristik distribusi data, temuan audit kualitas data pada atribut `TotalCharges`, serta rancangan pembersihan data, konstruksi fitur (*feature engineering*), dan arsitektur prapemrosesan `ColumnTransformer` yang mencegah kebocoran data (*data leakage*)?
3. Bagaimana perbandingan kinerja lima algoritma klasifikasi (*K-Nearest Neighbors*, *Decision Tree*, *Logistic Regression*, *Random Forest*, dan *Gradient Boosting*) serta hasil penalaan parameter (*GridSearchCV*) pada validasi silang *5-Fold Stratified Cross-Validation* dan data uji?
4. Bagaimana dampak penyesuaian ambang keputusan probabilitas (*decision threshold* `0.50` dibandingkan `0.33`) terhadap keseimbangan metrik *Precision*, *Recall*, *F1-Score*, estimasi selisih biaya-manfaat retensi, keterbatasan model, serta implementasi artefak model ke dalam aplikasi simulasi *deployment*?

### 1.3 Tujuan Penulisan

Tujuan penyusunan laporan proyek ini adalah sebagai berikut:

1. Menyusun spesifikasi *Business Understanding* proyek klasifikasi *customer churn* yang menetapkan tujuan bisnis, batasan data, pendekatan analitik, dan indikator evaluasi kuantitatif (*ROC-AUC* $\ge 0.83$ serta *Recall* kelas positif $\ge 0.70$).
2. Melaksanakan eksplorasi, validasi kualitas data, penanganan nilai kosong tersembunyi, konstruksi lima fitur turunan, serta pembentukan pipeline prapemrosesan fitur numerik dan kategorikal secara terstandarisasi.
3. Mengukur dan membandingkan performa lima algoritma klasifikasi beserta hasil optimasi parameter `GridSearchCV` guna memperoleh model dengan daya pisah probabilistik tertinggi pada data uji.
4. Mengevaluasi konsekuensi teknis dan finansial perubahan ambang keputusan probabilitas, mengidentifikasi keterbatasan model secara objektif, serta mendokumentasikan penerapan model terpilih (`best_model.joblib`) pada Google Colab, Streamlit, dan GitHub.

### 1.4 Manfaat Penulisan

Manfaat yang diperoleh dari pelaksanaan proyek dan penyusunan laporan ini meliputi:

- **Bagi mahasiswa:** Memberikan pengalaman praktik penerapan alur kerja CRISP-DM secara utuh mulai dari perumusan masalah bisnis, rekayasa fitur bebas *data leakage*, validasi silang terstratifikasi, evaluasi kurva ambang probabilitas, hingga pengemasan model ke aplikasi web dan repositori GitHub.
- **Bagi organisasi dan praktisi bisnis telekomunikasi:** Menyediakan kerangka acuan pemeringkatan risiko *churn* pelanggan serta analisis *trade-off* antara cakupan deteksi pelanggan *churn* (*Recall*) dan ketepatan sasaran biaya insentif (*Precision*).
- **Bagi lingkungan akademik:** Menjadi dokumentasi referensi studi kasus klasifikasi biner pada mata kuliah Business Intelligence di Program Studi Informatika INSTIKI.

---

## BAB II PEMBAHASAN

### 2.1 Business Understanding

Tahap *Business Understanding* disusun mengacu pada kerangka CRISP-DM dan komponen standar dokumen acuan `Template-business-understanding.docx` yang mencakup definisi permasalahan, tujuan proyek, solusi dari perspektif bisnis, serta instrumen pengukuran keberhasilan.

#### 2.1.1 Definisi Permasalahan

1. **Latar Belakang Bisnis**
   Perusahaan penyedia layanan telekomunikasi mengelola portofolio pelanggan telepon rumah, layanan internet (*DSL* dan *Fiber optic*), serta layanan bernilai tambah seperti keamanan siber, pencadangan daring, perlindungan perangkat, dukungan teknis, dan layanan *streaming*. Dari 7.043 pelanggan pada data observasi, sebanyak 1.869 pelanggan (26,54%) tercatat menghentikan langganan. Kehilangan lebih dari seperempat basis pelanggan berimplikasi langsung pada penurunan arus kas berulang bulanan.

2. **Identifikasi Permasalahan Bisnis**
   - Tim operasional retensi belum memiliki sistem skoring probabilitas yang dapat membedakan pelanggan berisiko keluar tinggi dari pelanggan yang stabil sebelum pemutusan layanan terjadi.
   - Alokasi program retensi tanpa model prediktif menghadapi dua risiko biaya: kehilangan pendapatan akibat pelanggan *churn* yang tidak terdeteksi (*False Negative*), atau pemborosan biaya diskon pada pelanggan yang sebenarnya tetap bertahan (*False Positive*).

3. **Asumsi, Kebutuhan, dan Limitasi**
   - **Asumsi:** Pola atribut demografi, jenis kontrak, masa berlangganan (*tenure*), kelengkapan layanan aktif, metode pembayaran, dan besaran tagihan diasumsikan merepresentasikan kecenderungan keputusan *churn* pelanggan. Dalam simulasi biaya-manfaat pada data uji, biaya pemberian insentif retensi diasumsikan sebesar USD 50 per pelanggan sasaran, sedangkan nilai bersih margin *Customer Lifetime Value* (CLV) yang berhasil dipertahankan setelah dikurangi biaya program pada setiap deteksi benar (*True Positive*) diasumsikan sebesar USD 210.
   - **Kebutuhan:** Dataset historis pelanggan berlabel `Churn` minimal 500 baris (terpenuhi sebanyak 7.043 baris), pustaka komputasi Python (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`), lingkungan eksekusi Google Colab, kerangka aplikasi web Streamlit (`streamlit`), serta repositori GitHub.
   - **Limitasi:** Dataset bersifat potong-lintang (*cross-sectional*) tanpa informasi tanggal pendaftaran maupun urutan waktu perubahan tarif; dataset tidak mencantumkan variabel kualitas jaringan teknis, frekuensi gangguan layanan, catatan interaksi keluhan pelanggan, maupun penawaran promosi kompetitor.

#### 2.1.2 Tujuan Proyek

1. **Tujuan Bisnis**
   Menyediakan daftar prioritas pelanggan berdasarkan estimasi probabilitas *churn* agar alokasi intervensi retensi (seperti penawaran peralihan kontrak tahunan atau penambahan layanan dukungan teknis) difokuskan pada segmen pelanggan dengan risiko pemutusan layanan tertinggi.

2. **Measurable Outcomes / Business Criteria**
   - Model klasifikasi terpilih mencapai rata-rata **5-Fold Stratified CV ROC-AUC $\ge$ 0.83** dan **Test ROC-AUC $\ge$ 0.83**.
   - Setelah penyesuaian ambang keputusan probabilitas (*threshold tuning*), model mencapai **Test Recall kelas positif (Churn) $\ge$ 0.70** sehingga minimal 70% pelanggan yang benar-benar berhenti berlangganan pada data uji dapat teridentifikasi.
   - Estimasi selisih manfaat bersih kampanye retensi pada data uji bernilai positif dan lebih tinggi dibandingkan penggunaan ambang keputusan standar `0.50`.

#### 2.1.3 Solusi dari Perspektif Bisnis

1. **Solutions: Supervised Learning - Binary Classification**
   Permasalahan dimodelkan sebagai tugas klasifikasi biner terawasi (*binary classification*), di mana variabel target $y \in \{0, 1\}$ menyatakan status `Tidak Churn` (`0`) dan `Churn` (`1`). Model menghasilkan skor probabilitas kontinu $\hat{p}_i = P(y_i = 1 \mid x_i) \in [0, 1]$ yang selanjutnya dipetakan ke kelas keputusan menggunakan nilai ambang $\tau$.

2. **Analytical Approach: Data Cleansing dan Data Preparation**
   Tahap penyiapan data meliputi penghapusan pengenal unik `customerID`, pembersihan tipe data dan imputasi berbasis aturan domain pada `TotalCharges`, pembentukan lima fitur rasio dan agregasi layanan (*feature engineering*), serta penggabungan imputasi statistik, penskalaan `StandardScaler`, dan pengodean `OneHotEncoder` di dalam satu objek `ColumnTransformer` yang hanya di-*fit* pada data latih.

3. **Analytical Approach: Model Selection dan Metric Analysis**
   Pemilihan model dilakukan dengan membandingkan lima algoritma dari keluarga berbeda: *K-Nearest Neighbors (KNN)* berbasis jarak, *Decision Tree* berbasis aturan partisi tunggal, *Logistic Regression* berbasis fungsi linear log-odds, *Random Forest* berbasis *bagging* pohon keputusan, dan *Gradient Boosting* berbasis *boosting* pohon sekuensial. Mengingat distribusi kelas tidak seimbang (`73,46%` kelas `0` berbanding `26,54%` kelas `1`), pemilihan model utama didasarkan pada metrik **ROC-AUC** dan **PR-AUC** yang mengukur kualitas pemeringkatan probabilitas lintas seluruh ambang, dilengkapi evaluasi *Precision*, *Recall*, *F1-Score*, dan *Confusion Matrix* pada ambang `0.50` serta ambang pemaksimalan *F1-Score*.

#### 2.1.4 Instrumen Pengukuran Keberhasilan

Tabel 2.1 merangkum instrumen evaluasi keberhasilan proyek beserta target dan realisasi akhir yang dicapai pada eksperimen.

**Tabel 2.1 Instrumen Pengukuran Keberhasilan Proyek**

| Dimensi Evaluasi | Metrik / Instrumen | Target Keberhasilan | Hasil Aktual Proyek | Status |
| :--- | :--- | :---: | :---: | :---: |
| Daya Pisah Validasi Silang | 5-Fold Stratified CV ROC-AUC | $\ge 0.8300$ | $0.8500 \pm 0.0118$ | Terpenuhi |
| Daya Pisah Data Uji | Test ROC-AUC | $\ge 0.8300$ | $0.8450$ | Terpenuhi |
| Cakupan Deteksi Churn | Test Recall Kelas Positif (`Churn = 1`) | $\ge 0.7000$ | $0.7406$ (pada $t = 0.33$) | Terpenuhi |
| Keseimbangan Kelas Positif | Test F1-Score Kelas Positif | Maksimalisasi atas $t = 0.50$ | $0.6397$ (vs $0.5818$ pada $t = 0.50$) | Terpenuhi |
| Simulasi Nilai Operasional | Estimasi Manfaat Bersih (Data Uji) | $> \text{Nilai pada } t = 0.50$ | $\text{USD } 47.420$ (vs $\text{USD } 35.620$) | Terpenuhi |
| Kesiapan Implementasi | Artefak Pipeline & Aplikasi Web | Berfungsi di Colab & Streamlit | `best_model.joblib` & `app/app.py` | Terpenuhi |

---

### 2.2 Data Understanding

Dataset diperoleh dari repositori publik Kaggle **Telco Customer Churn** (`blastchar/telco-customer-churn`) dalam berkas `WA_Fn-UseC_-Telco-Customer-Churn.csv` berukuran `977.501` byte yang memuat **7.043 baris** observasi pelanggan dan **21 kolom** atribut. Tabel 2.2 menyajikan struktur kamus data dari ke-21 atribut asli tersebut.

**Tabel 2.2 Struktur Atribut Dataset Mentah Telco Customer Churn**

| No | Nama Atribut | Tipe Awal | Jumlah Unik | Deskripsi dan Domain Nilai |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `customerID` | `string` | 7.043 | Kode identifikasi unik setiap pelanggan |
| 2 | `gender` | `string` | 2 | Jenis kelamin pelanggan (`Female`, `Male`) |
| 3 | `SeniorCitizen` | `int64` | 2 | Status warga lansia (`0` = Tidak, `1` = Ya) |
| 4 | `Partner` | `string` | 2 | Kepemilikan pasangan (`Yes`, `No`) |
| 5 | `Dependents` | `string` | 2 | Kepemilikan tanggungan keluarga (`Yes`, `No`) |
| 6 | `tenure` | `int64` | 73 | Lama berlangganan dalam satuan bulan (`0` s.d. `72`) |
| 7 | `PhoneService` | `string` | 2 | Kepemilikan layanan telepon (`Yes`, `No`) |
| 8 | `MultipleLines` | `string` | 3 | Kepemilikan lebih dari satu saluran telepon (`Yes`, `No`, `No phone service`) |
| 9 | `InternetService` | `string` | 3 | Jenis layanan internet (`DSL`, `Fiber optic`, `No`) |
| 10 | `OnlineSecurity` | `string` | 3 | Layanan keamanan daring (`Yes`, `No`, `No internet service`) |
| 11 | `OnlineBackup` | `string` | 3 | Layanan pencadangan daring (`Yes`, `No`, `No internet service`) |
| 12 | `DeviceProtection` | `string` | 3 | Layanan perlindungan perangkat (`Yes`, `No`, `No internet service`) |
| 13 | `TechSupport` | `string` | 3 | Layanan dukungan teknis (`Yes`, `No`, `No internet service`) |
| 14 | `StreamingTV` | `string` | 3 | Layanan tayangan TV daring (`Yes`, `No`, `No internet service`) |
| 15 | `StreamingMovies` | `string` | 3 | Layanan film daring (`Yes`, `No`, `No internet service`) |
| 16 | `Contract` | `string` | 3 | Skema durasi kontrak (`Month-to-month`, `One year`, `Two year`) |
| 17 | `PaperlessBilling` | `string` | 2 | Penggunaan tagihan nir-kertas (`Yes`, `No`) |
| 18 | `PaymentMethod` | `string` | 4 | Metode pembayaran (`Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)`) |
| 19 | `MonthlyCharges` | `float64` | 1.585 | Nilai tagihan bulanan pelanggan dalam USD (`18,25` s.d. `118,75`) |
| 20 | `TotalCharges` | `string` | 6.531 | Akumulasi total tagihan pelanggan (terbaca teks karena memuat 11 spasi kosong) |
| 21 | `Churn` | `string` | 2 | Variabel target status berhenti berlangganan (`No`, `Yes`) |

#### 2.2.1 Hasil Validasi Kualitas Data dan Pemeriksaan Outlier

Pemeriksaan kualitas data menghasilkan tiga temuan faktual:

1. **Integritas Pengenal Unik dan Nilai Kosong Eksplisit:** Tidak terdapat duplikasi pada kolom `customerID` (`0` baris duplikat) dan tidak ditemukan nilai `NaN` eksplisit pada pembacaan awal berkas CSV (`0` sel `NaN`).
2. **Temuan Nilai Kosong Tersembunyi (*Hidden Missing Values*):** Kolom `TotalCharges` bertipe `string` karena terdapat **11 baris** yang berisi karakter spasi tunggal (`" "`), yaitu pelanggan dengan ID `4472-LVYGI`, `3115-CZMZD`, `5709-LVOEQ`, `4367-NUYAO`, `1371-DWPAZ`, `7644-OMVMY`, `3213-VVOLG`, `2520-SGTTA`, `2923-ARZLG`, `4075-WKNIU`, dan `2775-SEFEE`. Pemeriksaan silang membuktikan bahwa ke-11 baris tersebut seluruhnya memiliki nilai `tenure == 0` bulan, terikat kontrak satu atau dua tahun, serta berstatus `Churn = No`. Dengan demikian, ketiadaan nilai `TotalCharges` disebabkan pelanggan belum melewati siklus tagihan bulan pertama.
3. **Pemeriksaan Outlier ($1.5 \times \text{IQR}$):** Setelah `TotalCharges` dikonversi ke numerik, pengujian rentang antarkuartil pada `tenure` ($Q_1 = 9,00$; Median $= 29,00$; $Q_3 = 55,00$; $\text{IQR} = 46,00$; rentang batas $[-60,00;\ 124,00]$), `MonthlyCharges` ($Q_1 = 35,50$; Median $= 70,35$; $Q_3 = 89,85$; $\text{IQR} = 54,35$; rentang batas $[-46,02;\ 171,38]$), dan `TotalCharges` bersih ($Q_1 = 398,55$; Median $= 1.394,55$; $Q_3 = 3.786,60$; $\text{IQR} = 3.388,05$; rentang batas $[-4.683,52;\ 8.868,67]$) seluruhnya menghasilkan **0 outlier**.

#### 2.2.2 Analisis Eksplorasi Data (EDA)

Distribusi kelas target ditunjukkan pada Gambar 2.1. Kelas `Tidak Churn (No)` berjumlah 5.174 pelanggan (73,46%), sedangkan kelas `Churn (Yes)` berjumlah 1.869 pelanggan (26,54%), membentuk rasio ketidakseimbangan kelas sebesar `2,77 : 1`. Kondisi ini mendasari penggunaan stratifikasi saat pembagian data serta pemilihan *ROC-AUC*, *PR-AUC*, *Recall*, dan *F1-Score* sebagai metrik evaluasi pendamping *Accuracy*.

![Distribusi Variabel Target Telco Customer Churn](figures/01_distribusi_target_churn.png)
*Gambar 2.1 Distribusi jumlah dan proporsi kelas target Telco Customer Churn (N = 7.043).*

Ringkasan temuan validasi data beserta perbandingan *boxplot* ketiga fitur numerik terhadap status `Churn` disajikan pada Gambar 2.2, diikuti oleh perbandingan kurva densitas (*Kernel Density Estimation* / KDE) pada Gambar 2.3. Pelanggan pada kelas `Churn = Yes` memiliki median masa berlangganan (`tenure`) jauh lebih singkat (10,0 bulan) dibandingkan pelanggan `Churn = No` (38,0 bulan), tetapi memiliki median `MonthlyCharges` lebih tinggi (`USD 79,65` pada kelas `Yes` dibandingkan `USD 64,43` pada kelas `No`). Pola tersebut mengindikasikan bahwa risiko berhentinya pelanggan terkonsentrasi pada bulan-bulan awal masa berlangganan, terutama pada pelanggan dengan beban biaya bulanan tinggi.

![Validasi Kualitas Data dan Boxplot Fitur Numerik](figures/02_validasi_data_dan_outlier.png)
*Gambar 2.2 Hasil audit kualitas data dan boxplot distribusi fitur numerik per kelas target.*

![Distribusi Histogram dan KDE Fitur Numerik](figures/03_distribusi_fitur_numerik.png)
*Gambar 2.3 Perbandingan distribusi histogram dan densitas fitur numerik antara pelanggan Tidak Churn dan Churn.*

Analisis tingkat *churn* berdasarkan enam atribut kategorikal pada Gambar 2.4 memperlihatkan perbedaan proporsi antarsegmen yang jelas:
- Berdasarkan `Contract`, pelanggan kontrak bulanan (*Month-to-month*, $n = 3.875$) memiliki tingkat *churn* sebesar **42,7%**, sedangkan kontrak *One year* ($n = 1.473$) sebesar **11,3%** dan kontrak *Two year* ($n = 1.695$) sebesar **2,8%**.
- Berdasarkan `InternetService`, pengguna *Fiber optic* ($n = 3.096$) mencatat tingkat *churn* **41,9%**, lebih dari dua kali lipat pengguna *DSL* (**19,0%**, $n = 2.421$) dan pelanggan tanpa layanan internet (**7,4%**, $n = 1.526$).
- Berdasarkan `PaymentMethod`, pengguna *Electronic check* ($n = 2.365$) memiliki tingkat *churn* **45,3%**, sedangkan ketiga metode pembayaran lainnya berada pada kisaran **15,2% hingga 19,1%**.
- Pelanggan internet tanpa layanan `OnlineSecurity` ($n = 3.498$) maupun tanpa `TechSupport` ($n = 3.473$) masing-masing memiliki tingkat *churn* **41,8%** dan **41,6%**, berbanding **14,6%** dan **15,2%** pada pelanggan yang berlangganan fitur tersebut. Selain itu, kelompok warga lansia (`SeniorCitizen = 1`, $n = 1.142$) mencatat tingkat *churn* **41,7%** dibandingkan non-lansia (**23,6%**, $n = 5.901$).

![Persentase Churn Berdasarkan Segmen Kategorikal](figures/04_churn_rate_fitur_kategorikal.png)
*Gambar 2.4 Persentase churn pada segmen kontrak, jenis layanan internet, metode pembayaran, dukungan layanan, dan status lansia.*

---

### 2.3 Data Preparation

Tahap *Data Preparation* dilaksanakan melalui lima langkah berurutan untuk menghasilkan dataset bersih dan matriks fitur siap latih:

1. **Penetapan Unit Observasi:** Setiap baris merepresentasikan satu pelanggan. Kolom `customerID` dihapus dari himpunan fitur prediktor karena memiliki kardinalitas 100% unik dan tidak mengandung informasi generalisasi pola perilaku.
2. **Pembersihan Tipe Data dan Imputasi Domain:** Kolom `TotalCharges` dipangkas dari karakter spasi dan dikonversi menjadi `float64` menggunakan `pd.to_numeric(..., errors='coerce')`. Sebelas nilai `NaN` yang dihasilkan (seluruhnya berkorespondensi dengan `tenure == 0`) diisi dengan nilai `0.0`.
3. **Konstruksi Fitur (*Feature Engineering*):** Lima atribut turunan dibentuk secara deterministik dari atribut asli sebagaimana dirinci pada Tabel 2.3.
4. **Pelabelan Variabel Target:** Kolom `Churn` dipetakan menjadi bilangan bulat biner `0` (`No`) dan `1` (`Yes`). Dataset hasil pembersihan dan konstruksi fitur disimpan ke `data/processed/telco_churn_processed.csv` dengan dimensi **7.043 baris dan 25 kolom** (24 fitur input dan 1 kolom target).
5. **Pembagian Data dan Pipeline Transformasi (`ColumnTransformer`):** Dataset dibagi menggunakan `train_test_split` terstratifikasi (`test_size=0.20`, `stratify=y`, `random_state=42`) menjadi **5.634 baris data latih** (`26,54%` kelas `1`) dan **1.409 baris data uji** (`1.035` kelas `0` dan `374` kelas `1`, atau `26,54%` kelas `1`).

**Tabel 2.3 Spesifikasi Lima Fitur Hasil Konstruksi (*Feature Engineering*)**

| Nama Fitur Baru | Tipe | Rumus / Aturan Pembentukan | Rasionalitas Analitik |
| :--- | :---: | :--- | :--- |
| `TotalServices` | `int64` | $\sum_{j=1}^{8} \mathbb{I}(\text{Layanan}_j = \text{"Yes"})$ | Mengukur tingkat keterikatan layanan pelanggan (rentang `0` s.d. `8`) |
| `AvgMonthlySpend` | `float64` | $\text{TotalCharges}/\text{tenure}$ jika $\text{tenure}>0$; selain itu $\text{MonthlyCharges}$ | Mengestimasi rata-rata realisasi pengeluaran bulanan historis |
| `ChargeDiffFromAvg` | `float64` | $\text{MonthlyCharges} - \text{AvgMonthlySpend}$ | Menangkap selisih tarif berjalan terhadap rata-rata pembayaran historis |
| `HasProtectionOrSupport` | `int64` | $1$ jika memiliki minimal satu dari `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`; selain itu $0$ | Merepresentasikan kepemilikan layanan proteksi/dukungan teknis |
| `IsAutoPay` | `int64` | $1$ jika `PaymentMethod` memuat kata `"automatic"`; selain itu $0$ | Membedakan mekanisme pembayaran otomatis dari pembayaran manual |

Hubungan korelasi linear Pearson antarfitur numerik, fitur hasil konstruksi, dan target `Churn` ditunjukkan pada Gambar 2.5. Variabel `Churn` berkorelasi negatif dengan `tenure` ($r = -0,35$), `IsAutoPay` ($r = -0,21$), `TotalCharges` ($r = -0,20$), dan `HasProtectionOrSupport` ($r = -0,17$), serta berkorelasi positif dengan `MonthlyCharges` ($r = +0,19$), `AvgMonthlySpend` ($r = +0,19$), dan `SeniorCitizen` ($r = +0,15$).

![Matriks Korelasi Pearson Fitur Numerik dan Konstruksi](figures/05_correlation_heatmap.png)
*Gambar 2.5 Matriks korelasi Pearson antara atribut numerik, atribut konstruksi, dan variabel target Churn.*

Untuk mencegah kebocoran statistik data uji ke proses pelatihan (*data leakage*), transformasi fitur dikemas ke dalam objek `ColumnTransformer` dengan tiga cabang paralel:
- **Cabang Numerik Kontinu** (`tenure`, `MonthlyCharges`, `TotalCharges`, `TotalServices`, `AvgMonthlySpend`, `ChargeDiffFromAvg`): `SimpleImputer(strategy="median")` diikuti `StandardScaler()`.
- **Cabang Biner** (`SeniorCitizen`, `HasProtectionOrSupport`, `IsAutoPay`): `SimpleImputer(strategy="most_frequent")`.
- **Cabang Kategorikal Nominal** (15 kolom: `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`): `SimpleImputer(strategy="most_frequent")` diikuti `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`. Setelah ekspansi *one-hot encoding*, matriks fitur tertransformasi terdiri atas **50 dimensi fitur**.

---

### 2.4 Modeling

Lima algoritma klasifikasi diintegrasikan masing-masing dengan `ColumnTransformer` ke dalam objek `sklearn.pipeline.Pipeline` dan dievaluasi menggunakan skema **5-Fold Stratified Cross-Validation** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) pada data latih (`N = 5.634`):

1. **K-Nearest Neighbors (`KNeighborsClassifier`):** Menggunakan `n_neighbors=19` dan bobot seragam (`weights="uniform"`) pada ruang fitur yang telah distandarisasi oleh `StandardScaler`.
2. **Decision Tree (`DecisionTreeClassifier`):** Menggunakan kriteria impuritas Gini dengan pembatasan kedalaman pohon `max_depth=5`, ukuran daun minimum `min_samples_leaf=20`, dan `random_state=42` untuk membatasi *overfitting*.
3. **Logistic Regression (`LogisticRegression`):** Model klasifikasi linear probabilistik dengan penalti regularisasi $L_2$, parameter `C=1.0`, `max_iter=1000`, dan `random_state=42`.
4. **Random Forest (`RandomForestClassifier`):** Ensembel *bagging* yang menggabungkan `n_estimators=250` pohon keputusan acak dengan `max_depth=9`, `min_samples_leaf=8`, dan `random_state=42`.
5. **Gradient Boosting (`GradientBoostingClassifier`):** Ensembel *boosting* pohon sekuensial dengan konfigurasi awal `n_estimators=150`, `learning_rate=0.05`, `max_depth=3`, `subsample=0.85`, dan `random_state=42` (Friedman, 2001).

Karena *Gradient Boosting* menghasilkan rata-rata *5-Fold CV ROC-AUC* tertinggi di antara kelima model dasar (`0.8479`), tahap berikutnya melakukan penalaan parameter (*hyperparameter tuning*) menggunakan `GridSearchCV` dengan validasi silang 5-lipatan terstratifikasi dan fungsi objektif `scoring="roc_auc"`. Ruang parameter yang diuji pada notebook mencakup `n_estimators` $\in \{180, 240\}$, `learning_rate` $\in \{0.03, 0.05\}$, `max_depth` $\in \{2, 3\}$, `subsample` $\in \{0.8, 1.0\}$, dan `min_samples_leaf` $\in \{20\}$. Konfigurasi dengan skor validasi silang tertinggi diperoleh pada kombinasi **`n_estimators=240`**, **`learning_rate=0.03`**, **`max_depth=2`**, **`min_samples_leaf=20`**, dan **`subsample=0.8`**, yang menaikkan rata-rata *5-Fold CV ROC-AUC* menjadi **`0.8500 +/- 0.0118`**.

---

### 2.5 Evaluation

#### 2.5.1 Perbandingan Metrik Kinerja Antarmodel

Tabel 2.4 dan Gambar 2.6 merangkum hasil pengujian seluruh model pada data latih (*5-Fold CV*) serta data uji independen (`N = 1.409`).

**Tabel 2.4 Perbandingan Hasil Evaluasi Model pada Validasi Silang dan Data Uji**

| Skenario Model | 5-Fold CV ROC-AUC | CV F1 Mean | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Tuned, t = 0.50)** | **0.8500 +/- 0.0118** | 0.5839 | 0.8041 | 0.6713 | 0.5134 | 0.5818 | **0.8450** | **0.6630** |
| **Gradient Boosting (Tuned, t = 0.33)** | **0.8500 +/- 0.0118** | 0.5839 | 0.7786 | 0.5630 | **0.7406** | **0.6397** | **0.8450** | **0.6630** |
| Gradient Boosting (Baseline, t = 0.50) | 0.8479 +/- 0.0119 | 0.5869 | 0.7984 | 0.6585 | 0.5000 | 0.5684 | 0.8448 | 0.6595 |
| Random Forest (t = 0.50) | 0.8464 +/- 0.0095 | 0.5752 | 0.8062 | **0.6772** | 0.5160 | 0.5857 | 0.8420 | 0.6561 |
| Logistic Regression (t = 0.50) | 0.8457 +/- 0.0135 | **0.5957** | **0.8077** | 0.6645 | 0.5561 | 0.6055 | 0.8417 | 0.6306 |
| Decision Tree (t = 0.50) | 0.8261 +/- 0.0090 | 0.5745 | 0.7984 | 0.6347 | 0.5668 | 0.5989 | 0.8263 | 0.6228 |
| K-Nearest Neighbors (t = 0.50) | 0.8297 +/- 0.0090 | 0.5888 | 0.7786 | 0.5866 | 0.5615 | 0.5738 | 0.8161 | 0.5662 |

Berdasarkan Tabel 2.4, `Gradient Boosting (Tuned)` memperoleh skor tertinggi pada metrik utama pemeringkatan probabilitas, yaitu **5-Fold CV ROC-AUC = 0.8500**, **Test ROC-AUC = 0.8450**, dan **Test PR-AUC = 0.6630** (dibandingkan *no-skill baseline* PR-AUC sebesar `0.2654`). Selisih *Test ROC-AUC* antara `Gradient Boosting (Tuned)` (`0.8450`), `Random Forest` (`0.8420`), dan `Logistic Regression` (`0.8417`) berada pada rentang sempit `0.0030` hingga `0.0033`, sedangkan perbedaan lebih lebar terlihat pada *Test PR-AUC* di mana `Gradient Boosting (Tuned)` unggul `0.0324` poin di atas `Logistic Regression` (`0.6630` berbanding `0.6306`). Sementara itu, `Decision Tree` (`0.8263`) dan `KNN` (`0.8161`) mencatat *Test ROC-AUC* di bawah ambang sasaran `0.8300`.

![Perbandingan Metrik Evaluasi 6 Skenario Model](figures/06_perbandingan_metrik_model.png)
*Gambar 2.6 Perbandingan nilai Test ROC-AUC, Test Accuracy, dan Test F1-Score (t = 0.50) pada enam skenario model.*

#### 2.5.2 Analisis Confusion Matrix, Kurva ROC, dan Kurva Precision-Recall

Rincian jumlah prediksi benar dan salah pada data uji (`1.035` pelanggan kelas `0` dan `374` pelanggan kelas `1`) untuk seluruh model ditunjukkan pada Tabel 2.5 dan divisualisasikan pada Gambar 2.7.

**Tabel 2.5 Rincian Komponen Confusion Matrix pada Data Uji (N = 1.409)**

| Skenario Model | True Negative (TN) | False Positive (FP) | False Negative (FN) | True Positive (TP) | Recall Churn | Precision Churn |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| K-Nearest Neighbors (t = 0.50) | 887 | 148 | 164 | 210 | 0.5615 | 0.5866 |
| Decision Tree (t = 0.50) | 913 | 122 | 162 | 212 | 0.5668 | 0.6347 |
| Logistic Regression (t = 0.50) | 930 | 105 | 166 | 208 | 0.5561 | 0.6645 |
| Random Forest (t = 0.50) | 943 | 92 | 181 | 193 | 0.5160 | 0.6772 |
| Gradient Boosting (Tuned, t = 0.50) | 941 | 94 | 182 | 192 | 0.5134 | 0.6713 |
| **Gradient Boosting (Tuned, t = 0.33)** | **820** | **215** | **97** | **277** | **0.7406** | **0.5630** |

Pada ambang standar `t = 0.50`, seluruh model cenderung konservatif dalam memprediksi kelas positif akibat proporsi kelas `Tidak Churn` yang dominan (`73,46%`). Pada `Gradient Boosting (Tuned, t = 0.50)`, hanya 192 dari 374 pelanggan *churn* yang terdeteksi (*Recall* `51,34%`), sementara 182 pelanggan *churn* lainnya terlewat (*False Negative*). Ketika ambang keputusan diturunkan ke titik maksimum F1 (`t = 0.33`), jumlah pelanggan *churn* yang berhasil dideteksi meningkat menjadi **277 dari 374 pelanggan** (*Recall* **74,06%**, memenuhi kriteria $\ge 70\%$) dan *False Negative* berkurang hampir separuh menjadi 97 pelanggan.

![Perbandingan Confusion Matrix pada Data Uji](figures/07_confusion_matrix_models.png)
*Gambar 2.7 Matriks konfusi lima algoritma pada ambang standar 0.50 serta Gradient Boosting (Tuned) pada ambang 0.33.*

Gambar 2.8 menampilkan kurva ROC dan kurva *Precision-Recall* keenam skenario model. Kurva ROC `Gradient Boosting (Tuned)` mendominasi model pohon tunggal dan KNN di seluruh rentang *False Positive Rate*, sedangkan kurva *Precision-Recall* memperlihatkan bahwa model ensembel pohon (*Gradient Boosting* dan *Random Forest*) mempertahankan tingkat *Precision* lebih tinggi pada wilayah *Recall* rendah hingga menengah (`0.10` s.d. `0.55`) dibandingkan regresi logistik.

![Kurva ROC dan Kurva Precision-Recall](figures/08_roc_dan_pr_curve.png)
*Gambar 2.8 Perbandingan kurva ROC dan kurva Precision-Recall seluruh skenario model pada data uji.*

#### 2.5.3 Kontribusi Fitur (Feature Importance)

Untuk mengidentifikasi variabel penentu prediksi pada `Gradient Boosting (Tuned)`, diekstraksi nilai *Gini / split feature importance* dari ke-240 pohon keputusan berderajat kedalaman 2 (`max_depth=2`). Sepuluh fitur dengan kontribusi tertinggi disajikan pada Tabel 2.6, sedangkan lima belas fitur teratas divisualisasikan pada Gambar 2.9.

**Tabel 2.6 Sepuluh Fitur dengan Nilai Feature Importance Tertinggi pada Gradient Boosting (Tuned)**

| Peringkat | Nama Fitur Tertransformasi | Kelompok Atribut | Nilai Feature Importance |
| :---: | :--- | :--- | :---: |
| 1 | `Contract_Month-to-month` | Kontrak (One-Hot) | 0.3408 |
| 2 | `tenure` | Numerik Asli | 0.1980 |
| 3 | `InternetService_Fiber optic` | Layanan Internet (One-Hot) | 0.1291 |
| 4 | `OnlineSecurity_No` | Layanan Tambahan (One-Hot) | 0.0805 |
| 5 | `TechSupport_No` | Layanan Tambahan (One-Hot) | 0.0579 |
| 6 | `PaymentMethod_Electronic check` | Metode Pembayaran (One-Hot) | 0.0512 |
| 7 | `TotalCharges` | Numerik Asli (Dibersihkan) | 0.0253 |
| 8 | `MonthlyCharges` | Numerik Asli | 0.0220 |
| 9 | `AvgMonthlySpend` | Numerik Hasil Konstruksi | 0.0217 |
| 10 | `PaperlessBilling_No` | Penagihan (One-Hot) | 0.0110 |

Enam fitur teratas menyumbang **85,75%** dari total pemisahan impuritas model (`0.8575`). Struktur ini konsisten dengan pola eksplorasi data pada Subbab 2.2: status kontrak bulanan (`Contract_Month-to-month`, `0.3408`) dan masa langganan singkat (`tenure`, `0.1980`) merupakan indikator pembeda utama, diikuti oleh penggunaan internet *Fiber optic* (`0.1291`), ketiadaan layanan `OnlineSecurity` (`0.0805`) dan `TechSupport` (`0.0579`), serta pembayaran menggunakan `Electronic check` (`0.0512`). Dua fitur hasil konstruksi, yakni `AvgMonthlySpend` (`0.0217`, peringkat ke-9) dan `ChargeDiffFromAvg` (`0.0091`, peringkat ke-13), turut berkontribusi di dalam lima belas fitur teratas.

![Lima Belas Fitur dengan Nilai Importance Tertinggi](figures/09_feature_importance_terbaik.png)
*Gambar 2.9 Lima belas fitur dengan nilai Gini feature importance tertinggi pada model Gradient Boosting (Tuned).*

#### 2.5.4 Analisis Ambang Keputusan, Simulasi Biaya-Manfaat, dan Keterbatasan Model

Gambar 2.10 memperlihatkan perubahan nilai *Precision*, *Recall*, *F1-Score*, serta estimasi manfaat bersih kampanye retensi pada variasi ambang probabilitas antara `0.15` hingga `0.80`. Titik maksimum *F1-Score* tercapai pada **`t = 0.33`** (`F1 = 0.6397`). Berdasarkan rumus simulasi nilai bersih $\text{Net Benefit} = (\text{TP} \times \text{USD } 210) - (\text{FP} \times \text{USD } 50)$ pada data uji ($N = 1.409$):
- Pada ambang standar `t = 0.50` ($\text{TP} = 192, \text{FP} = 94$): estimasi manfaat bersih adalah $(192 \times 210) - (94 \times 50) = 40.320 - 4.700 = \text{USD } 35.620$.
- Pada ambang maksimum F1 `t = 0.33` ($\text{TP} = 277, \text{FP} = 215$): estimasi manfaat bersih meningkat sebesar **USD 11.800** (+33,13%) menjadi $(277 \times 210) - (215 \times 50) = 58.170 - 10.750 = \text{USD } 47.420$ (dengan puncak kurva profit simulasi berada di sekitar `t = 0.20` sebesar `USD 48.940`, namun dengan tingkat *False Positive* yang jauh lebih besar).

![Analisis Ambang Keputusan dan Simulasi Biaya-Manfaat](figures/10_optimasi_threshold_dampak_bisnis.png)
*Gambar 2.10 Kurva trade-off Precision-Recall-F1 dan simulasi biaya-manfaat retensi terhadap variasi ambang keputusan.*

Meskipun seluruh target evaluasi pada Tabel 2.1 terpenuhi, evaluasi objektif mencatat empat **keterbatasan model** yang harus diperhatikan dalam penggunaan operasional:

1. **Kenaikan False Positive pada Ambang `t = 0.33`:** Penurunan ambang dari `0.50` ke `0.33` menurunkan *Test Accuracy* keseluruhan dari `0.8041` menjadi `0.7786` dan menurunkan *Precision* dari `0.6713` menjadi `0.5630` (jumlah *False Positive* naik dari 94 menjadi 215 pelanggan). Artinya, sekitar 43,70% pelanggan yang diprediksi masuk kelas risiko *churn* pada ambang `0.33` sebenarnya tidak berhenti berlangganan, sehingga intervensi berbiaya tinggi sebaiknya dibatasi pada segmen probabilitas tinggi ($\ge 0.60$), sedangkan segmen menengah (`0.33`–`0.59`) diberikan intervensi berbiaya rendah seperti pengingat layanan atau penawaran kontrak tanpa potongan harga besar.
2. **Sisa Pelanggan Churn yang Tidak Terdeteksi:** Pada `t = 0.33`, masih terdapat 97 dari 374 pelanggan *churn* (25,94%) yang tidak terdeteksi (*False Negative*), menunjukkan adanya faktor pendorong keluarnya pelanggan yang tidak terekam oleh atribut tabel langganan.
3. **Ketiadaan Variabel Perilaku Dinamis dan Kualitas Layanan:** Dataset tidak mencatat perubahan volume pemakaian kuota bulanan, gangguan jaringan teknis, riwayat tiket keluhan pelanggan, maupun penawaran harga kompetitor.
4. **Sensitivitas Asumsi Parameter Finansial:** Nilai estimasi manfaat bersih (`USD 47.420`) bergantung pada parameter tetap (`+USD 210` per *True Positive* dan `-USD 50` per *False Positive*). Apabila biaya insentif aktual meningkat atau tingkat keberhasilan kampanye retensi menurun, titik ambang ekonomis akan bergeser ke arah nilai probabilitas yang lebih tinggi.

---

### 2.6 Deployment

Tahap *Deployment* mengemas seluruh pipeline prapemrosesan (`ColumnTransformer`) dan estimator terlatih (`GradientBoostingClassifier` hasil `GridSearchCV`) ke dalam satu berkas serialisasi `models/best_model.joblib` berukuran `350,0 KB`, didampingi berkas metadata `models/model_metadata.json`. Pengujian pemuatan ulang artefak (`joblib.load`) pada dua skenario profil pelanggan baru menghasilkan keluaran konsisten sebagaimana tercantum pada Tabel 2.7.

**Tabel 2.7 Hasil Pengujian Inferensi Pipeline Tersimpan (`Threshold = 0.33`)**

| Profil Skenario Uji | Kontrak | Tenure (Bulan) | Layanan Internet | Tagihan Bulanan | Probabilitas Churn | Prediksi Kelas | Kelompok Risiko |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pelanggan Baru Fiber Month-to-Month | Month-to-month | 2 | Fiber optic | USD 85,50 | 0.7666 (76,66%) | Churn (1) | Tinggi ($\ge 0.60$) |
| Pelanggan Kontrak 2 Tahun Auto-Pay | Two year | 54 | DSL | USD 68,40 | 0.0242 (2,42%) | Tidak Churn (0) | Rendah ($< 0.33$) |

Untuk mensimulasikan penggunaan operasional oleh tim retensi, artefak `models/best_model.joblib` diintegrasikan ke dalam aplikasi web interaktif berbasis **Streamlit** pada berkas `app/app.py` yang terdiri atas tiga tab fungsional:
1. **Tab Prediksi Pelanggan Individu:** Menyediakan formulir input 19 atribut pelanggan, pengaturan mode ambang keputusan (`0.33`, `0.50`, atau kustom), tombol pemuatan profil contoh, perhitungan otomatis ke-5 fitur hasil konstruksi, kartu klasifikasi kelas risiko, serta daftar opsi tindakan operasional berbasis aturan kondisi atribut pelanggan.
2. **Tab Prediksi Massal (Batch CSV):** Memfasilitasi pengunggahan berkas CSV daftar pelanggan untuk pemeringkatan risiko *churn* secara kolektif. Pada pengujian menggunakan 30 sampel acak dataset (`random_state=42`), sistem mengidentifikasi 10 pelanggan (33,3%) ke dalam kelas `Churn (1)` dengan total nilai tagihan bulanan berisiko (*MRR at risk*) sebesar `USD 781,00 / bulan`, serta menyediakan tombol unduh tabel prioritas retensi berformat `.csv`.
3. **Tab Evaluasi Model CRISP-DM:** Menampilkan tabel perbandingan metrik keenam skenario model dari `model_metadata.json` beserta keempat grafik evaluasi utama (`07` s.d. `10`).

Seluruh kode sumber, notebook `notebooks/proyek_klasifikasi_crispdm.ipynb` yang telah diverifikasi eksekusinya pada **Google Colab**, dataset mentah dan terproses, artefak model, aplikasi Streamlit, grafik evaluasi, serta dokumentasi telah dikelola dalam sistem kontrol versi Git dan dipublikasikan pada repositori **GitHub** `https://github.com/rueel/proyek-klasifikasi-datascience`.

---

## BAB III PENUTUP

### 3.1 Kesimpulan

Berdasarkan hasil pelaksanaan proyek klasifikasi *customer churn* mengikuti enam tahapan metodologi CRISP-DM, diperoleh kesimpulan sebagai berikut:

1. Permasalahan tingginya tingkat berhenti berlangganan pada dataset *IBM Telco Customer Churn* (`1.869` dari `7.043` pelanggan atau `26,54%`) dapat diformulasikan ke dalam tugas *Supervised Learning - Binary Classification* dengan sasaran terukur *ROC-AUC* $\ge 0.83$ dan *Recall* kelas positif $\ge 0.70$ untuk mendukung penargetan program retensi pelanggan.
2. Audit kualitas data mengidentifikasi 0 duplikasi `customerID`, 0 nilai `NaN` eksplisit, 0 *outlier* berdasarkan aturan $1.5 \times \text{IQR}$, serta 11 baris string spasi kosong pada kolom `TotalCharges` yang seluruhnya berasal dari pelanggan baru dengan `tenure = 0` bulan (`Churn = No`). Penanganan dilakukan melalui konversi numerik dan imputasi `0.0`, konstruksi lima fitur turunan (`TotalServices`, `AvgMonthlySpend`, `ChargeDiffFromAvg`, `HasProtectionOrSupport`, `IsAutoPay`), serta pembungkusan `SimpleImputer`, `StandardScaler`, dan `OneHotEncoder` di dalam `ColumnTransformer` yang bebas dari *data leakage*.
3. Dari lima algoritma yang diuji menggunakan *5-Fold Stratified Cross-Validation* pada data latih ($N = 5.634$) dan diuji pada data uji ($N = 1.409$), model `Gradient Boosting (Tuned)` hasil `GridSearchCV` (`n_estimators=240`, `learning_rate=0.03`, `max_depth=2`, `min_samples_leaf=20`, `subsample=0.8`) mencapai nilai tertinggi pada **5-Fold CV ROC-AUC (`0.8500 +/- 0.0118`)**, **Test ROC-AUC (`0.8450`)**, dan **Test PR-AUC (`0.6630`)**, melampaui *Random Forest* (`0.8420`), *Logistic Regression* (`0.8417`), *Decision Tree* (`0.8263`), dan *KNN* (`0.8161`). Lima variabel penentu utama prediksi adalah `Contract_Month-to-month` (`0.3408`), `tenure` (`0.1980`), `InternetService_Fiber optic` (`0.1291`), `OnlineSecurity_No` (`0.0805`), dan `TechSupport_No` (`0.0579`).
4. Penyesuaian ambang keputusan dari `t = 0.50` ke titik maksimum F1 `t = 0.33` meningkatkan *Test Recall* kelas `Churn` dari `0.5134` (192 dari 374 terdeteksi) menjadi `0.7406` (277 dari 374 terdeteksi) dan *Test F1-Score* dari `0.5818` menjadi `0.6397`, disertai kenaikan estimasi manfaat bersih simulasi dari `USD 35.620` menjadi `USD 47.420`, dengan konsekuensi penurunan *Precision* dari `0.6713` menjadi `0.5630`. Artefak pipeline `models/best_model.joblib` telah berhasil diverifikasi pada Google Colab, aplikasi simulasi Streamlit (`app/app.py`), dan repositori GitHub.

### 3.2 Saran

Saran pengembangan teknis dan operasional untuk penelitian atau implementasi lanjutan adalah sebagai berikut:

1. **Penambahan Atribut Perilaku Dinamis:** Mengintegrasikan data deret waktu pemakaian layanan bulanan, riwayat gangguan teknis jaringan, dan log kontak layanan pelanggan guna menekan proporsi *False Negative* (`25,94%` pada `t = 0.33`) yang belum tertangkap oleh atribut profil statis.
2. **Skema Intervensi Retensi Berjenjang (*Tiered Retention Policy*):** Membedakan jenis perlakuan antara kelompok probabilitas tinggi ($\ge 0.60$) dan kelompok menengah (`0.33`–`0.59`) untuk membatasi beban biaya insentif akibat *False Positive* (`215` pelanggan pada data uji).
3. **Kalibrasi Probabilitas dan Pemantauan Model (*Model Monitoring*):** Menambahkan evaluasi kalibrasi probabilitas (seperti *Brier score* dan *Platt scaling* / *isotonic calibration*) serta mekanisme pemantauan pergeseran distribusi fitur (*data drift*) secara berkala apabila model diterapkan pada lingkungan produksi.

---

## DAFTAR PUSTAKA

BlastChar. (2018). *Telco customer churn* [Data set]. Kaggle. https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc.

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, 29(5), 1189-1232. https://doi.org/10.1214/aos/1013203451

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90-95. https://doi.org/10.1109/MCSE.2007.55

IBM. (2019). *Telco customer churn on ICP4D* [Data repository]. GitHub. https://github.com/IBM/telco-customer-churn-on-icp4d

McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*, 56-61. https://doi.org/10.25080/Majora-92bf1922-00a

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.

Waskom, M. L. (2021). Seaborn: Statistical data visualization. *Journal of Open Source Software*, 6(60), 3021. https://doi.org/10.21105/joss.03021

---

## LAMPIRAN DOKUMENTASI

**Tautan Artefak Proyek Daring:**
- Repositori GitHub: https://github.com/rueel/proyek-klasifikasi-datascience
- Notebook Google Colab: https://colab.research.google.com/github/rueel/proyek-klasifikasi-datascience/blob/main/notebooks/proyek_klasifikasi_crispdm.ipynb

### Lampiran 1. Direktori Google Drive Materi Praktik Dosen
![Lampiran 1 Google Drive Materi Praktik Dosen](screenshots/01_google_drive_materi_dosen.png)
*Lampiran 1. Tampilan folder Google Drive materi praktik dosen yang memuat notebook latihan persiapan data, pemodelan, deployment, template Business Understanding, serta subfolder Dataset.*

### Lampiran 2. Halaman Utama Dataset Publik Kaggle Telco Customer Churn
![Lampiran 2 Halaman Utama Dataset Kaggle](screenshots/02_kaggle_dataset_overview.png)
*Lampiran 2. Halaman ikhtisar dataset publik Telco Customer Churn (`blastchar/telco-customer-churn`) pada platform Kaggle.*

### Lampiran 3. Peninjau Struktur Berkas Data Explorer pada Kaggle
![Lampiran 3 Data Explorer Kaggle](screenshots/03_kaggle_data_explorer.png)
*Lampiran 3. Tampilan Data Explorer berkas `WA_Fn-UseC_-Telco-Customer-Churn.csv` (7.043 baris dan 21 kolom) pada Kaggle.*

### Lampiran 4. Halaman Utama Aplikasi Simulasi Deployment Streamlit
![Lampiran 4 Dashboard Utama Streamlit](screenshots/04_streamlit_dashboard_utama.png)
*Lampiran 4. Antarmuka utama aplikasi Streamlit (`app/app.py`) yang menampilkan identitas proyek, konfigurasi ambang keputusan, ringkasan metrik model, dan formulir input pelanggan.*

### Lampiran 5. Hasil Inferensi Pelanggan Individu Kelompok Risiko Tinggi pada Streamlit
![Lampiran 5 Prediksi Risiko Tinggi Streamlit](screenshots/05_streamlit_prediksi_risiko_tinggi.png)
*Lampiran 5. Hasil klasifikasi pelanggan contoh berisiko tinggi (`Probabilitas Churn: 76,66%`, kelas `Churn (1)` pada ambang `0.33`) beserta nilai fitur hasil konstruksi dan daftar opsi tindakan operasional.*

### Lampiran 6. Hasil Inferensi Pelanggan Individu Kelompok Risiko Rendah pada Streamlit
![Lampiran 6 Prediksi Risiko Rendah Streamlit](screenshots/06_streamlit_prediksi_pelanggan_loyal.png)
*Lampiran 6. Hasil klasifikasi pelanggan contoh berisiko rendah (`Probabilitas Churn: 2,42%`, kelas `Tidak Churn (0)` pada ambang `0.33`).*

### Lampiran 7. Modul Inferensi Massal (Batch CSV) pada Streamlit
![Lampiran 7 Batch Scoring CSV Streamlit](screenshots/07_streamlit_batch_scoring.png)
*Lampiran 7. Pengujian skoring massal 30 sampel pelanggan acak (`random_state=42`) pada Streamlit yang mengidentifikasi 10 pelanggan kelas `Churn (1)` beserta fasilitas unduh berkas CSV.*

### Lampiran 8. Modul Evaluasi Model CRISP-DM pada Streamlit
![Lampiran 8 Evaluasi Model Streamlit](screenshots/08_streamlit_evaluasi_crispdm.png)
*Lampiran 8. Tampilan tab evaluasi model CRISP-DM pada Streamlit yang memuat tabel perbandingan enam skenario model dan visualisasi grafik evaluasi.*

### Lampiran 9. Tampilan Notebook Utama pada Lingkungan Google Colab
![Lampiran 9 Ikhtisar Notebook Google Colab](screenshots/09_colab_notebook_overview.png)
*Lampiran 9. Tampilan bagian awal notebook `proyek_klasifikasi_crispdm.ipynb` yang terhubung ke runtime Python 3 pada Google Colab beserta panel daftar isi tahapan CRISP-DM dan tabel identitas mahasiswa.*

### Lampiran 10. Proses Eksekusi Run All dan GridSearchCV pada Google Colab
![Lampiran 10 Eksekusi GridSearchCV Google Colab](screenshots/09_colab_runall_progress2.png)
*Lampiran 10. Proses eksekusi sel pencarian parameter `GridSearchCV` (*5-Fold Stratified Cross-Validation*) saat menjalankan perintah Run all pada Google Colab.*

### Lampiran 11. Penyelesaian Eksekusi Seluruh Sel Notebook pada Google Colab
![Lampiran 11 Penyelesaian Eksekusi Google Colab](screenshots/10_colab_eksekusi_evaluasi.png)
*Lampiran 11. Indikator penyelesaian eksekusi seluruh sel notebook pada Google Colab yang menampilkan bagian ringkasan hasil evaluasi dan keterbatasan model.*

### Lampiran 12. Halaman Utama Repositori Proyek pada GitHub
![Lampiran 12 Ikhtisar Repositori GitHub](screenshots/11_github_repository_overview.png)
*Lampiran 12. Tampilan struktur direktori lengkap repositori publik `rueel/proyek-klasifikasi-datascience` pada GitHub beserta badge pembuka Google Colab.*

### Lampiran 13. Dokumentasi Identitas dan Ringkasan CRISP-DM pada GitHub README
![Lampiran 13 README Identitas dan CRISP-DM GitHub](screenshots/12_github_readme_identitas.png)
*Lampiran 13. Tampilan bagian identitas mahasiswa dan ringkasan enam tahapan metodologi CRISP-DM pada halaman `README.md` repositori GitHub.*
