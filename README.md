# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech (Jaya Jaya Institut)

## Business Understanding

**Jaya Jaya Institut** merupakan institusi pendidikan tinggi yang berdiri sejak tahun 2000 dan telah mencetak banyak lulusan dengan reputasi baik. Namun, institusi ini menghadapi tantangan serius berupa tingginya angka mahasiswa yang tidak menyelesaikan pendidikan (*dropout*). Dari **4.424 mahasiswa** pada data historis, sebanyak **1.421 mahasiswa (32,12%)** berstatus *dropout* — hampir **1 dari 3 mahasiswa**.

Tingginya tingkat *dropout* berdampak pada reputasi institusi, retensi mahasiswa, serta efektivitas alokasi sumber daya akademik dan keuangan. Proyek ini membangun analisis eksploratif, *business dashboard* untuk pemantauan performa mahasiswa, serta prototipe *Early Warning System* berbasis *machine learning* guna mendeteksi risiko *dropout* sedini mungkin.

### Permasalahan Bisnis
1. **Tingginya angka *dropout* (32,12%)** tanpa adanya pemantauan dini yang terintegrasi untuk mengidentifikasi mahasiswa berisiko.
2. **Belum terpetakannya faktor utama yang berasosiasi dengan *dropout*** — baik dari sisi finansial, performa akademik awal (Semester 1 & 2), demografis, waktu kuliah, maupun perbedaan antar program studi.
3. **Intervensi belum terarah dan masih reaktif** karena belum tersedia skor risiko terukur (`P(Dropout)`) untuk membantu memprioritaskan bimbingan akademik, konseling, atau bantuan finansial.

### Cakupan Proyek
- **Eksplorasi & Pemahaman Data (EDA):** Analisis pada dataset [data/data.csv](data/data.csv) (**4.424 baris × 37 kolom**, delimiter `;`, **0 *missing value***, **0 duplikat**) dengan distribusi kelas `Status`:
  - `Graduate`: **2.209 mahasiswa (49,93%)**
  - `Dropout`: **1.421 mahasiswa (32,12%)**
  - `Enrolled`: **794 mahasiswa (17,95%)**
- **Formulasi Target Biner (`Dropout` vs `Graduate`):**
  - `1` = `Dropout` (**1.421 mahasiswa**) — kelas positif yang diprioritaskan untuk deteksi dini.
  - `0` = `Graduate` (**2.209 mahasiswa**) — mahasiswa yang telah menyelesaikan studi.
  - **Pemisahan `Enrolled` (`794` mahasiswa):** Seluruh mahasiswa berstatus `Enrolled` **dikeluarkan dari data latih dan uji** (tidak digabung ke `Non-Dropout`) karena status akhir mereka belum terjadi. Subset ini disimpan ke `enrolled_future` khusus untuk **prediksi dan pemeringkatan risiko masa depan** (tanpa evaluasi akurasi label).
  - **Titik waktu prediksi:** **Pasca-Semester 2 (akhir Tahun Pertama)** karena seluruh 36 fitur `MODEL_FEATURES` mencakup performa akademik Semester 1 dan Semester 2 (termasuk `Curricular_units_2nd_sem_approved`).
- **Pemodelan & Evaluasi:** Pembagian data *stratified* 80/20 (`random_state=42`) pada **3.630** mahasiswa (`X_train`: **2.904**, **`X_test`: `n=726`** terdiri dari `284` `Dropout` dan `442` `Graduate`, tanpa SMOTE) **sebelum** seluruh *preprocessing* (`Pipeline` + `ColumnTransformer`). Dilakukan perbandingan **`Logistic Regression` (terpilih)** vs **`HistGradientBoosting`** menggunakan *5-Fold Stratified Cross-Validation* (`scoring="average_precision"`), penentuan *threshold* murni dari probabilitas *out-of-fold* (OOF) CV, evaluasi lengkap pada `X_test`, serta `permutation_importance` per fitur asli.
- **Dashboard & Prototipe Aplikasi:** Pembuatan *business dashboard* berbasis `data/dashboard_students.csv` dan aplikasi web **Streamlit** (`app.py`) untuk prediksi individual, prediksi *batch* (CSV), dan ringkasan model/risiko.

### Persiapan

**Sumber data:**
- [Dicoding Dataset — Students' Performance (GitHub)](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance)
- [UCI Machine Learning Repository — Predict Students' Dropout and Academic Success](https://doi.org/10.24432/C5MC89)
- Tersimpan lokal di `data/data.csv` dengan dokumentasi variabel di `data/DATASET_README.md`.

> **Catatan perbedaan penamaan:** Pada `data/DATASET_README.md`, kolom target tertulis `Target`, sedangkan pada `data/data.csv` bernama `Status` dengan penamaan fitur menggunakan *underscore* (mis. `Tuition_fees_up_to_date`, `Age_at_enrollment`).

**Struktur folder submission:**
```text
a590-Belajar-Penerapan-Data-Science-a590_proyek_akhir/
├── .gitignore
├── app.py                              # Prototipe aplikasi Streamlit (3 tab)
├── notebook.ipynb                      # Notebook CRISP-DM (EDA, preprocessing, modeling, evaluasi)
├── requirements.txt                    # Dependensi Python/Streamlit untuk lokal & cloud
├── README.md                           # Dokumentasi utama proyek
├── addya_virna-dashboard-1.png         # Screenshot dashboard 1 (Overview KPI)
├── addya_virna-dashboard-2.png         # Screenshot dashboard 2 (Faktor Finansial)
├── addya_virna-dashboard-3.png         # Screenshot dashboard 3 (Demografis & Jadwal)
├── addya_virna-dashboard-4.png         # Screenshot dashboard 4 (Program Studi)
├── addya_virna-dashboard-5.png         # Screenshot dashboard 5 (Performa Sem 1 & 2)
├── addya_virna-dashboard-6.png         # Screenshot dashboard 6 (Filter Interaktif)
├── addya_virna-video.mp4               # Video penjelasan singkat (maks. 5 menit)
├── data/
│   ├── data.csv                        # Dataset mentah (4.424 × 37, delimiter ";")
│   ├── dashboard_students.csv          # Dataset dashboard berlabel manusiawi & rasio aman (4.424 × 57)
│   └── DATASET_README.md               # Kamus variabel & referensi dataset UCI
├── model/
│   └── dropout_pipeline.joblib         # Pipeline final, feature_names_in_, threshold CV & metrik
└── outputs/
    └── enrolled_risk_ranking.csv       # Peringkat prioritas risiko 794 mahasiswa Enrolled
```

**Setup environment:**
Proyek ini menggunakan **Python 3.12+** (pilih **Python 3.12+** pada *Advanced settings* Streamlit Community Cloud karena `scikit-learn==1.10.0` mensyaratkan `Python>=3.12`).

Dependensi utama pada `requirements.txt` (selaras dengan artefak `model/dropout_pipeline.joblib` dan aman terhadap format *pickle* NumPy 2.x):
- `scikit-learn==1.10.0`, `joblib==1.6.0`
- `numpy>=2.0.0,<3`, `pandas>=2.2.0,<3`, `scipy>=1.13.0,<2`
- `matplotlib>=3.8.0,<4`, `seaborn>=0.13.0,<0.14`, `streamlit>=1.40.0,<2`

```bash
# 1. Buat & aktifkan virtual environment (opsional, disarankan)
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Instal seluruh dependensi
pip install -r requirements.txt
```

## Business Dashboard

*Business dashboard* dibangun menggunakan sumber data **`data/dashboard_students.csv`** (**4.424 baris × 57 kolom**, `0` missing value, `0` `NaN`/`inf`) yang telah memetakan kode angka mentah menjadi label yang mudah dibaca (`Course_name`, `Tuition_status`, `Debtor_label`, `Scholarship_label`, `Attendance_label`, `Gender_label`, `Age_group`) serta menambahkan rasio kelulusan aman (`Sem1_pass_rate`, `Sem2_pass_rate`, `Overall_pass_rate`, `Zero_approved_sem1`, `Zero_approved_sem2`).

- **Tautan Dashboard & Akses:** https://jaya-jaya-dropout-addya.streamlit.app/ (tersedia langsung pada tab **"Business Dashboard"** dan **"Ringkasan Model & Insight"**, dapat diakses publik tanpa login).
- **Daftar Screenshot Wajib:**
  - `addya_virna-dashboard-1.png` — Overview KPI pada tab *Business Dashboard* (total mahasiswa, jumlah & persentase `Graduate`, `Dropout`, `Enrolled`, serta rata-rata *dropout* kampus).
  - `addya_virna-dashboard-2.png` — Proporsi *dropout* dan status akhir berdasarkan kelancaran pembayaran biaya kuliah (`Tuition_status`).
  - `addya_virna-dashboard-3.png` — Distribusi `Status` dan risiko *dropout* berdasarkan kelompok usia (`Age_group`).
  - `addya_virna-dashboard-4.png` — Peringkat tingkat *dropout* per program studi (`Course_name` beserta `n` sampel) dibandingkan garis vertikal rata-rata *dropout* kampus.
  - `addya_virna-dashboard-5.png` — Tampilan filter interaktif aktif (`Course_name`, `Status`, `Tuition_status`, `Scholarship_label`, `Age_group`) yang memperbarui KPI dan grafik secara dinamis.
  - `addya_virna-dashboard-6.png` — Ringkasan model & risiko pada tab *Ringkasan Model & Insight* (metrik evaluasi, *confusion matrix*, *permutation importance*, dan distribusi risiko mahasiswa `Enrolled`).
- **Komponen Monitoring Utama:**
  - **KPI:** Total mahasiswa (`4.424`), `Graduate` (`2.209` / `49,93%`), `Dropout` (`1.421` / `32,12%`), `Enrolled` (`794` / `17,95%`).
  - **Visualisasi & Filter Interaktif:** Filter berdasarkan `Course_name`, `Status`, `Tuition_status`, `Debtor_label`, `Scholarship_label`, `Attendance_label`, dan `Age_group` untuk memantau perubahan tingkat *dropout* di tiap segmen.
  - **Catatan Interpretasi:** Pola historis menunjukkan bahwa penerima beasiswa (`Scholarship_label = Ya`) **berasosiasi dengan** tingkat *dropout* yang jauh lebih rendah (**12,19%** vs **38,71%** pada non-penerima). Namun, hubungan ini bersifat observasional/asosiatif — bukan bukti sebab-akibat langsung.

## Menjalankan Sistem Machine Learning

Prototipe sistem prediksi berbasis **Streamlit** (`app.py`) memuat **`model/dropout_pipeline.joblib`** menggunakan `@st.cache_resource`, memvalidasi ketat jumlah/nama/urutan `model.feature_names_in_` terhadap 36 `MODEL_FEATURES`, dan menyediakan 3 tab:
1. **Prediksi Individual:** Input manual berlabel manusiawi (`st.selectbox` untuk fitur berkode seperti `Course`, `st.number_input` dengan batas wajar untuk numerik), tombol preset cepat (*Contoh Risiko Tinggi*, *Contoh Risiko Rendah*, *Reset ke Default*), serta opsi memuat contoh baris mahasiswa **`Enrolled`** dari `outputs/enrolled_risk_ranking.csv`.
2. **Batch Prediction (CSV):** Unggah file CSV (mendukung delimiter `;` atau `,`), validasi kolom otomatis, ringkasan distribusi kategori risiko, filter tabel, template CSV contoh, dan tombol unduh hasil prediksi.
3. **Ringkasan Model & Insight:** Metrik evaluasi dari bundle model, *confusion matrix* (`X_test`, `n=726`), *top 12 permutation importance*, ringkasan distribusi risiko **794 mahasiswa `Enrolled`**, serta catatan metodologi & etika penggunaan.

**Tautan Aplikasi (Streamlit Community Cloud):**
- `https://jaya-jaya-dropout-addya.streamlit.app/`

**Menjalankan secara lokal:**
```bash
streamlit run app.py
```

### Ringkasan Performa Model Terpilih

Dua model dibandingkan di dalam `Pipeline` + `ColumnTransformer` dengan *5-Fold Stratified Cross-Validation* (`scoring="average_precision"`, `n_jobs=1`) pada data latih `X_train` (`2.904` baris, kelas `Dropout=1` vs `Graduate=0`): **`Logistic Regression` (terpilih)** vs **`HistGradientBoosting`**.

**`Logistic Regression` (`solver='lbfgs'`, `C=0.33`, `max_iter=1000`)** dipilih karena memiliki `CV PR-AUC` yang setara dengan `HistGradientBoosting` (selisih `< 0,005`), gap *overfitting* paling kecil, ringan, serta jauh lebih interpretatif bagi tim akademik.

| Metrik Evaluasi | Nilai |
|---|---:|
| **5-Fold CV PR-AUC (`average_precision`)** | **0,9437** (`OOF = 0,9435`) |
| **Test ROC-AUC (`X_test`, `n=726`)** | **0,9758** (Train: `0,9601`) |
| **Test PR-AUC (`X_test`, `n=726`)** | **0,9737** (Train: `0,9573`) |
| **Threshold Optimal (dari OOF CV)** | **0,4382** |
| **Test Precision (`Dropout`, `@0,4382`)** | **0,8855** |
| **Test Recall (`Dropout`, `@0,4382`)** | **0,9261** (263 dari 284 aktual *dropout*) |
| **Test F1-Score (`Dropout`, `@0,4382`)** | **0,9053** |
| **Test Accuracy (`@0,4382`)** | **0,9242** |

*Confusion Matrix (`X_test`, `n=726`, threshold CV `0,4382`):* **`TN = 408`**, **`FP = 34`**, **`FN = 21`**, **`TP = 263`**.

**5 Fitur Teratas (`permutation_importance` berdasarkan penurunan PR-AUC di `X_test`):**
1. `Curricular_units_2nd_sem_approved` (`0,2778`)
2. `Curricular_units_1st_sem_approved` (`0,1210`)
3. `Curricular_units_2nd_sem_enrolled` (`0,0414`)
4. `Tuition_fees_up_to_date` (`0,0189`)
5. `Curricular_units_1st_sem_enrolled` (`0,0153`)

**Distribusi Prediksi Risiko pada 794 Mahasiswa `Enrolled` (`outputs/enrolled_risk_ranking.csv`):**

| Kategori Risiko | Rentang `P(Dropout)` | Jumlah Mahasiswa `Enrolled` | Arahan Tindak Lanjut |
|---|---|---:|---|
| **Tinggi** | `≥ 0,65` | **261** | Prioritas intervensi dini: bimbingan intensif, skema cicilan UKT, atau evaluasi beasiswa. |
| **Sedang** | `0,35 – 0,65` | **211** | Evaluasi akademik berkala, pengingat pembayaran, dan penawaran sesi konseling. |
| **Rendah** | `< 0,35` | **322** | Pemantauan akademik rutin tiap akhir semester. |

> *Catatan etika & metodologi:* Label biner `Dropout` ditandai pada threshold CV **`0,4382`**. Prediksi pada `794` mahasiswa `Enrolled` bersifat prospektif (tanpa metrik akurasi karena label akhir belum terjadi). Skor `P(Dropout)` wajib digunakan sebagai **alat bantu peringatan dini** (*early warning*) untuk pendampingan mahasiswa — **bukan** keputusan administratif otomatis.

## Conclusion

1. **Skala Permasalahan Nyata:** Dari **4.424 mahasiswa**, sebanyak **1.421 (32,12%)** mengalami *dropout*, **2.209 (49,93%)** lulus, dan **794 (17,95%)** masih berstatus `Enrolled`.
2. **Faktor Finansial & Akademik Awal Paling Menonjol:**
  - Mahasiswa dengan **tunggakan biaya kuliah** mengalami *dropout* **86,55%** (vs **24,74%** lancar), dan mahasiswa berstatus **debitur** sebesar **62,03%** (vs **28,28%**). Di sisi lain, status **penerima beasiswa berasosiasi dengan** tingkat *dropout* yang jauh lebih rendah (**12,19%** vs **38,71%**), meski hubungan ini perlu ditafsirkan sebagai asosiasi historis (bukan klaim sebab-akibat langsung).
  - Mahasiswa dengan **0 mata kuliah lulus** memiliki tingkat *dropout* **79,4%** di Semester 1 dan **83,6%** di Semester 2. Ketika difilter hanya untuk `grade > 0`, selisih rata-rata nilai `Dropout` vs `Graduate` relatif kecil (`12,12` vs `13,10` di Sem 1), menegaskan bahwa **ketidakaktifan akademik / gagal meluluskan MK** merupakan indikator yang jauh lebih kuat.
3. **Segmen Rentan:** Kelompok usia **≥26 tahun** (>50% *dropout*, puncak **59,79%** pada usia 26–30 th), mahasiswa **kelas malam** (**42,86%** vs **30,80%** pagi/siang), **laki-laki** (**45,05%** vs **25,10%** perempuan), serta beberapa program studi dengan tingkat *dropout* >50%: *Equiculture* (**55,3%**, `n=141`), *Informatics Engineering* (**54,1%**, `n=170`), dan *Management (Evening)* (**50,7%**, `n=268`). (*Biofuel Production Tech* mencatat **66,7%**, namun perlu kehati-hatian karena ukuran sampel sangat kecil, `n=12`.)
4. **Kesiapan Sistem *Early Warning*:** Pipeline final **`Logistic Regression`** tersimpan di **`model/dropout_pipeline.joblib`** dengan **`CV PR-AUC = 0,9437`**, **`Test ROC-AUC = 0,9758`**, **`Test PR-AUC = 0,9737`**, serta **`Recall Dropout = 0,9261`** dan **`F1 = 0,9053`** pada threshold CV **`0,4382`** (`n=726`, tanpa indikasi *overfitting*), dan telah digunakan untuk memeringkat **794 mahasiswa `Enrolled`** (`261` Tinggi, `211` Sedang, `322` Rendah).

### Rekomendasi Action Items
- **Intervensi Tunggakan Biaya Kuliah & Evaluasi Bantuan Beasiswa:** Terapkan peringatan otomatis sebelum jatuh tempo pembayaran dan sediakan skema cicilan/penangguhan biaya kuliah bagi mahasiswa yang menunggak (`Tuition_fees_up_to_date = 0`) atau berstatus debitur (`Debtor = 1`), sambil mengevaluasi efektivitas program beasiswa secara lebih mendalam mengingat asosiasi historisnya dengan retensi tinggi (**12,19%** *dropout*).
- **Sistem Peringatan Dini MK Lulus Semester 1–2:** Jadwalkan *early academic check-in* setiap pertengahan dan akhir semester untuk mahasiswa yang gagal mengikuti evaluasi atau terancam **0 MK lulus**, lengkap dengan dukungan *tutoring*, remedial, atau penyesuaian beban SKS.
- **Dukungan Fleksibel untuk Mahasiswa Usia ≥26 Tahun & Kelas Malam:** Sediakan layanan akademik dan konseling di luar jam kerja, materi rekaman/asinkron, serta opsi jadwal belajar yang fleksibel bagi mahasiswa dewasa dan kelas malam.
- **Audit & Pendampingan Khusus Program Studi Berisiko Tinggi:** Evaluasi kurikulum, beban evaluasi, dan metode pengajaran pada prodi dengan *dropout* >50% (*Equiculture*, *Informatics Engineering*, *Management (Evening)*), serta replikasi praktik baik dari prodi berkinerja retensi tinggi seperti *Nursing* (**15,4%**) dan *Social Service* (**18,3%**).
- **Operasionalisasi Rutin Peringkat Risiko `Enrolled`:** Gunakan `outputs/enrolled_risk_ranking.csv` dan tab *Batch Prediction* pada `app.py` tiap akhir tahun pertama untuk memprioritaskan pendampingan bagi **261 mahasiswa `Enrolled` kategori Risiko Tinggi (`≥ 0,65`)** terlebih dahulu, lalu evaluasi dan latih ulang model secara berkala dengan data kohort terbaru.