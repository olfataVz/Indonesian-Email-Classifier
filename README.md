# Laporan Proyek Machine Learning - Spam Classifier

## Project Overview

Spam merupakan salah satu tantangan utama dalam komunikasi digital, khususnya melalui layanan pesan singkat (SMS) dan email. Pesan spam sering kali berisi promosi tidak diinginkan, penipuan, atau tautan berbahaya yang dapat membahayakan pengguna secara pribadi maupun finansial. Oleh karena itu, deteksi spam secara otomatis menjadi kebutuhan penting yang terus berkembang.

Proyek ini bertujuan untuk membangun sistem klasifikasi pesan teks menjadi kategori **"spam"** atau **"ham"** (pesan normal) menggunakan algoritma machine learning dan deep learning. Dengan dataset berisi sekitar 2.636 pesan SMS/email, kami membandingkan tiga pendekatan modeling:

1. **Machine Learning Tradisional** menggunakan Random Forest.
2. **Deep Learning dengan RNN (LSTM)**.
3. **Deep Learning dengan RNN (GRU)**.

Setiap model akan dievaluasi menggunakan metrik seperti akurasi, precision, recall, dan F1-score untuk mengukur performanya dalam mendeteksi pesan spam secara akurat.

Menurut [Symantec Internet Security Threat Report](https://www.broadcom.com/company/newsroom/press-releases?filtr=2020), lebih dari 50% email global adalah spam. Deteksi otomatis berbasis AI bukan hanya meningkatkan efisiensi, tetapi juga meningkatkan keamanan dan pengalaman pengguna secara signifikan. Selain itu, menurut penelitian lokal oleh Arifianto dan Prasetio dari Universitas Gadjah Mada, klasifikasi pesan spam berbasis pembelajaran mesin memiliki potensi besar dalam memitigasi risiko kejahatan siber yang kian meningkat di Indonesia [1]. Penelitian lain oleh N. Ramadhan dan D. Tjiptabudi dari Universitas Telkom juga menunjukkan bahwa metode klasifikasi spam berbasis deep learning memberikan akurasi tinggi dan mampu beradaptasi dengan pola baru pesan spam [2].

Dalam studi oleh A. Wulandari dan B. Santosa di Institut Teknologi Sepuluh November (ITS), diperoleh hasil bahwa kombinasi preprocessing dan embedding yang baik meningkatkan performa klasifikasi hingga 97% [3].

**Referensi:**

[1] D. Arifianto dan A. Prasetio, "Klasifikasi SMS Spam dengan Metode Machine Learning", *Jurnal Teknologi Informasi dan Ilmu Komputer (JTIIK)*, vol. 7, no. 3, pp. 451–458, 2020.

[2] N. Ramadhan dan D. Tjiptabudi, "Klasifikasi Email Spam Menggunakan Deep Learning", *Seminar Nasional Teknologi Informasi dan Multimedia*, Universitas Telkom, 2021.

[3] A. Wulandari dan B. Santosa, "Implementasi Word Embedding pada Klasifikasi Pesan Spam Berbahasa Indonesia", *Jurnal INFOKOM*, vol. 12, no. 2, pp. 123–130, 2022.

## Business Understanding

Untuk memahami kebutuhan bisnis dalam mendeteksi spam secara otomatis, berikut dirumuskan pernyataan masalah, tujuan, dan solusi yang diusulkan dalam proyek ini:

### Problem Statements

* Bagaimana mengklasifikasikan pesan teks (SMS/email) menjadi spam atau ham secara otomatis?
* Algoritma mana yang memberikan performa terbaik dalam hal akurasi dan keandalan klasifikasi?

### Goals

* Membangun sistem klasifikasi pesan teks yang mampu memisahkan spam dan ham secara efisien.
* Membandingkan performa model Random Forest, LSTM, dan GRU untuk menemukan pendekatan terbaik.

### Solution Statements

* Mengimplementasikan algoritma Random Forest menggunakan fitur teks yang diolah dengan TF-IDF dan mengembangkan model deep learning berbasis LSTM dan GRU dengan fitur embedding dari Word2Vec untuk memahami konteks semantik pesan.
* Menggunakan metrik evaluasi seperti akurasi, precision, recall, dan F1-score untuk membandingkan ketiga pendekatan.

## Data Understanding

Dataset yang digunakan dalam proyek ini adalah **Indonesian Email Spam Dataset** yang tersedia secara publik di Kaggle:

> [https://www.kaggle.com/datasets/gevabriel/indonesian-email-spam]()

Dataset `email_spam_indo.csv` terdiri dari 2.636 entri tanpa nilai yang hilang dan memiliki dua kolom utama:

| Nama Kolom   | Deskripsi                                                           |
| ------------ | ------------------------------------------------------------------- |
| `Kategori` | Label target klasifikasi, yaitu `spam` atau `ham` (bukan spam). |
| `Pesan`    | Teks email dalam Bahasa Indonesia yang akan dianalisis.             |

### Kondisi Data:

* **Missing Value**: Tidak ditemukan nilai kosong pada kedua kolom.
* **Data Duplikat**: Ditemukan sejumlah entri duplikat yang telah diidentifikasi sebanyak 16

### Eksplorasi Awal:

* **Contoh Data**: Beberapa sampel pesan menunjukkan variasi isi antara spam dan ham. Contoh pesan spam biasanya mengandung promosi, hadiah palsu, atau tautan mencurigakan.
* **Distribusi Kategori**: Visualisasi menunjukkan bahwa data relatif seimbang antara `spam` dan `ham`
* **Distribusi Panjang Pesan**: Pesan spam cenderung memiliki panjang tertentu yang khas dibandingkan pesan ham, dan dapat divisualisasikan dengan histogram berdasarkan panjang karakter.

Analisis ini membantu dalam memahami pola dan struktur dari data, yang penting untuk membangun model klasifikasi yang efektif.

## Data Preparation

Tahap ini bertujuan untuk membersihkan, menormalkan, dan mempersiapkan data agar siap digunakan dalam proses pelatihan model klasifikasi.

### Penghapusan Duplikat

Sebanyak 16 entri terduplikasi ditemukan dalam dataset. Seluruh data duplikat ini dihapus untuk menghindari bias dalam pelatihan model dan menjaga validitas evaluasi.

### Pembersihan dan Normalisasi Teks

Langkah-langkah preprocessing teks yang dilakukan:

1. **Pembersihan Teks**:
   * Menghapus karakter khusus seperti mention (`@`, hashtag (`#`), dan tanda baca.
   * Menghapus baris baru dan spasi berlebih.
2. **Case Folding**:
   * Mengubah seluruh teks menjadi huruf kecil.
3. **Normalisasi Kata Gaul (Slang Words)**:
   * Mengganti kata tidak baku seperti "grtis" menjadi "gratis", "km" menjadi "kamu", dan sebagainya berdasarkan kamus slang.
4. **Tokenisasi**:
   * Memecah kalimat menjadi kata-kata (token).
5. **Stemming**(tidak diaktifkan untuk model deep learning):
   * Kata-kata diubah ke bentuk dasar menggunakan stemmer Bahasa Indonesia dari Sastrawi.
6. **Rekonstruksi Kalimat**:
   * Token yang telah dibersihkan digabung kembali menjadi string teks yang digunakan dalam analisis selanjutnya.

### Visualisasi WordCloud

Untuk memahami kata-kata yang paling sering muncul, dibuat visualisasi WordCloud dari pesan bertipe spam dan ham. WordCloud membantu dalam identifikasi visual terhadap pola kata umum pada masing-masing kategori.

### Encoding Label

Label kategori (`spam` dan `ham`) dikonversi ke bentuk numerik menggunakan LabelEncoder:

* `spam` → 1
* `ham`  → 0

### Pembagian Dataset

Data dibagi menjadi data latih dan data uji dengan rasio 80:20 menggunakan `train_test_split` dari Scikit-learn. Ini bertujuan agar performa model dapat dievaluasi secara objektif terhadap data yang tidak pernah dilihat sebelumnya.

## Modeling

Bagian ini menjelaskan secara teknis pendekatan modeling yang digunakan untuk memecahkan masalah klasifikasi spam vs ham. Penjelasan harus mencakup arsitektur model, teknik representasi fitur, parameter pelatihan, serta kelebihan/kekurangan masing-masing metode.

### Skema 1: Random Forest dengan TF-IDF

**Fitur Input** :

* TF-IDF (Term Frequency - Inverse Document Frequency) digunakan untuk mengubah teks menjadi vektor numerik.
* Parameter utama: `max_features='5000'`, `n_estimators=100`.

**Alasan Pemilihan** :

* Random Forest merupakan algoritma machine learning klasik yang kuat terhadap overfitting dan cocok sebagai baseline karena tidak memerlukan banyak penyesuaian terhadap data teks.

**Kelebihan** :

* Cepat dalam pelatihan dan prediksi.
* Mudah ditafsirkan.

**Kekurangan** :

* Tidak mempertimbangkan urutan atau konteks kata.

**Hasil :**

| Random Forest    | Nilai                |
| ---------------- | -------------------- |
| Akurasi          | 0.981                |
| Precision        | 0.985                |
| Recall           | 0.98                 |
| F1-Score         | 0.98                 |
| Confusion Matrix | [[243, 4], [6, 271]] |

### 2. Deep Learning: LSTM

**Fitur Input** :

* Menggunakan Word2Vec pretrained model untuk representasi kata (embedding).
* Padding diterapkan untuk menyamakan panjang input.

**Arsitektur Model** :

* Embedding Layer (menggunakan pretrained Word2Vec)
* Biderectional LSTM Layer (32 units)
* Dropout Layer (0.2)
* Dense Output Layer dengan aktivasi sigmoid

**Parameter Pelatihan** :

* Optimizer: Adam
* Loss: Binary Crossentropy
* Epochs: 40
* Batch size: 16

**Kelebihan** :

* Memahami konteks dan urutan kata.
* Efektif dalam memproses data teks sekuensial.

**Kekurangan** :

* Lebih lambat dalam pelatihan.
* Rentan terhadap overfitting tanpa regularisasi.

**Hasil** :

| LSTM             | Nilai                  |
| ---------------- | ---------------------- |
| Akurasi          | 0.920                  |
| Precision        | 0.930                  |
| Recall           | 0.930                  |
| F1-Score         | 0.935                  |
| Confusion Matrix | [[228, 19], [17, 260]] |

### 3. Deep Learning: GRU

 **Fitur Input & Arsitektur** :

* Hampir identik dengan model LSTM, namun menggunakan GRU layer alih-alih LSTM.
* GRU (64 units), Dropout (0.3), Dense layer.

 **Kelebihan** :

* Lebih ringan dan cepat dibanding LSTM.
* Performa serupa dengan parameter yang lebih sedikit.

**Kekurangan :**

* Kurang fleksibel dalam menangani dependensi jangka panjang.
* Mungkin underfit pada masalah yang sangat kompleks.
* Lebih sensitif terhadap overfitting.

**Hasil** :

| GRU              | Nilai                  |
| ---------------- | ---------------------- |
| Akurasi          | 0.95                   |
| Precision        | 0.95                   |
| Recall           | 0.95                   |
| F1-Score         | 0.95                   |
| Confusion Matrix | [[235, 12], [15, 262]] |

### **Perbandingan Singkat** :

| Model         | Input Features | Akurasi | Kecepatan Training | Kemampuan Memahami Konteks |
| ------------- | -------------- | ------- | ------------------ | -------------------------- |
| Random Forest | TF-IDF         | Medium  | Cepat              | Rendah                     |
| LSTM          | Word2Vec       | Tinggi  | Sedang             | Tinggi                     |
| GRU           | Word2Vec       | Tinggi  | Cepat              | Tinggi                     |

## Evaluation

Pada proyek klasifikasi ini, kami menggunakan beberapa metrik evaluasi untuk menilai performa model, yaitu  **akurasi, precision, recall, dan F1-score** . Metrik-metrik ini dipilih karena sesuai dengan konteks klasifikasi biner (spam vs ham) yang kami hadapi, di mana penting untuk mengukur tidak hanya seberapa tepat model secara keseluruhan, tetapi juga bagaimana model menangani kedua kelas secara spesifik.

### Penjelasan Metrik

Akurasi adalah rasio jumlah prediksi yang benar terhadap total data yang diprediksi. Formula:

\[
\text{Akurasi} = \frac{TP + TN}{TP + TN + FP + FN}
\]

Di mana:

- **True Positive (TP)**: Pesan spam yang berhasil dikenali sebagai spam.
- **True Negative (TN)**: Pesan ham yang berhasil dikenali sebagai ham.
- **False Positive (FP)**: Pesan ham yang keliru diklasifikasikan sebagai spam (false alarm).
- **False Negative (FN)**: Pesan spam yang keliru diklasifikasikan sebagai ham (terlewatkan).

Akurasi mengukur performa keseluruhan model, tetapi bisa kurang informatif bila data tidak seimbang.

---

Precision mengukur proporsi prediksi positif yang benar. Precision penting untuk meminimalisir False Positives. Formula:

\[
\text{Precision} = \frac{TP}{TP + FP}
\]

---

Recall mengukur proporsi data positif yang berhasil dideteksi oleh model. Recall penting untuk meminimalisir False Negatives. Formula:

\[
\text{Recall} = \frac{TP}{TP + FN}
\]

---

F1-Score adalah harmonic mean dari precision dan recall, memberikan keseimbangan antara keduanya. Formula:

\[
F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
\]

### Hasil Evaluasi

| Skema Model   | Akurasi | Precision (0 / 1) | Recall (0 / 1) | F1-Score (0 / 1) | Confusion Matrix       |
| ------------- | ------- | ----------------- | -------------- | ---------------- | ---------------------- |
| Random Forest | 0.981   | 0.98 / 0.99       | 0.98 / 0.98    | 0.98 / 0.98      | [[243, 4], [6, 271]]   |
| LSTM          | 0.920   | 0.93 / 0.93      | 0.92 / 0.94   | 0.93 / 0.94     | [[228, 19], [17, 260]] |
| GRU           | 0.950   | 0.94 / 0.96       | 0.95 / 0.95    | 0.95 / 0.95     | [[235, 12], [15, 262]] |

Dari hasil evaluasi model, didapatkan beberapa temuan penting:

* **Random Forest** menunjukkan performa terbaik dengan akurasi 98.1%, precision, recall, dan F1-score yang seimbang untuk kedua kelas (kelas 0 dan 1). Ini menunjukkan model mampu memprediksi kedua kelas dengan sangat baik dan stabil, dengan jumlah kesalahan (False Positives dan False Negatives) yang sangat sedikit.
* **GRU** memiliki akurasi 95%, dengan precision dan recall yang juga cukup tinggi dan seimbang. Model ini masih dapat diandalkan, namun terdapat sedikit peningkatan kesalahan dibanding Random Forest, khususnya pada False Positives.
* **LSTM** memberikan performa paling rendah dengan akurasi 92%. Precision kelas 0 lebih rendah dan False Negatives cukup tinggi, menunjukkan model ini kurang optimal untuk dataset ini.

Secara keseluruhan, meskipun LSTM dan GRU merupakan model deep learning yang sering digunakan untuk data teks, pada kasus ini **Random Forest**, sebagai model tradisional, menunjukkan performa yang lebih baik dan lebih stabil. Hal ini bisa disebabkan oleh ukuran dataset dan karakteristik data yang lebih cocok dengan metode ensemble.

### Kesimpulan

Metrik evaluasi yang digunakan telah membantu dalam menentukan model terbaik untuk klasifikasi pesan spam vs ham pada proyek ini. **Random Forest** menjadi model unggulan berdasarkan metrik akurasi, precision, recall, dan F1-score yang superior serta keseimbangan performa di kedua kelas. **GRU** bisa menjadi alternatif model deep learning dengan performa yang cukup baik, sementara LSTM bisa menjadi pilihan terakhir.
