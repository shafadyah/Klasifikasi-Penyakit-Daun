# Klasifikasi Penyakit Daun

Proyek klasifikasi penyakit pada daun **mangga**, **sirsak**, dan **alpukat** menggunakan deep learning, lengkap dengan dashboard interaktif berbasis Streamlit.

## Isi Repository

```
Klasifikasi-Penyakit-Daun/
├── dashboard full/          # Aplikasi dashboard Streamlit
│   ├── app.py               # Program utama dashboard
│   ├── .streamlit/          # Pengaturan tema (config.toml)
│   ├── confusion_matrix_*.png   # Hasil evaluasi model (alpukat, sirsak)
│   ├── kurva_latihan_*.png      # Kurva akurasi/loss saat pelatihan
│   ├── kelas_*.json         # Daftar kelas penyakit per tanaman
│   └── info_*.json          # Informasi penyakit per tanaman
├── dataset/                 # Contoh dataset (lihat bagian Dataset)
├── kode program training/   # Notebook (.ipynb) untuk melatih model
└── README.md
```

## Penjelasan Folder

| Folder | Fungsi |
|---|---|
| `dashboard full` | Dashboard Streamlit untuk mengunggah foto daun dan melihat hasil klasifikasi serta informasi penyakitnya. Berisi juga grafik evaluasi model. |
| `dataset` | Contoh data gambar daun yang dipakai dalam proyek. |
| `kode program training` | Notebook Jupyter untuk pelatihan model per jenis tanaman (alpukat, sirsak). |

## Dataset

- **Mangga:** menggunakan dataset publik **MangoLeafBD**. Hak cipta dan lisensi mengikuti pemilik dataset aslinya.
- **Alpukat dan sirsak:** dikumpulkan sendiri dan dari sumber terbuka.
- File zip dataset lengkap **tidak diunggah ke GitHub** karena ukurannya besar. Dataset lengkap tersedia di Google Drive:
  [Folder Dataset (Google Drive)](https://drive.google.com/drive/folders/14MTewFvpNQkeyRxQEJ5j5argPS_5S6o4)

## Arsitektur Sistem

Alur kerja keseluruhan sistem, dari pengumpulan data sampai hasil tampil di dashboard:

```mermaid
flowchart LR
    A[Dataset gambar daun<br/>mangga, sirsak, alpukat] --> B[Pra-pemrosesan<br/>resize, normalisasi, augmentasi]
    B --> C[Pelatihan model<br/>notebook .ipynb]
    C --> D[Evaluasi<br/>confusion matrix + kurva latihan]
    C --> E[Model terlatih]
    E --> F[Dashboard Streamlit<br/>app.py]
    G[Pengguna unggah foto daun] --> F
    F --> H[Prediksi kelas penyakit]
    H --> I[Informasi penyakit<br/>kelas_*.json, info_*.json]
```

### Komponen

| Komponen | Peran |
|---|---|
| Dataset | Gambar daun per kelas penyakit untuk setiap jenis tanaman. |
| Pra-pemrosesan | Mengubah ukuran dan menormalkan gambar agar sesuai dengan masukan model. |
| Pelatihan | Dijalankan di notebook pada folder `kode program training`. |
| Evaluasi | Menghasilkan `confusion_matrix_*.png` dan `kurva_latihan_*.png`. |
| Dashboard | `app.py` memuat model, menerima foto dari pengguna, lalu menampilkan hasil prediksi. |
| Data pendukung | `kelas_*.json` berisi nama kelas, `info_*.json` berisi keterangan penyakit. |

## Arsitektur Model

| Item | Keterangan |
|---|---|
| Jenis model | (isi: contoh CNN, MobileNetV2, ResNet, dll.) |
| Ukuran masukan | (isi: contoh 224 x 224 x 3) |
| Lapisan utama | (isi) |
| Fungsi aktivasi keluaran | Softmax (klasifikasi beberapa kelas) |
| Optimizer / loss | (isi: contoh Adam / categorical crossentropy) |
| Epoch / batch size | (isi) |
| Model terpisah per tanaman | Alpukat dan sirsak dilatih di notebook masing-masing |

## Cara Menjalankan Dashboard

1. Pastikan Python 3.9 atau lebih baru sudah terpasang.
2. Clone repository ini:
   ```bash
   git clone https://github.com/shafadyah/Klasifikasi-Penyakit-Daun.git
   cd "Klasifikasi-Penyakit-Daun/dashboard full"
   ```
3. Pasang library yang dibutuhkan (sesuaikan dengan isi `app.py`):
   ```bash
   pip install streamlit tensorflow pillow numpy
   ```
4. Jalankan dashboard:
   ```bash
   streamlit run app.py
   ```

## Cara Melatih Ulang Model

1. Unduh dataset dari tautan Google Drive di atas dan ekstrak.
2. Buka notebook di folder `kode program training` dengan Jupyter Notebook atau Google Colab.
3. Sesuaikan lokasi folder dataset di dalam notebook, lalu jalankan semua sel.

## Catatan

- File model berukuran besar (misalnya `.h5`) tidak disertakan di repository ini.
- Hasil klasifikasi bersifat alat bantu dan bukan pengganti diagnosis ahli pertanian.

## Penulis

Shafa Dyah Ayu Zahra
