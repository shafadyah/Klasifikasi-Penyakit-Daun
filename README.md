# CekDaun

Aplikasi web untuk memeriksa kesehatan daun pohon buah dari foto. Saat ini mendukung **mangga**, **alpukat**, dan **sirsak**. Setiap pohon memiliki model sendiri berbasis **MobileNetV2** (transfer learning).

> Hasil aplikasi berupa **dugaan awal**, bukan diagnosis resmi. Keputusan akhir tetap pada penyuluh pertanian.

## Latar belakang

Pohon buah sering diperbanyak dengan okulasi, sambung pucuk, atau stek, yang memakai bahan dari pohon induk. Pohon induk yang sakit dapat menularkan penyakit ke bibit. CekDaun membantu menyaring kesehatan daun dari foto sebagai langkah awal memilih pohon induk dan bibit yang sehat. Aplikasi ini tidak memperbanyak pohon.

## Fitur

- Pilih jenis pohon, lalu unggah foto daun atau ambil dengan kamera.
- Hasil berupa kondisi daun, persentase keyakinan, tingkat keparahan, dan saran awal.
- Jika keyakinan di bawah 75%, aplikasi menjawab "tidak dapat memastikan".
- Kamus penyakit dan ringkasan sesi, yang dapat diunduh sebagai ZIP.

## Model dan hasil

| Pohon | Jumlah kelas | Akurasi uji | Dataset |
|---|---|---|---|
| Mangga | 8 | 98,3% | MangoLeafBD |
| Alpukat | 4 | 82,9% | Avocado Leaves (Roboflow, AvoCare) |
| Sirsak | 7 | 99,3% | SoursopBD dan dataset sirsak Indonesia (Roboflow) |

**Catatan:** angka di atas berasal dari data uji dataset publik. Foto yang mirip ikut masuk ke data latih dan uji, jadi ketepatan pada foto lapangan bisa lebih rendah dan belum diverifikasi dengan label ahli.

## Arsitektur

### Alur sistem

```mermaid
flowchart LR
    A["Dataset publik<br/>mangga, alpukat, sirsak"] --> B["Pelatihan di Google Colab<br/>MobileNetV2, satu model per pohon"]
    B --> C["Berkas model<br/>model_pohon.keras<br/>kelas_pohon.json<br/>metrik_pohon.json"]
    C --> D["Aplikasi web Streamlit<br/>CekDaun"]
    E["Pengguna<br/>pilih pohon, unggah foto daun"] --> D
    D --> F["Hasil<br/>kondisi, keyakinan,<br/>tingkat, saran"]
```

### Arsitektur aplikasi

```mermaid
flowchart TD
    U["Foto daun"] --> P["Pilih pohon"]
    P --> M{"Model pohon<br/>tersedia di folder?"}
    M -- "ya" --> R["Rapikan foto<br/>ubah ukuran 224 x 224"]
    M -- "tidak" --> X["Pohon tidak muncul<br/>di pilihan"]
    R --> N["Model MobileNetV2<br/>pohon terpilih"]
    N --> K{"Keyakinan<br/>75% atau lebih?"}
    K -- "ya" --> H["Tampilkan kondisi,<br/>tingkat, dan saran"]
    K -- "tidak" --> T["Tampilkan<br/>tidak dapat memastikan"]
```

### Arsitektur model

```mermaid
flowchart TD
    I["Input foto<br/>224 x 224 x 3"] --> A1["Augmentasi acak<br/>flip, rotasi, zoom, kontras, kecerahan<br/>hanya saat latihan"]
    A1 --> A2["Preprocess MobileNetV2"]
    A2 --> A3["MobileNetV2<br/>bobot ImageNet, dibekukan<br/>keluaran 1.280 fitur"]
    A3 --> A4["Global average pooling"]
    A4 --> A5["Dropout 0,3"]
    A5 --> A6["Dense + softmax<br/>satu probabilitas per kelas"]
    A6 --> O["Kelas dengan probabilitas tertinggi"]

    style A3 fill:#2E7D32,color:#ffffff
    style A6 fill:#FFF1E0,stroke:#B45309
```

Hanya lapisan **Dense + softmax** yang dilatih (kotak oranye). Bagian MobileNetV2 dibekukan (kotak hijau). Pelatihan memakai Adam dengan learning rate 0,001, bobot kelas seimbang, dan early stopping. Pembagian data 70% latih, 15% validasi, 15% uji, dibagi per kelas.

## Struktur repositori

```
Klasifikasi-Penyakit-Daun/
├── README.md
├── dashboard full/                           aplikasi web (Streamlit)
│   ├── app.py
│   ├── requirements.txt
│   ├── mangga_mobilenetv2_final.keras        model mangga
│   ├── nama_kelas.json
│   ├── model_alpukat.keras                   model alpukat
│   ├── kelas_alpukat.json
│   ├── model_sirsak.keras                    model sirsak
│   ├── kelas_sirsak.json
│   ├── metrik_<pohon>.json                   opsional: akurasi, F1, sumber data
│   └── info_<pohon>.json                     opsional: keterangan penyakit
├── kode program training/                    notebook pelatihan (Google Colab)
└── dataset/                                  data yang dipakai untuk pelatihan
```

Aplikasi mendeteksi pohon dari berkas di folder `dashboard full`. Pohon yang berkas modelnya tidak ada tidak akan muncul di pilihan. Untuk menambah pohon baru, letakkan `model_<pohon>.keras` dan `kelas_<pohon>.json` di folder yang sama dengan `app.py`.

> Nama folder `dashboard full` dan `kode program training` memakai spasi, jadi di terminal tulis dengan tanda kutip, misalnya `cd "dashboard full"`.

## Cara menjalankan aplikasi dari GitHub

Langkah di bawah ditulis untuk **Windows** dengan **Visual Studio Code**. Di macOS atau Linux, bedanya hanya pada perintah mengaktifkan lingkungan virtual (lihat langkah 4).

### Yang dibutuhkan

- Python 3.10 sampai 3.12 (diuji dengan 3.11). Pastikan Python tercantum di PATH.
- Git, atau cukup unduh repositori sebagai ZIP.
- Ruang disk sekitar 1 GB untuk TensorFlow, dan koneksi internet saat memasang paket.

### Langkah-langkah

**1. Unduh repositori**

```bash
git clone https://github.com/shafadyah/Klasifikasi-Penyakit-Daun.git
cd Klasifikasi-Penyakit-Daun
```

Atau klik **Code → Download ZIP** di halaman GitHub, lalu ekstrak.

**2. Buka folder aplikasi di VS Code**

Pilih **File → Open Folder**, lalu buka folder `dashboard full` (yang berisi `app.py`). Buka terminal lewat **Terminal → New Terminal**. Pastikan ujung baris terminal berakhir dengan `...\dashboard full>`. Jika belum, pindah folder dari folder utama repositori:

```bash
cd "dashboard full"
```

**3. Buat lingkungan virtual (cukup sekali)**

```bash
python -m venv .venv
```

**4. Aktifkan lingkungan virtual**

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Jika muncul pesan bahwa skrip dinonaktifkan, jalankan sekali `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, lalu ulangi. Atau pakai Command Prompt: `.venv\Scripts\activate.bat`.

macOS atau Linux:

```bash
source .venv/bin/activate
```

Setelah aktif, awal baris terminal menampilkan `(.venv)`.

**5. Pasang paket (cukup sekali)**

```bash
pip install -r requirements.txt
```

Pemasangan TensorFlow dapat memakan waktu beberapa menit.

**6. Jalankan aplikasi**

```bash
python -m streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`. Jika tidak, ketik alamat itu sendiri. Pemuatan pertama dapat memakan waktu sekitar satu menit karena TensorFlow dan model dimuat. Selama itu halaman tampak kosong, dan itu normal.

**7. Menghentikan aplikasi**

Klik terminal, lalu tekan `Ctrl + C`. Atau tutup terminal dengan **Kill Terminal**.

### Pemakaian berikutnya

Cukup buka terminal di folder aplikasi, aktifkan lingkungan virtual (langkah 4), lalu jalankan langkah 6.

### Cara memakai aplikasi

1. Pilih jenis pohon di bagian atas halaman.
2. Unggah satu atau beberapa foto daun, atau ambil dengan kamera.
3. Baca hasilnya: kondisi daun, persentase keyakinan, tingkat keparahan, dan saran.
4. Buka tab **Ringkasan sesi** untuk melihat semua foto yang diperiksa dan mengunduhnya sebagai ZIP.

Untuk hasil terbaik, foto **satu daun**, dari dekat, dengan cahaya cukup dan latar polos.

### Masalah yang sering muncul

| Pesan atau gejala | Penyebab dan solusi |
|---|---|
| `No module named streamlit` | Lingkungan virtual belum aktif, atau paket belum dipasang. Ulangi langkah 4 dan 5. Jangan memakai tombol ▶ (Run) di VS Code, karena memakai Python lain. |
| `File does not exist: app.py` | Terminal belum berada di folder aplikasi. Jalankan `cd "dashboard full"` dari folder utama repositori. |
| Pilihan **Mangga** tidak muncul | `mangga_mobilenetv2_final.keras` dan `nama_kelas.json` tidak ada di folder yang sama dengan `app.py`. Aplikasi menampilkan peringatan kuning. |
| Halaman kosong beberapa saat | Normal. TensorFlow dan model sedang dimuat. Tunggu sekitar satu menit, lalu muat ulang dengan F5. |
| Pemasangan TensorFlow gagal | Cek versi Python (harus 3.10 sampai 3.12) dengan `python --version`, lalu buat ulang lingkungan virtual. |
| Port 8501 sudah dipakai | Jalankan dengan port lain: `python -m streamlit run app.py --server.port 8502`. |

## Melatih model

Gunakan notebook Colab di folder `kode program training` (`Latih_Model_Per_Pohon_MobileNetV2.ipynb`). Ubah `POHON`, `ZIP_DI_DRIVE`, `NAMA_DATASET`, dan `FOLDER_SIMPAN`, lalu jalankan semua sel. Hasilnya `model_<pohon>.keras`, `kelas_<pohon>.json`, dan `metrik_<pohon>.json`. Dataset disusun sebagai satu folder per kelas.

## Keterbatasan

- Hanya mengenali kondisi yang ada di data latih.
- Model sensitif terhadap latar dan cahaya foto. Gunakan foto satu daun, dekat, dan terang.
- Foto lapangan belum diverifikasi dengan label ahli.
- Tingkat keparahan adalah penilaian umum untuk membantu membaca hasil, bukan standar baku.
- Sawo, salak, dan kelengkeng belum tersedia.

## Sumber data

Data pelatihan ada di folder `dataset`. Hak cipta dan lisensi tetap milik pembuat dataset aslinya, jadi periksa lisensi masing-masing sebelum memakainya ulang.

- MangoLeafBD (Mendeley Data)
- Avocado Leaves, AvoCare (Roboflow Universe, CC BY 4.0)
- SoursopBD (Mendeley Data, DOI 10.17632/hjrhrt5hs8)
- Deteksi penyakit pada daun sirsak (Roboflow Universe, CC BY 4.0)

## Teknologi

Python, TensorFlow/Keras, MobileNetV2, Streamlit, Google Colab.
