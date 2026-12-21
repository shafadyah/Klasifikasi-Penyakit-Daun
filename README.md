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

## Struktur folder

```
app.py                              aplikasi Streamlit
requirements.txt
mangga_mobilenetv2_final.keras      model mangga
nama_kelas.json
model_<pohon>.keras                 model pohon lain
kelas_<pohon>.json
metrik_<pohon>.json                 opsional: akurasi, F1, jumlah foto, sumber data
info_<pohon>.json                   opsional: keterangan penyakit
```

Aplikasi mendeteksi pohon dari berkas di folder. Untuk menambah pohon baru, letakkan `model_<pohon>.keras` dan `kelas_<pohon>.json` di folder yang sama dengan `app.py`.

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`. Pemuatan pertama dapat memakan waktu satu menit karena TensorFlow dan model dimuat.

## Melatih model

Gunakan notebook Colab `Latih_Model_Per_Pohon_MobileNetV2.ipynb`. Ubah `POHON`, `ZIP_DI_DRIVE`, `NAMA_DATASET`, dan `FOLDER_SIMPAN`, lalu jalankan semua sel. Hasilnya `model_<pohon>.keras`, `kelas_<pohon>.json`, dan `metrik_<pohon>.json`. Dataset disusun sebagai satu folder per kelas.

## Keterbatasan

- Hanya mengenali kondisi yang ada di data latih.
- Model sensitif terhadap latar dan cahaya foto. Gunakan foto satu daun, dekat, dan terang.
- Foto lapangan belum diverifikasi dengan label ahli.
- Tingkat keparahan adalah penilaian umum untuk membantu membaca hasil, bukan standar baku.
- Sawo, salak, dan kelengkeng belum tersedia.

## Sumber data

Dataset tidak disertakan di repositori. Periksa lisensi tiap dataset sebelum memakainya ulang.

- MangoLeafBD (Mendeley Data)
- Avocado Leaves, AvoCare (Roboflow Universe, CC BY 4.0)
- SoursopBD (Mendeley Data, DOI 10.17632/hjrhrt5hs8)
- Deteksi penyakit pada daun sirsak (Roboflow Universe, CC BY 4.0)

## Teknologi

Python, TensorFlow/Keras, MobileNetV2, Streamlit, Google Colab.
