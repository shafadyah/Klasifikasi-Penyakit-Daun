# MangoCare (multi-pohon)

## Menjalankan
```
C:\mg\Scripts\python.exe -m streamlit run app.py
```
(di komputer lain: buat `.venv`, `pip install -r requirements.txt`, lalu `.venv\Scripts\python.exe -m streamlit run app.py`)

## File yang dibutuhkan di folder ini
| Pohon | File model | File kelas | Opsional |
|---|---|---|---|
| Mangga | `mangga_mobilenetv2_final.keras` | `nama_kelas.json` | `confusion_matrix.png`, `kurva_latihan.png` |
| Pohon lain (contoh sirsak) | `model_sirsak.keras` | `kelas_sirsak.json` | `metrik_sirsak.json`, `info_sirsak.json` |

Setiap pohon yang file model dan kelasnya lengkap otomatis muncul di pilihan pohon. Menambah pohon = menaruh file-nya, tanpa mengubah kode.

## Melatih pohon baru
Pakai notebook `Latih_Model_Per_Pohon_MobileNetV2.ipynb` di Google Colab (ubah `POHON`, lokasi zip, lalu jalankan semua sel). Hasilnya tiga file: `model_<pohon>.keras`, `kelas_<pohon>.json`, `metrik_<pohon>.json`. Taruh ketiganya di folder ini.

## Keterangan penyakit untuk pohon baru
Tanpa `info_<pohon>.json`, aplikasi memakai keterangan netral ("keterangan belum tersedia"). Untuk melengkapinya, buat berkas JSON berisi nama kondisi (persis seperti di `kelas_<pohon>.json`) dan isian yang ingin diganti:
```json
{
  "Die Back": {
    "indo": "Mati pucuk",
    "tingkat": 5,
    "ringkas": "Ringkasan satu kalimat.",
    "arti": "Penjelasan singkat penyakit.",
    "ciri": ["Ciri 1", "Ciri 2"],
    "saran": ["Saran 1", "Saran 2"],
    "mirip": "Kondisi lain yang tampak mirip.",
    "sumber": "Nama sumber rujukan"
  }
}
```
`tingkat` (0 sampai 7) bersifat opsional; bila ada, kartu hasil menampilkan skala hijau sampai hitam. Semua isian lain juga opsional.

## Catatan
- Batas keyakinan 75% dan selisih 20 poin dipakai sama untuk semua pohon. Ini hanya mengatur kapan aplikasi mau menjawab, bukan memperbaiki model.
- Model tiap pohon dilatih dari dataset publik yang difoto di luar kampus. Hasil pada foto lapangan perlu diuji dan dicatat sebagai keterbatasan.
- Skala keparahan mangga adalah penilaian umum, bukan resmi.
