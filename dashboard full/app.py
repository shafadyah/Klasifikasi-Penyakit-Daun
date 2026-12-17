"""
CekDaun - periksa kesehatan daun pohon buah dari foto (MobileNetV2, satu model per pohon)

Cara menjalankan:
  1. Taruh file ini dan file model di folder yang sama:
       mangga : mangga_mobilenetv2_final.keras + nama_kelas.json
       pohon lain : model_<pohon>.keras + kelas_<pohon>.json  (contoh: model_sirsak.keras, kelas_sirsak.json)
     Setiap pohon yang filenya lengkap otomatis muncul di pilihan pohon.
  2. pip install -r requirements.txt
  3. streamlit run app.py

Hasil adalah DUGAAN model, bukan diagnosis.
"""
import base64
import hashlib
import html
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFilter, ImageOps

FOLDER = Path(__file__).resolve().parent
UKURAN = 224
AMBANG = 75        # batas keyakinan (%). Di bawah ini, aplikasi memilih "tidak dapat memastikan"
SELISIH_MIN = 20   # selisih (poin %) minimal antara dugaan pertama dan kedua

# ------------------------------------------------------------------ skala keparahan
# 0 = sehat (hijau) ... 7 = sangat berat / mendekati mati (hitam). Urutan ini panduan umum, bukan penilaian resmi.
WARNA_TINGKAT = ["#2E7D32", "#8BC34A", "#FBC02D", "#FB8C00", "#F4511E", "#D32F2F", "#8E1B1B", "#1C1C1C"]
NAMA_TINGKAT = ["Sehat", "Ringan", "Perlu diperhatikan", "Sedang", "Cukup serius", "Serius", "Berat",
                "Sangat berat, mendekati mati"]

# nama Indonesia, tingkat, ikon, ringkasan, arti, ciri di daun, yang bisa dilakukan, mirip dengan
KELAS_MANGGA = {
    "Healthy": dict(
        indo="Sehat", tingkat=0, ikon="🌿",
        ringkas="Daun tampak segar dan tidak ada gejala penyakit.",
        arti="Tidak terlihat tanda penyakit pada daun ini. Tetap pantau pohon secara berkala.",
        ciri=["Hijau merata dan segar", "Permukaan mulus, tanpa bercak", "Tidak ada lubang atau bagian yang terpotong"],
        saran=["Lanjutkan perawatan seperti biasa", "Periksa daun lain di pohon yang sama", "Foto ulang bila nanti muncul bercak"],
        mirip="Gejala awal penyakit kadang belum terlihat dari foto."),
    "Cutting Weevil": dict(
        indo="Kumbang pemotong daun", tingkat=1, ikon="🪲",
        ringkas="Daun muda dipotong atau digigit oleh kumbang kecil.",
        arti="Kerusakan disebabkan serangga, bukan penyakit jamur atau bakteri. Biasanya ringan, tetapi daun muda yang rusak berat bisa menghambat pertumbuhan tunas.",
        ciri=["Tepi daun muda terpotong rapi atau tergulung", "Ada bekas gigitan atau lubang kecil", "Sering terjadi pada daun yang baru tumbuh"],
        saran=["Periksa dan kumpulkan daun muda yang terpotong", "Cek ranting di sekitarnya", "Tanyakan ke penyuluh pertanian bila serangan meluas"],
        mirip="Bisa tampak mirip kerusakan oleh ulat atau serangga lain."),
    "Powdery Mildew": dict(
        indo="Embun tepung", tingkat=2, ikon="🌫️",
        ringkas="Jamur yang membentuk lapisan putih seperti tepung di daun.",
        arti="Penyakit jamur yang sering muncul pada daun dan bunga muda. Bila dibiarkan, bisa membuat daun mengering dan bunga gugur.",
        ciri=["Lapisan putih keabu-abuan seperti taburan tepung", "Sering di daun muda atau tangkai bunga", "Daun bisa melengkung atau mengering"],
        saran=["Pisahkan atau pangkas bagian yang parah", "Jaga sirkulasi udara di antara ranting", "Tanyakan ke penyuluh pertanian soal penanganan yang sesuai"],
        mirip="Bisa tampak mirip debu atau kotoran putih di permukaan daun."),
    "Sooty Mould": dict(
        indo="Jelaga", tingkat=3, ikon="🌑",
        ringkas="Lapisan hitam seperti beledu menutupi permukaan daun.",
        arti="Cendawan (jamur) jelaga tumbuh dari cairan manis yang dihasilkan serangga, lalu membuat daun tampak hitam. Daun yang tertutup jamur jadi kurang mendapat cahaya. Penyebab utamanya adalah serangga penghasil cairan manis di pohon.",
        ciri=["Daun berwarna hitam seperti beledu", "Warna hitam berasal dari jamur yang hidup di cairan manis", "Sering ada serangga kecil atau cairan lengket di sekitarnya"],
        saran=["Berantas serangga penghasil cairan manis, karena itu pemicu jamur", "Gunakan pengendali serangga sesuai anjuran penyuluh atau petunjuk pada label", "Bersihkan daun yang tertutup bila memungkinkan"],
        mirip="Bisa tampak mirip bercak gelap penyakit lain, atau daun yang kotor."),
    "Gall Midge": dict(
        indo="Lalat puru", tingkat=4, ikon="🦟",
        ringkas="Serangga kecil membuat bintil atau benjolan pada daun.",
        arti="Larva serangga hidup di dalam jaringan daun dan membentuk benjolan kecil. Daun yang terserang jadi cacat dan fotosintesisnya terganggu.",
        ciri=["Benjolan atau bintil kecil di permukaan daun", "Bintik cokelat atau hitam di sekitar benjolan", "Bentuk daun jadi tidak rata"],
        saran=["Pangkas dan musnahkan daun yang banyak bintilnya", "Pantau daun muda yang baru tumbuh", "Konsultasikan ke penyuluh pertanian"],
        mirip="Bisa tampak mirip bercak jamur bila benjolannya kecil."),
    "Anthracnose": dict(
        indo="Antraknosa", tingkat=5, ikon="🍂",
        ringkas="Penyakit jamur yang membuat bercak cokelat tua sampai hitam di daun, bunga, dan buah.",
        arti="Disebabkan jamur Colletotrichum gloeosporioides. Menyerang ranting, daun, bunga, dan buah, terutama saat berbunga dan berbuah. Bila bunga terserang, bunga rontok dan panen bisa gagal. Serangan makin parah di cuaca terlalu lembab, banyak awan, hujan saat berbunga, dan embun banyak di malam hari.",
        ciri=["Bercak cokelat tua pada bagian yang terserang", "Bintik hitam pada tunas muda, daun, malai bunga, dan buah", "Daun dan bunga yang terserang mengering lalu gugur"],
        saran=["Potong dan musnahkan bagian tanaman yang terserang", "Bersihkan dan musnahkan daun kering dan buah yang gugur di sekitar pohon", "Atur jarak tanam dan pangkas agar tidak terlalu rapat, supaya tidak lembab", "Bila gejala awal terlihat, tanyakan ke penyuluh soal fungisida yang sesuai"],
        mirip="Bisa tampak mirip penyakit bakteri karena sama-sama berbentuk bercak gelap."),
    "Bacterial Canker": dict(
        indo="Kanker bakteri", tingkat=6, ikon="🦠",
        ringkas="Penyakit bakteri yang membuat bercak basah, bersudut, dan gelap.",
        arti="Penyakit bakteri yang menyebar lewat percikan hujan dan alat pertanian. Bisa menyerang daun, ranting, dan buah, serta sulit dikendalikan bila sudah meluas.",
        ciri=["Bercak bersudut yang tampak basah dan berwarna gelap", "Sering ada lingkaran kuning di sekeliling bercak", "Bercak bisa pecah dan mengeluarkan cairan"],
        saran=["Pisahkan daun dan ranting yang terkena", "Bersihkan alat potong setelah dipakai", "Segera konsultasikan ke penyuluh pertanian"],
        mirip="Bisa tampak mirip antraknosa atau bercak biasa karena penuaan daun."),
    "Die Back": dict(
        indo="Mati pucuk", tingkat=7, ikon="🥀",
        ringkas="Penyakit jamur yang membuat bunga layu, buah busuk, dan daun berbintik hitam serta menggulung.",
        arti="Dikenal juga sebagai penyakit Gleosporium (jamur Gloeosporium mangiferae). Merusak bunga, buah, dan daun sehingga hasil panen terganggu. Dalam aplikasi ini ditempatkan sebagai kondisi paling berat.",
        ciri=["Bunga layu", "Buah busuk", "Daun berbintik-bintik hitam dan menggulung"],
        saran=["Pangkas bagian tanaman yang terserang", "Musnahkan hasil pangkasan, jangan ditumpuk di kebun", "Tanyakan ke penyuluh soal penanganan yang sesuai"],
        mirip="Bisa tampak mirip daun yang kering karena kurang air atau terbakar sinar matahari."),
}
KELAS = KELAS_MANGGA   # kamus kondisi pohon yang sedang dipilih (diganti saat pohon dipilih)
POHON_KUNCI, POHON_NAMA, ADA_SKALA = "mangga", "mangga", True

# nama tampilan dan ikon pohon; pohon yang tidak tercantum memakai nama dari nama file
NAMA_POHON = {"mangga": ("Mangga", "🥭"), "alpukat": ("Alpukat", "🥑"), "sirsak": ("Sirsak", "🌿"),
              "sawo": ("Sawo", "🌳"), "salak": ("Salak", "🌴"), "kelengkeng": ("Kelengkeng", "🌳")}


def sehat(nama: str) -> bool:
    return bool(re.search(r"healthy|sehat", nama, re.I))


def info_umum(nama: str) -> dict:
    """Keterangan netral untuk kondisi pohon yang belum punya keterangan khusus."""
    if sehat(nama):
        d = KELAS_MANGGA["Healthy"]
        return dict(d, indo="Sehat", tingkat=0)
    return dict(
        indo="", tingkat=None, ikon="🍃",
        ringkas="Aplikasi mengenali pola kondisi ini dari foto latih, tetapi keterangannya belum ditulis.",
        arti="Aplikasi mengenali pola ini dari foto latih. Penjelasan penyakitnya belum ditulis di aplikasi, "
             "jadi tanyakan ke penyuluh pertanian untuk memastikan jenis dan penanganannya.",
        ciri=["Keterangan ciri untuk kondisi ini belum tersedia"],
        saran=["Periksa daun lain di pohon yang sama", "Foto ulang dari dekat dengan latar polos",
               "Tanyakan ke penyuluh pertanian"],
        mirip="Hasil bisa tertukar dengan kondisi lain yang gejalanya mirip.")


def susun_kelas(kunci: str, daftar: list) -> dict:
    """Kamus kondisi untuk satu pohon. Mangga memakai keterangan lengkap; pohon lain memakai keterangan netral,
    dan bisa dilengkapi lewat berkas info_<pohon>.json (nama kondisi -> indo, tingkat 0-7, ringkas, arti, ciri, saran, mirip)."""
    if kunci == "mangga":
        return KELAS_MANGGA
    tambahan = {}
    p = FOLDER / f"info_{kunci}.json"
    if p.exists():
        try:
            tambahan = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            tambahan = {}
    return {k: {**info_umum(k), **tambahan.get(k, {})} for k in daftar}


BUKAN_PENYAKIT = {"Healthy"}

# kondisi yang keterangannya sudah disesuaikan dengan artikel "7 Jenis Penyakit Mangga dan Cara Pengendalian
# Penyakit Tanaman Mangga". Kondisi lain masih keterangan umum.
DARI_ARTIKEL = {"Anthracnose", "Sooty Mould", "Die Back"}

# penyakit mangga lain dari artikel yang TIDAK dikenali model (tidak ada di data latih)
PENYAKIT_LAIN = [
    ("Diplodia (penyakit kulit batang)", "Menyerang batang dan ranting, biasanya diawali luka. Kulit batang tampak pecah-pecah dan mengeluarkan cairan cokelat kehitaman, lalu bagian di atasnya mengering dan mati."),
    ("Jamur upas", "Ranting atau cabang terbungkus jamur berwarna putih sampai merah jambu mengkilat, dan bagian atas ranting tampak tidak sehat."),
    ("Bercak karat merah", "Disebabkan ganggang Cephaleuros. Menyerang daun, ranting, bunga, dan tunas sehingga muncul bercak merah, dan sangat memengaruhi pembuahan."),
    ("Kudis buah", "Menyerang tangkai bunga, bunga, ranting, dan daun. Bercak kuning yang berubah menjadi abu-abu; bunga rontok dan buah tidak terbentuk."),
]


def nama_lengkap(k: str) -> str:
    """Nama Inggris dengan nama Indonesia dalam kurung, contoh: Anthracnose (Antraknosa)."""
    indo = KELAS[k].get("indo")
    return f"{k} ({indo})" if indo and indo != k else k


def label_tingkat(nama: str) -> str:
    t = KELAS[nama]["tingkat"]
    if t is not None:
        return NAMA_TINGKAT[t]
    return "Sehat" if sehat(nama) else "Terindikasi penyakit"

HASIL_UJI = pd.DataFrame({   # hasil data uji (600 foto) dari notebook Colab
    "Kondisi": ["Anthracnose (Antraknosa)", "Bacterial Canker (Kanker bakteri)", "Cutting Weevil (Kumbang pemotong daun)",
                "Die Back (Mati pucuk)", "Gall Midge (Lalat puru)", "Healthy (Sehat)", "Powdery Mildew (Embun tepung)",
                "Sooty Mould (Jelaga)"],
    "Precision": [0.986, 1.000, 1.000, 1.000, 1.000, 0.974, 0.986, 0.925],
    "Recall":    [0.973, 1.000, 1.000, 1.000, 0.973, 1.000, 0.933, 0.987],
    "F1":        [0.980, 1.000, 1.000, 1.000, 0.986, 0.987, 0.959, 0.955],
})


# ------------------------------------------------------------------ warna
def campur(hex_a: str, hex_b: str, bagian_b: float) -> str:
    a = [int(hex_a[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(hex_b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x * (1 - bagian_b) + y * bagian_b):02X}" for x, y in zip(a, b))


def gaya_kelas(nama: str) -> dict:
    """Warna kartu untuk satu kelas, diturunkan dari skala hijau sampai hitam."""
    t = KELAS[nama]["tingkat"]
    if t is None:                                   # pohon tanpa skala keparahan: satu warna untuk semua penyakit
        t_warna = "#C2410C"
        return dict(warna=t_warna, bg=campur(t_warna, "#FFFFFF", 0.88), garis=campur(t_warna, "#FFFFFF", 0.55),
                    teks=campur(t_warna, "#000000", 0.55))
    w = WARNA_TINGKAT[t]
    return dict(warna=w, bg=campur(w, "#FFFFFF", 0.88), garis=campur(w, "#FFFFFF", 0.55),
                teks=campur(w, "#000000", 0.55 if t < 7 else 0.0))


GAYA_RAGU = dict(warna="#9CA3AF", bg="#F3F4F6", garis="#D1D5DB", teks="#374151")


CSS = """
<style>
.stApp {background:#F4F7F1;}
html, body, [class*="css"] {font-family:"Segoe UI","Inter",system-ui,sans-serif;}
.block-container {padding-top:3rem; max-width:1150px;}
[data-testid="stSidebar"] {background:#FFFFFF; border-right:1px solid #E3E9DE;}
[data-testid="stSidebar"] * {color:#1F2A1F;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stMarkdown p, .stMarkdown li {color:#1F2A1F;}
.hero {position:relative; overflow:hidden; display:flex; align-items:center; justify-content:space-between;
       background:linear-gradient(120deg,#14532D 0%,#2E7D32 60%,#4CAF50 100%); border-radius:22px;
       padding:16px 26px; margin-bottom:12px; box-shadow:0 6px 18px rgba(20,83,45,.18);}
.hero:after {content:""; position:absolute; right:-60px; top:-70px; width:160px; height:160px; border-radius:50%;
       background:rgba(255,255,255,.08);}
.hero-teks {max-width:680px; position:relative; z-index:1;}
.hero h1 {margin:8px 0 4px 0; font-size:1.45rem; font-weight:800; line-height:1.25; color:#fff !important; letter-spacing:-.3px; padding:0;}
.hero p {margin:0; font-size:.95rem; color:#fff !important; opacity:.95;}
.hero-cat {margin-top:6px; font-size:.8rem; color:#fff; opacity:.8;}
.hero-ikon {font-size:2.8rem; position:relative; z-index:1; opacity:.95; padding-right:10px;}
.pill {display:inline-block; padding:5px 14px; border-radius:999px; background:rgba(255,255,255,.2);
       font-size:.88rem; font-weight:700; color:#fff; letter-spacing:.02em;}
.card {background:#fff; border:1px solid #E3E9DE; border-radius:16px; padding:18px 20px;
       box-shadow:0 1px 2px rgba(20,60,30,.05); color:#1F2A1F; height:100%;}
.card h4 {margin:0 0 8px 0; font-size:1.02rem; color:#1F2A1F;}
.card p {margin:0; color:#4B5B4B; font-size:.93rem; line-height:1.55;}
.card ul {margin:0; padding-left:1.1rem; color:#4B5B4B; font-size:.93rem; line-height:1.6;}
.grid {display:grid; gap:12px; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); margin:6px 0 18px 0;}
.grid3 {display:grid; gap:14px; grid-template-columns:repeat(3,1fr); margin:14px 0;}
.langkah {display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin:14px 0 6px 0;}
.langkah .card {display:flex; flex-direction:column; align-items:center; text-align:center; padding:22px 18px;}
.langkah .ikon {width:56px; height:56px; border-radius:16px; background:#E8F5E9; display:flex;
       align-items:center; justify-content:center; font-size:1.7rem; margin-bottom:12px;}
.langkah .urut {font-size:.75rem; font-weight:800; color:#2E7D32; letter-spacing:.08em; margin-bottom:4px;}
@media (max-width:800px) {.langkah, .grid3 {grid-template-columns:1fr;} .hero-ikon {display:none;} .hero h1 {font-size:1.5rem;}}
[data-testid="stFileUploader"] > label p {font-size:1.1rem; font-weight:700; color:#14532D;}
[data-testid="stFileUploaderDropzone"] {background:#FFFFFF; border:2.5px dashed #2E7D32; border-radius:20px;
       padding:34px 24px; box-shadow:0 4px 14px rgba(46,125,50,.10);}
[data-testid="stFileUploaderDropzone"]:hover {background:#F1F8F2;}
.result {border-radius:18px; padding:22px 24px; border:1px solid;}
.result .tag {font-size:.76rem; font-weight:800; letter-spacing:.07em; text-transform:uppercase;}
.result .baris {display:flex; align-items:center; gap:14px; margin:6px 0 2px 0;}
.result .ikon {font-size:2.6rem; line-height:1;}
.result .nama {font-size:1.85rem; font-weight:800; line-height:1.2;}
.result .sub {font-size:.95rem; opacity:.85; margin:2px 0 12px 0;}
.result .ket {font-size:.97rem; line-height:1.55; margin-top:14px;}
.meter {height:10px; border-radius:99px; background:rgba(0,0,0,.09); overflow:hidden; margin:6px 0 4px 0;}
.meter > div {height:100%; border-radius:99px;}
.meterlabel {display:flex; justify-content:space-between; font-size:.85rem;}
.skala {display:flex; gap:4px; margin:6px 0 4px 0;}
.skala > div {flex:1; height:14px; border-radius:6px; opacity:.35;}
.skala > div.aktif {opacity:1; height:18px; margin-top:-2px; box-shadow:0 0 0 2px #fff, 0 0 0 4px currentColor;}
.skalaket {display:flex; justify-content:space-between; font-size:.78rem; opacity:.8;}
.legenda {display:grid; gap:8px; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));}
.legenda .item {display:flex; align-items:center; gap:8px; font-size:.86rem; color:#1F2A1F;}
.legenda .kotak {width:16px; height:16px; border-radius:5px; flex:none;}
.bars .row {display:grid; grid-template-columns:250px 1fr 56px; align-items:center; gap:10px;
            margin:8px 0; font-size:.92rem; color:#1F2A1F;}
.bars .track {height:10px; border-radius:99px; background:#E8EEE4; overflow:hidden;}
.bars .fill {height:100%; border-radius:99px;}
.bars .top {font-weight:700;}
.bars .val {text-align:right; font-variant-numeric:tabular-nums;}
.stat .angka {font-size:1.9rem; font-weight:800; color:#14532D; line-height:1.1;}
.stat .ket {font-size:.85rem; color:#5B6B5B; margin-top:4px;}
.kamus {border-left:6px solid;}
.kamus .en {font-size:.8rem; color:#6B7B6B;}
.lencana {display:inline-block; padding:3px 10px; border-radius:999px; font-size:.78rem; font-weight:700; color:#fff;}
.note {background:#FFFBEB; border:1px solid #FDE68A; color:#78350F; border-radius:14px;
       padding:12px 16px; font-size:.9rem; line-height:1.5;}
.peringatan {display:flex; gap:12px; align-items:flex-start; border-radius:14px; padding:12px 14px; margin:8px 0;
       border:1px solid; font-size:.93rem; line-height:1.45;}
.peringatan .e {font-size:1.5rem; line-height:1;}
.peringatan b {display:block; margin-bottom:2px;}
.p-kuning {background:#FFF8E1; border-color:#FCD34D; color:#78350F;}
.p-merah {background:#FEF2F2; border-color:#FCA5A5; color:#7F1D1D;}
.p-hijau {background:#ECFDF3; border-color:#86EFAC; color:#14532D;}
.kosong {text-align:center; padding:34px 20px;}
.kosong .ikon {font-size:2.4rem;}
</style>
"""

TEMA = """[theme]
base = "light"
primaryColor = "#2E7D32"
backgroundColor = "#F4F7F1"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#1F2A1F"

[browser]
gatherUsageStats = false

[client]
toolbarMode = "minimal"
"""


# ------------------------------------------------------------------ fungsi umum
def H(s: str) -> str:
    """Satukan HTML jadi satu baris agar tidak dibaca sebagai blok kode oleh markdown."""
    return " ".join(line.strip() for line in s.strip().splitlines())


def tampil(s: str):
    st.markdown(H(s), unsafe_allow_html=True)


def e(x) -> str:
    return html.escape(str(x))


def buat_tema_jika_belum() -> bool:
    """Tulis .streamlit/config.toml (tema hijau) bila belum ada. Aktif setelah aplikasi dijalankan ulang."""
    cfg = FOLDER / ".streamlit" / "config.toml"
    if cfg.exists():
        return False
    try:
        cfg.parent.mkdir(exist_ok=True)
        cfg.write_text(TEMA, encoding="utf-8")
        return True
    except OSError:
        return False


def cari_pohon() -> dict:
    """{kunci: (berkas model, berkas kelas)} untuk setiap pohon yang filenya lengkap. Mangga selalu di urutan pertama."""
    ada = {}
    m = next((FOLDER / n for n in ("mangga_mobilenetv2_final.keras", "model_mangga.keras", "terbaik.keras")
              if (FOLDER / n).exists()), None)
    k = next((FOLDER / n for n in ("nama_kelas.json", "kelas_mangga.json") if (FOLDER / n).exists()), None)
    if m and k:
        ada["mangga"] = (m, k)
    for p in sorted(FOLDER.glob("model_*.keras")):
        kunci = p.stem[len("model_"):].lower()
        kp = FOLDER / f"kelas_{kunci}.json"
        if kunci != "mangga" and kp.exists():
            ada[kunci] = (p, kp)
    return ada


@st.cache_resource(show_spinner="Memuat model ...")
def muat_model(path_model: str):
    return tf.keras.models.load_model(path_model)


def muat_kelas(path_kelas: str):
    return json.loads(Path(path_kelas).read_text(encoding="utf-8"))


def muat_metrik(kunci: str) -> dict:
    p = FOLDER / f"metrik_{kunci}.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except (OSError, ValueError):
        return {}


# ------------------------------------------------------------------ pemrosesan foto
def _bagian_terbesar(mask: np.ndarray) -> np.ndarray:
    """Ambil satu gumpalan piksel terbesar (daun), buang serpihan lain."""
    sisa = Image.fromarray((mask * 255).astype("uint8"))
    terbaik, ukuran = None, 0
    for _ in range(40):                       # batasi jumlah gumpalan yang diperiksa
        titik = np.argwhere(np.asarray(sisa) == 255)
        if len(titik) == 0:
            break
        y, x = titik[0]
        kerja = sisa.copy()
        ImageDraw.floodfill(kerja, (int(x), int(y)), 128)
        gumpal = np.asarray(kerja) == 128
        if gumpal.sum() > ukuran:
            terbaik, ukuran = gumpal, int(gumpal.sum())
        sisa = Image.fromarray(np.where(gumpal, 0, np.asarray(sisa)).astype("uint8"))
    return terbaik if terbaik is not None else mask


def _cari_daun(img: Image.Image):
    """Kembalikan (mask daun, skala, gambar kecil). Mask berukuran gambar kecil."""
    w, h = img.size
    skala = min(1.0, 200 / max(w, h))
    kecil = img.resize((max(1, int(w * skala)), max(1, int(h * skala))))
    hsv = np.asarray(kecil.convert("HSV")).astype(int)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # hijau sampai kuning-oranye; kulit tangan dan latar abu-abu tidak ikut
    mask = (hue >= 25) & (hue <= 115) & (sat >= 55) & (val >= 45)
    m = Image.fromarray((mask * 255).astype("uint8"))
    m = m.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))     # tutup bintik gelap
    mk = _bagian_terbesar(np.asarray(m) > 0)
    mk = np.asarray(Image.fromarray((mk * 255).astype("uint8")).filter(ImageFilter.MaxFilter(5))) > 0
    return mk, skala, kecil


def rapikan(img: Image.Image) -> Image.Image:
    """Rapikan foto agar mirip foto latih: potong ke area daun, buat latar polos putih,
    dan seragamkan terang-gelap. Warna daun sengaja tidak diubah (penting untuk penyakit).
    Bila daun tidak terdeteksi, hanya pencahayaan yang diperbaiki."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    mk, skala, kecil = _cari_daun(img)
    hasil = img
    if 0.03 <= mk.mean() <= 0.92:
        ys, xs = np.where(mk)
        y0, y1, x0, x1 = ys.min() / skala, (ys.max() + 1) / skala, xs.min() / skala, (xs.max() + 1) / skala
        mt_y, mt_x = 0.05 * (y1 - y0), 0.05 * (x1 - x0)
        kotak = (int(max(0, x0 - mt_x)), int(max(0, y0 - mt_y)), int(min(w, x1 + mt_x)), int(min(h, y1 + mt_y)))
        penuh = Image.fromarray((mk * 255).astype("uint8")).resize((w, h), Image.BILINEAR)
        penuh = penuh.filter(ImageFilter.GaussianBlur(max(1, max(w, h) // 250)))
        hasil = Image.composite(img, Image.new("RGB", (w, h), "white"), penuh).crop(kotak)
        ref = np.asarray(kecil.convert("L"), dtype="float32")[mk].mean()
    else:
        ref = float(np.asarray(img.convert("L"), dtype="float32").mean())
    # pencahayaan: gamma yang sama untuk semua warna agar rasio warna tetap
    if ref > 1:
        gamma = float(np.clip(np.log(120 / 255) / np.log(ref / 255), 0.7, 1.5))
        tabel = [int(255 * (i / 255) ** gamma) for i in range(256)]
        hasil = hasil.point(tabel * 3)
    return hasil


def siapkan(img: Image.Image, rapi: bool = True) -> np.ndarray:
    """RGB, ukuran 224x224, nilai piksel 0-255 (normalisasi MobileNetV2 ada di dalam model)."""
    img = rapikan(img) if rapi else ImageOps.exif_transpose(img)
    arr = np.asarray(img.convert("RGB"), dtype="float32")
    return tf.image.resize(arr, (UKURAN, UKURAN)).numpy()[None]


@st.cache_data(show_spinner=False, max_entries=300)
def prediksi(data: bytes, rapi: bool, path_model: str) -> np.ndarray:
    return muat_model(path_model).predict(siapkan(Image.open(io.BytesIO(data)), rapi), verbose=0)[0]


@st.cache_data(show_spinner=False, max_entries=300)
def periksa_kualitas(data: bytes) -> list:
    """Daftar peringatan kualitas foto: (tingkat, emoji, judul, isi). Daftar kosong berarti foto baik."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    w, h = img.size
    info = []
    if min(w, h) < 200:
        info.append(("kuning", "📏", "Ukuran foto kecil", "Foto beresolusi rendah sehingga detail daun kurang terlihat. Gunakan foto asli dari kamera."))
    mk, skala, kecil = _cari_daun(img)
    luas = float(mk.mean())
    if luas < 0.03:
        info.append(("kuning", "🍃❓", "Warna daun sulit dikenali",
                     "Aplikasi tidak menemukan area daun yang hijau atau kuning. Bisa jadi fotonya bukan daun, "
                     "atau daunnya sudah sangat kering atau gelap. Hasilnya mungkin kurang tepat."))
    elif luas < 0.08:
        info.append(("kuning", "🔍", "Daun tampak terlalu kecil atau jauh",
                     "Dekatkan kamera sampai daun memenuhi sebagian besar foto."))
    g = np.asarray(img.convert("L").resize((max(1, int(w * min(1, 480 / max(w, h)))), max(1, int(h * min(1, 480 / max(w, h)))))),
                   dtype="float32")
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    if lap.var() < 25:
        info.append(("kuning", "🌫️", "Foto agak buram", "Gambar kurang tajam. Tahan kamera dengan stabil, tunggu fokus, lalu foto ulang."))
    gk = np.asarray(kecil.convert("L"), dtype="float32")
    terang = float(gk[mk].mean()) if luas >= 0.03 else float(gk.mean())
    if terang < 60:
        info.append(("kuning", "🌑", "Foto terlalu gelap", "Cari tempat yang lebih terang atau foto di tempat teduh pada siang hari."))
    elif terang > 215:
        info.append(("kuning", "☀️", "Foto terlalu terang", "Hindari sinar matahari langsung dan lampu blits. Foto di tempat teduh."))
    return info


def tampil_peringatan(daftar: list):
    if not daftar:
        tampil('<div class="peringatan p-hijau"><span class="e">✅</span><div><b>Foto sudah baik</b>'
               'Tidak ada masalah kualitas yang terdeteksi.</div></div>')
        return
    for tingkat, emoji, judul, isi in daftar:
        kelas_css = "p-merah" if tingkat == "merah" else "p-kuning"
        tampil(f'<div class="peringatan {kelas_css}"><span class="e">{emoji}</span><div><b>{e(judul)}</b>{e(isi)}</div></div>')


def kecilkan(data: bytes, maks: int = 800) -> bytes:
    """Perkecil foto (maks sisi 800 px, JPEG) agar ringan disimpan di ringkasan sesi."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((maks, maks))
    bio = io.BytesIO()
    img.save(bio, "JPEG", quality=88)
    return bio.getvalue()


def buat_zip(riwayat: list) -> bytes:
    """ZIP berisi foto yang disimpan dan ringkasan_sesi.csv."""
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as z:
        for i, r in enumerate(riwayat, 1):
            if r.get("gambar"):
                dasar = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(r["Foto"]).stem)[:40] or "foto"
                hasil = re.sub(r"[^A-Za-z0-9_-]+", "_", f'{r.get("Pohon", "")}_{r["Dugaan"]}')
                z.writestr(f"foto/{i:02d}_{hasil}_{dasar}.jpg", r["gambar"])
        tabel = pd.DataFrame(riwayat).drop(columns=["id", "gambar", "warna", "teks"], errors="ignore")
        z.writestr("ringkasan_sesi.csv", tabel.to_csv(index=False))
    return bio.getvalue()


def nilai(p: np.ndarray):
    """(urutan kelas, keyakinan %, selisih %, apakah pasti)."""
    urut = p.argsort()[::-1]
    yakin = float(p[urut[0]]) * 100
    selisih = (float(p[urut[0]]) - float(p[urut[1]])) * 100
    return urut, yakin, selisih, (yakin >= AMBANG and selisih >= SELISIH_MIN)


# ------------------------------------------------------------------ komponen tampilan
def skala_html(tingkat: int, warna_teks: str) -> str:
    kotak = "".join(f'<div class="{"aktif" if i == tingkat else ""}" style="background:{WARNA_TINGKAT[i]};color:{warna_teks}"></div>'
                    for i in range(8))
    return (f'<div class="skala">{kotak}</div>'
            f'<div class="skalaket"><span>Sehat</span><span>Mendekati mati</span></div>')


def kartu_hasil(nama, yakin, selisih, pasti, kandidat_kedua=None):
    k = KELAS[nama]
    if pasti:
        g = gaya_kelas(nama)
        ada_t = ADA_SKALA and k["tingkat"] is not None
        tag = f"Tingkat keparahan: {label_tingkat(nama)}" if ada_t else f"Hasil: {label_tingkat(nama)}"
        indo = f" <span style='font-size:1.05rem;font-weight:600;opacity:.8'>({e(k['indo'])})</span>" \
            if k.get("indo") and k["indo"] != nama else ""
        judul = f"{e(nama)}{indo}"
        ikon = k["ikon"]
        sub = f"Tingkat {k['tingkat']} dari 7" if ada_t else f"Pohon {e(POHON_NAMA)}"
        ket = e(k["ringkas"])
        skala = skala_html(k["tingkat"], g["teks"]) if ada_t else ""
    else:
        g = GAYA_RAGU
        tag = "Belum dapat dipastikan"
        judul, ikon = "Tidak dapat memastikan", "🤔"
        sub = f"Dugaan terdekat: {e(nama_lengkap(nama))}, tetapi belum cukup meyakinkan."
        ket = (f"Bisa jadi foto kurang jelas, bukan daun {POHON_NAMA}, atau gejalanya mirip beberapa kondisi. "
               "Lihat peringatan di bawah foto dan coba foto ulang yang lebih dekat, terang, dan hanya berisi satu daun.")
        skala = ""
    return f"""
    <div class="result" style="background:{g['bg']};border-color:{g['garis']};color:{g['teks']};">
      <div class="tag">{tag}</div>
      <div class="baris"><span class="ikon">{ikon}</span><span class="nama">{judul}</span></div>
      <div class="sub">{sub}</div>
      {skala}
      <div class="meterlabel" style="margin-top:10px"><span>Seberapa yakin aplikasi</span><b>{yakin:.1f}%</b></div>
      <div class="meter"><div style="width:{min(yakin, 100):.1f}%;background:{g['warna']};"></div></div>
      <div class="meterlabel" style="opacity:.75"><span>Jarak dengan kemungkinan kedua</span><span>{selisih:.1f} poin</span></div>
      <div class="ket">{ket}</div>
    </div>"""


def keterangan_sumber(nama: str) -> str:
    if POHON_KUNCI == "mangga" and nama in DARI_ARTIKEL:
        return ('Sumber keterangan: artikel "7 Jenis Penyakit Mangga dan Cara Pengendalian Penyakit Tanaman Mangga". '
                'Nama obat dan dosis sengaja tidak dicantumkan; ikuti anjuran penyuluh atau petunjuk pada label.')
    if KELAS[nama].get("sumber"):
        return f'Sumber keterangan: {KELAS[nama]["sumber"]}'
    return "Keterangan umum, belum dicocokkan dengan sumber khusus. Mohon dicek dengan penyuluh atau referensi."


def bagian_penjelasan(nama):
    k = KELAS[nama]
    ciri = "".join(f"<li>{e(x)}</li>" for x in k["ciri"])
    saran = "".join(f"<li>{e(x)}</li>" for x in k["saran"])
    return f"""
    <div class="grid3">
      <div class="card"><h4>📖 Apa artinya?</h4><p>{e(k['arti'])}</p></div>
      <div class="card"><h4>🔎 Ciri yang terlihat di daun</h4><ul>{ciri}</ul></div>
      <div class="card"><h4>✅ Yang bisa dilakukan</h4><ul>{saran}</ul>
        <p style="margin-top:8px;font-size:.84rem">Saran umum. Untuk keputusan di lapangan, tanyakan ke penyuluh pertanian.</p></div>
    </div>
    <div class="note">💡 <b>Perlu diketahui:</b> {e(k['mirip'])}</div>
    <p style="font-size:.8rem;color:#6B7B6B;margin:8px 2px 0">{e(keterangan_sumber(nama))}</p>"""


def grafik_batang(baris, maks=100.0, satuan="%", desimal=1):
    """baris = [(label, nilai, warna)] ; yang pertama dicetak tebal."""
    out = ['<div class="bars">']
    for i, (lab, v, warna) in enumerate(baris):
        lebar = 0 if maks == 0 else min(v / maks * 100, 100)
        kelas_css = "row top" if i == 0 else "row"
        out.append(f'<div class="{kelas_css}"><span>{e(lab)}</span>'
                   f'<div class="track"><div class="fill" style="width:{lebar:.1f}%;background:{warna}"></div></div>'
                   f'<span class="val">{v:.{desimal}f}{satuan}</span></div>')
    out.append("</div>")
    return "".join(out)


def stat(angka, ket):
    return f'<div class="card stat"><div class="angka">{e(angka)}</div><div class="ket">{e(ket)}</div></div>'


def legenda_html():
    item = "".join(f'<div class="item"><span class="kotak" style="background:{WARNA_TINGKAT[i]}"></span>'
                   f'<span><b>{i}</b> {e(NAMA_TINGKAT[i])}</span></div>' for i in range(8))
    return f'<div class="legenda">{item}</div>'


# ------------------------------------------------------------------ halaman
st.set_page_config(page_title="CekDaun | Periksa Daun Pohon Buah", page_icon="🍃", layout="wide")
st.markdown(H(CSS), unsafe_allow_html=True)
buat_tema_jika_belum()

ADA = cari_pohon()
if not ADA:
    st.error("File model tidak ditemukan. Taruh `mangga_mobilenetv2_final.keras` dan `nama_kelas.json` (untuk mangga), "
             "atau `model_<pohon>.keras` dan `kelas_<pohon>.json` (untuk pohon lain) di folder yang sama dengan app.py, "
             "lalu muat ulang halaman.")
    st.stop()


def tampil_pohon(kunci: str):
    nama, ikon = NAMA_POHON.get(kunci, (kunci.capitalize(), "🌳"))
    return f"{ikon} {nama}"


pilihan = st.session_state.get("pohon", next(iter(ADA)))
if pilihan not in ADA:
    pilihan = next(iter(ADA))
POHON_KUNCI = pilihan
POHON_NAMA = NAMA_POHON.get(pilihan, (pilihan.capitalize(), ""))[0].lower()

tampil(f"""
<div class="hero">
  <div class="hero-teks">
    <div class="pill">🍃 CekDaun</div>
    <h1>Kenali penyakit daun {e(POHON_NAMA)}, cukup dari foto.</h1>
    <p>Pilih jenis pohon, unggah foto satu daun, dan dalam beberapa detik Anda tahu kondisinya.</p>
    <div class="hero-cat">Hasil berupa dugaan awal, bukan diagnosis resmi.</div>
  </div>
  <div class="hero-ikon">🍃</div>
</div>""")

if len(ADA) > 1:
    st.radio("Pilih jenis pohon", list(ADA), key="pohon", horizontal=True, format_func=tampil_pohon)
    POHON_KUNCI = st.session_state.get("pohon", POHON_KUNCI)
    POHON_NAMA = NAMA_POHON.get(POHON_KUNCI, (POHON_KUNCI.capitalize(), ""))[0].lower()

if "mangga" not in ADA:
    st.warning("Pilihan 🥭 Mangga belum muncul karena berkas modelnya tidak ada di folder aplikasi. "
               "Salin `mangga_mobilenetv2_final.keras` dan `nama_kelas.json` ke folder yang sama dengan `app.py`, "
               "lalu muat ulang halaman.")

PATH_MODEL, PATH_KELAS = (str(x) for x in ADA[POHON_KUNCI])
kelas = muat_kelas(PATH_KELAS)
KELAS = susun_kelas(POHON_KUNCI, kelas)
ADA_SKALA = any(v["tingkat"] is not None and not sehat(n) for n, v in KELAS.items())   # skala hijau-hitam hanya bila ada kondisi sakit bertingkat
POHON_LABEL = NAMA_POHON.get(POHON_KUNCI, (POHON_KUNCI.capitalize(), ""))[0]
muat_model(PATH_MODEL)

if "riwayat" not in st.session_state:
    st.session_state.riwayat = []

with st.sidebar:
    st.markdown("### Panduan singkat")
    tampil("""
    <div class="card"><h4>📷 Tips foto yang baik</h4>
    <ul><li>Satu daun, tampak utuh</li><li>Dekat dan tidak buram</li>
    <li>Cahaya cukup, tanpa bayangan keras</li><li>Latar sederhana, misalnya kertas putih</li></ul></div>""")
    tampil('<div style="height:10px"></div>')
    tampil("""
    <div class="note">⚠️ Aplikasi hanya mengenali daun pohon yang dipilih. Foto selain daun itu bisa saja tetap
    dijawab, jadi baca hasilnya dengan hati-hati.</div>""")
    with st.expander("Pengaturan lanjutan"):
        rapi = st.toggle("Rapikan foto otomatis", value=True,
                         help="Memotong foto ke area daun, membuat latar polos, dan menyeragamkan pencahayaan "
                              "sebelum diperiksa. Matikan hanya untuk percobaan.")
        st.caption("Membantu bila foto diambil di tempat ramai, gelap, atau terlalu terang.")

tab_periksa, tab_ringkas, tab_kamus, tab_model = st.tabs([
    ":material/search: Periksa daun", ":material/bar_chart: Ringkasan sesi",
    ":material/menu_book: Kamus penyakit", ":material/info: Tentang aplikasi"])

# ============================================================== Tab 1: periksa
with tab_periksa:
    sumber = st.radio("Cara memasukkan foto", ["Unggah foto", "Ambil dengan kamera"],
                      horizontal=True, label_visibility="collapsed")
    if sumber == "Unggah foto":
        berkas = st.file_uploader("📤 Seret foto daun ke sini, atau klik untuk memilih (boleh lebih dari satu)",
                                  type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
    else:
        f = st.camera_input("📸 Arahkan kamera ke satu daun, lalu ambil foto")
        berkas = [f] if f else []

    if not berkas:
        tampil(f"""
        <div class="langkah">
          <div class="card"><div class="ikon">📸</div><div class="urut">LANGKAH 1</div><h4>Siapkan foto</h4>
            <p>Foto satu daun {e(POHON_NAMA)} dari dekat, dengan cahaya yang cukup.</p></div>
          <div class="card"><div class="ikon">📤</div><div class="urut">LANGKAH 2</div><h4>Unggah atau ambil foto</h4>
            <p>Pilih foto dari galeri atau pakai kamera. Boleh banyak foto sekaligus.</p></div>
          <div class="card"><div class="ikon">✅</div><div class="urut">LANGKAH 3</div><h4>Baca hasilnya</h4>
            <p>Lihat kondisi daun, seberapa serius, dan apa yang bisa dilakukan.</p></div>
        </div>""")
        if ADA_SKALA:
            st.markdown("#### Cara membaca warna hasil")
            tampil(f'<div class="card">{legenda_html()}'
                   '<p style="margin-top:10px;font-size:.86rem">Makin ke kanan dan makin gelap, makin serius kondisi daun. '
                   'Urutan ini panduan umum untuk memudahkan membaca, bukan penilaian resmi.</p></div>')
    else:
        hasil = []
        for f in berkas:
            data = f.getvalue()
            nama_file = getattr(f, "name", None) or "Foto kamera"
            p = prediksi(data, rapi, PATH_MODEL)
            urut, yakin, selisih, pasti = nilai(p)
            top = kelas[urut[0]]
            hasil.append(dict(id=hashlib.md5(data + POHON_KUNCI.encode()).hexdigest(), nama_file=nama_file, data=data, p=p,
                              urut=urut, yakin=yakin, selisih=selisih, pasti=pasti, top=top))

        pilih = 0
        if len(hasil) > 1:
            pilih = st.selectbox("Pilih foto yang ingin dilihat", range(len(hasil)),
                                 format_func=lambda i: f"{i + 1}. {hasil[i]['nama_file']}")
        h = hasil[pilih]

        kiri, kanan = st.columns([1, 1.15], gap="large")
        with kiri:
            st.image(ImageOps.exif_transpose(Image.open(io.BytesIO(h["data"]))),
                     caption=h["nama_file"], width="stretch")
            tampil_peringatan(periksa_kualitas(h["data"]))
            if rapi:
                with st.expander("Lihat foto setelah dirapikan"):
                    st.image(rapikan(Image.open(io.BytesIO(h["data"]))), width="stretch",
                             caption="Inilah foto yang dibaca aplikasi")
        with kanan:
            tampil(kartu_hasil(h["top"], h["yakin"], h["selisih"], h["pasti"]))
            st.markdown("")
            st.markdown("**Peluang tiap kondisi**")
            tampil(grafik_batang([(nama_lengkap(kelas[i]), float(h["p"][i]) * 100,
                                   gaya_kelas(kelas[i])["warna"]) for i in h["urut"]]))

        if h["pasti"]:
            st.markdown(f"### Penjelasan: {nama_lengkap(h['top'])}")
            tampil(bagian_penjelasan(h["top"]))
        else:
            st.markdown("### Kemungkinan terdekat")
            st.caption("Belum pasti. Berikut dua kondisi yang paling mungkin, sebagai gambaran saja.")
            kol = st.columns(2, gap="medium")
            for c, i in zip(kol, h["urut"][:2]):
                nama = kelas[i]
                g = gaya_kelas(nama)
                with c:
                    tampil(f"""
                    <div class="card kamus" style="border-left-color:{g['warna']}">
                      <h4>{KELAS[nama]['ikon']} {e(nama_lengkap(nama))}
                        <span class="lencana" style="background:{g['warna']}">{e(label_tingkat(nama))}</span></h4>
                      <p>{e(KELAS[nama]['ringkas'])} (peluang {float(h['p'][i]) * 100:.1f}%)</p></div>""")

        if len(hasil) > 1:
            st.markdown("#### Ringkasan semua foto")
            st.dataframe(pd.DataFrame({
                "Foto": [x["nama_file"] for x in hasil],
                "Hasil": [nama_lengkap(x["top"]) if x["pasti"] else "Belum pasti" for x in hasil],
                "Keyakinan (%)": [round(x["yakin"], 1) for x in hasil],
                "Tingkat keparahan": [label_tingkat(x["top"]) if x["pasti"] else "-" for x in hasil],
            }), hide_index=True, width="stretch")

        label_simpan = (f"Simpan {len(hasil)} hasil ke ringkasan sesi" if len(hasil) > 1
                        else "Simpan hasil ke ringkasan sesi")
        if st.button(label_simpan, type="primary"):
            ada = {r["id"] for r in st.session_state.riwayat}
            baru = [x for x in hasil if x["id"] not in ada]
            for x in baru:
                st.session_state.riwayat.append({
                    "id": x["id"], "gambar": kecilkan(x["data"]), "Foto": x["nama_file"], "Pohon": POHON_LABEL,
                    "Dugaan": x["top"] if x["pasti"] else "Tidak pasti",
                    "Keyakinan (%)": round(x["yakin"], 1),
                    "Tingkat": label_tingkat(x["top"]) if x["pasti"] else "-",
                    "Status": ("Sehat" if sehat(x["top"]) else "Terindikasi penyakit") if x["pasti"] else "Tidak pasti",
                    "warna": gaya_kelas(x["top"])["warna"] if x["pasti"] else "#9CA3AF",
                    "teks": nama_lengkap(x["top"]) if x["pasti"] else "Belum pasti"})
            st.toast(f"{len(baru)} hasil disimpan." if baru else "Hasil ini sudah tersimpan.")

# ============================================================== Tab 2: ringkasan
with tab_ringkas:
    if not st.session_state.riwayat:
        tampil("""
        <div class="card kosong"><div class="ikon">📋</div><h4>Belum ada hasil yang disimpan</h4>
        <p>Periksa foto di tab pertama, lalu klik <b>Simpan hasil ke ringkasan sesi</b>.</p></div>""")
    else:
        df = pd.DataFrame(st.session_state.riwayat)
        if "Status" not in df:
            df["Status"] = "Terindikasi penyakit"
        sakit = int((df["Status"] == "Terindikasi penyakit").sum())
        n_sehat = int((df["Status"] == "Sehat").sum())
        ragu = int((df["Status"] == "Tidak pasti").sum())
        tampil('<div class="grid">' + stat(len(df), "Foto diperiksa") + stat(sakit, "Terindikasi penyakit")
               + stat(n_sehat, "Sehat") + stat(ragu, "Belum dapat dipastikan") + "</div>")

        daftar = st.session_state.riwayat
        banyak_pohon = len({r.get("Pohon", "Mangga") for r in daftar}) > 1
        hitung = {}
        for r in daftar:
            kunci_h = (r.get("Pohon", "Mangga"), r.get("teks", r["Dugaan"]), r.get("warna", "#9CA3AF"))
            hitung[kunci_h] = hitung.get(kunci_h, 0) + 1
        urut_h = sorted(hitung.items(), key=lambda kv: -kv[1])
        st.markdown("**Sebaran hasil**")
        tampil(grafik_batang([((f"{p}: {t}" if banyak_pohon else t), float(v), w) for (p, t, w), v in urut_h],
                             maks=float(max(hitung.values())), satuan=" foto", desimal=0))
        st.markdown("**Foto yang disimpan**")
        for mulai in range(0, len(daftar), 4):
            kol = st.columns(4, gap="small")
            for c, r in zip(kol, daftar[mulai:mulai + 4]):
                with c:
                    warna, teks = r.get("warna", "#9CA3AF"), r.get("teks", r["Dugaan"])
                    foto = ""
                    if r.get("gambar"):
                        b64 = base64.b64encode(r["gambar"]).decode()
                        foto = (f'<img src="data:image/jpeg;base64,{b64}" style="width:100%;aspect-ratio:4/3;'
                                f'object-fit:cover;border-radius:12px;display:block;margin-bottom:6px">')
                    tampil(f"""
                    <div style="margin:0 0 16px 0">{foto}
                      <div style="font-size:.82rem;color:#5B6B5B;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">{e(r['Foto'])}</div>
                      <span class="lencana" style="background:{warna}">{e(teks)}</span>
                      <div style="font-size:.8rem;color:#5B6B5B;margin-top:3px">Keyakinan {r['Keyakinan (%)']}%</div>
                    </div>""")
        st.markdown("**Daftar hasil**")
        tabel = df.drop(columns=["id", "gambar", "warna", "teks"], errors="ignore")
        st.dataframe(tabel, hide_index=True, width="stretch")
        a, b, c, _ = st.columns([1.1, 1.5, 1, 2])
        a.download_button("Unduh CSV", tabel.to_csv(index=False).encode("utf-8"),
                          "ringkasan_sesi.csv", "text/csv", width="stretch")
        b.download_button("Unduh foto + hasil (ZIP)", buat_zip(daftar), "ringkasan_cekdaun.zip",
                          "application/zip", width="stretch")
        if c.button("Kosongkan", width="stretch"):
            st.session_state.riwayat = []
            st.rerun()

# ============================================================== Tab 3: kamus
with tab_kamus:
    st.markdown(f"Kenali kondisi daun {POHON_NAMA}" + (", diurutkan dari **sehat** sampai **paling berat**. " if ADA_SKALA else
                ", sesuai kondisi yang dikenali aplikasi. ")
                + "Ini keterangan umum untuk membantu membaca hasil, bukan panduan penanganan. "
                "Untuk keputusan di lapangan, konsultasikan dengan penyuluh pertanian.")
    if ADA_SKALA:
        tampil(f'<div class="card">{legenda_html()}</div>')
    st.markdown("")

    def urutan_kamus(n):
        t = KELAS[n]["tingkat"]
        return t if t is not None else (0 if sehat(n) else 1)

    for nama in sorted(KELAS, key=urutan_kamus):
        k, g = KELAS[nama], gaya_kelas(nama)
        ciri = "".join(f"<li>{e(x)}</li>" for x in k["ciri"])
        catatan = ("Disesuaikan dengan artikel rujukan." if POHON_KUNCI == "mangga" and nama in DARI_ARTIKEL
                   else "Keterangan umum, belum dicocokkan dengan sumber khusus.")
        tampil(f"""
        <div class="card kamus" style="border-left-color:{g['warna']};margin-bottom:12px;">
          <h4>{k['ikon']} {e(nama_lengkap(nama))}
            <span class="lencana" style="background:{g['warna']}">{e(label_tingkat(nama))}</span></h4>
          <p style="margin-top:6px">{e(k['arti'])}</p>
          <p style="margin-top:8px"><b>Ciri di daun:</b></p><ul>{ciri}</ul>
          <p style="margin-top:8px;font-size:.8rem;color:#6B7B6B">{e(catatan)}</p></div>""")
    if POHON_KUNCI == "mangga":
        st.markdown("### Penyakit mangga lain yang belum dikenali aplikasi")
        st.caption("Penyakit berikut disebut dalam artikel rujukan, tetapi tidak ada di data latih sehingga aplikasi tidak bisa mengenalinya. "
                   "Foto daun dengan gejala ini bisa saja dijawab kondisi lain yang tidak tepat.")
        kol = st.columns(2, gap="medium")
        for i, (judul, ket) in enumerate(PENYAKIT_LAIN):
            with kol[i % 2]:
                tampil(f'<div class="card kamus" style="border-left-color:#9CA3AF;margin-bottom:12px;"><h4>{e(judul)}</h4><p>{e(ket)}</p></div>')

# ============================================================== Tab 4: tentang
with tab_model:
    if POHON_KUNCI == "mangga":
        tampil('<div class="grid">' + stat("98,3%", "Akurasi pada data uji") + stat("0,983", "Skor F1 rata-rata")
               + stat(str(len(kelas)), "Jenis kondisi daun") + stat("4.000", "Foto latih, validasi, uji") + "</div>")
        data_teks = "Data: MangoLeafBD, 4.000 foto, dibagi 70% latih, 15% validasi, 15% uji."
    else:
        mt = muat_metrik(POHON_KUNCI)
        kartu = stat(str(len(kelas)), "Jenis kondisi daun")
        if mt.get("akurasi"):
            kartu += stat(mt["akurasi"], "Akurasi pada data uji")
        if mt.get("f1"):
            kartu += stat(mt["f1"], "Skor F1 rata-rata")
        if mt.get("foto"):
            kartu += stat(mt["foto"], "Foto latih, validasi, uji")
        tampil('<div class="grid">' + kartu + "</div>")
        data_teks = (f"Data: {e(mt['data'])}, dibagi 70% latih, 15% validasi, 15% uji." if mt.get("data")
                     else "Data: dataset publik untuk pohon ini, dibagi 70% latih, 15% validasi, 15% uji.")
        if not mt:
            st.caption("Angka hasil uji pohon ini belum tercatat di aplikasi (berkas metrik_" + POHON_KUNCI + ".json belum ada).")
    st.markdown(f"Pohon yang sedang dipilih: **{POHON_LABEL}**. Setiap pohon memakai model sendiri yang dilatih khusus untuk daunnya.")
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown("**Cara kerja singkat**")
        tampil(f"""
        <div class="card"><p>
        1. Foto dirapikan: daun dipotong, latar dibuat polos, pencahayaan diseragamkan.<br>
        2. Foto diubah menjadi 224 x 224 piksel.<br>
        3. MobileNetV2 (sudah terlatih pada jutaan foto umum) membaca pola warna dan bercak.<br>
        4. Lapisan akhir menghitung peluang tiap kondisi, dan yang tertinggi menjadi dugaan.<br><br>
        {data_teks}<br><br>
        Teknologi: MobileNetV2 dengan transfer learning, dibuat dengan TensorFlow dan Streamlit.</p></div>""")
        st.markdown("")
        st.markdown("**Kapan aplikasi mau memberi jawaban?**")
        tampil(f"""
        <div class="card"><p>
        Aplikasi menjawab bila <b>keyakinannya minimal {AMBANG}%</b> dan dugaan pertama unggul sedikitnya
        <b>{SELISIH_MIN} poin</b> dari dugaan kedua. Jika tidak, aplikasi memilih <b>tidak dapat memastikan</b>
        dan meminta foto ulang.<br><br>
        <b>Mengapa {AMBANG}%?</b> Batas yang terlalu rendah (misalnya 50%) membuat aplikasi sering menjawab,
        tetapi lebih sering salah. Batas yang terlalu tinggi (90% ke atas, lazim untuk bidang medis) membuat
        aplikasi terlalu sering ragu. Rentang 70-80% adalah titik tengah yang umum dipakai untuk aplikasi
        sejenis. Perlu diingat: keyakinan tinggi bukan jaminan benar.</p></div>""")
        st.markdown("")
        st.markdown("**Keterbatasan**")
        if POHON_KUNCI == "mangga":
            tampil("""
            <div class="note">&bull; Foto latih berasal dari kebun mangga di Bangladesh; bentuk dan kondisi daun di Indonesia
            bisa berbeda.<br>&bull; Satu daun difoto beberapa kali, jadi skor uji bisa lebih tinggi dari kemampuan sebenarnya.<br>
            &bull; Uji pada foto lapangan: hasil lebih konsisten setelah foto dirapikan, tetapi belum diverifikasi dengan
            label dari ahli.<br>&bull; Aplikasi belum punya kategori &ldquo;bukan daun&rdquo;, jadi foto lain bisa salah dijawab.<br>&bull; Penyakit mangga lain (Diplodia, jamur upas, bercak karat merah, kudis buah) tidak ada di data latih sehingga tidak dikenali.<br>
            &bull; Hasil adalah dugaan, bukan diagnosis.</div>""")
        else:
            tampil("""
            <div class="note">&bull; Foto latih berasal dari dataset publik yang difoto di luar kampus ini; bentuk daun, latar,
            dan cahaya di lapangan bisa berbeda, sehingga hasil pada foto lapangan bisa kurang andal.<br>
            &bull; Skor uji pada dataset publik bisa sangat tinggi (bahkan mendekati 100%) karena foto sejenis, misalnya satu daun
            yang difoto berulang, ikut masuk ke data latih dan data uji. Angka itu bukan ukuran ketepatan pada foto lapangan.<br>
            &bull; Hasil pada foto lapangan belum diverifikasi dengan label dari ahli.<br>
            &bull; Aplikasi belum punya kategori &ldquo;bukan daun&rdquo; dan &ldquo;daun tua&rdquo;, jadi foto lain bisa salah dijawab.<br>
            &bull; Penyakit yang tidak ada di data latih tidak dikenali.<br>
            &bull; Hasil adalah dugaan, bukan diagnosis.</div>""")
    with c2:
        if POHON_KUNCI == "mangga":
            st.markdown("**Hasil per kondisi pada data uji (600 foto)**")
            st.dataframe(HASIL_UJI, hide_index=True, width="stretch")
    sufiks = "" if POHON_KUNCI == "mangga" else f"_{POHON_KUNCI}"
    for nama, judul in [(f"confusion_matrix{sufiks}.png", "Confusion matrix"), (f"kurva_latihan{sufiks}.png", "Kurva latihan")]:
        if (FOLDER / nama).exists():
            st.image(str(FOLDER / nama), caption=judul)