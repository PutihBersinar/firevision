import html
import time

import numpy as np
import streamlit as st
import tensorflow as tf
from huggingface_hub import hf_hub_download
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

REPO_ID = "ManFthr/FireVision"
MODEL_FILE = "FireVisions.keras"
MAX_MB = 20
THRESHOLD = 0.70
THRESHOLD_TXT = "0,70"
# Urutan sama dengan train_iterator.class_indices di notebook
CLASS_NAMES = ["Smoke", "fire", "non fire"]
LABEL = {"Smoke": "Smoke", "fire": "Fire", "non fire": "No Fire"}
ARTI = {
    "Smoke": "Terdapat asap tanpa api yang terlihat",
    "fire": "Terdapat api yang terlihat jelas pada citra",
    "non fire": "Kondisi hutan normal tanpa tanda kebakaran",
}
ACCURACY_UJI = "97,54%"
MACRO_F1_UJI = "0,98"

st.set_page_config(page_title="FireVision", page_icon="🔥", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, .stApp { font-family: 'Inter', sans-serif; }
/* Tema terang dipaksa lewat CSS (pengganti .streamlit/config.toml), juga untuk browser mode gelap */
.stApp { background:#f2f2f2; color:#1f1f1f; }
.stApp p, .stApp li, .stApp span, .stApp small, .stApp label, .stApp h1 { color:inherit; }
[data-testid="stFileUploaderDropzone"] { background:#e4e4e4; color:#1f1f1f; }
[data-testid="stFileChip"] { background:#fff; }
[data-testid="stFileChip"] * { color:#1f1f1f !important; }
[data-testid="stFileUploaderDropzone"] button { background:#fff !important; color:#1f1f1f !important; border:1px solid #1f1f1f !important; }
[data-testid="stFileUploader"] button, [data-testid="stFileUploader"] .material-symbols-rounded, [data-testid="stIconMaterial"] { color:#1f1f1f !important; }
button[kind="primary"] { background:#1f1f1f !important; border-color:#1f1f1f !important; color:#fff !important; }
button[kind="primary"]:disabled { background:#e4e4e4 !important; border-color:#ccc !important; color:#999 !important; }
.nav, .nav small { color:#fff; }
.nav small { color:#aaa; }
[data-testid="stHeader"] { display: none; }
.block-container { padding-top: 0; max-width: 1200px; }
.nav { background:#1f1f1f; color:#fff; margin:0 -5rem 2rem; padding:14px 5rem; font-weight:800; }
.nav small { font-weight:400; color:#aaa; margin-left:8px; font-size:12px; }
.hero h1 { font-size:42px; font-weight:800; line-height:1.15; margin:0 0 12px; }
.muted { color:#666; font-size:14px; }
.metric { text-align:right; }
.metric .lbl { color:#888; font-size:12px; }
.metric .val { font-size:28px; font-weight:600; }
.eyebrow { font-size:12px; font-weight:800; letter-spacing:.08em; text-transform:uppercase; margin:0 0 6px; }
.placeholder { background:#ddd; height:260px; display:flex; align-items:center; justify-content:center; color:#666; font-size:14px; }
.thick { border-top:3px solid #1f1f1f; margin:28px 0 16px; }
.cond { font-size:52px; font-weight:800; line-height:1; margin:4px 0 8px; }
.conf { font-size:40px; font-weight:800; text-align:right; line-height:1; margin-top:22px; }
.bar-row { display:flex; justify-content:space-between; font-size:13px; }
.bar { background:#ddd; height:4px; margin-top:4px; }
.bar > div { background:#1f1f1f; height:4px; }
.side-row { display:flex; justify-content:space-between; border-bottom:1px solid #ddd; padding:8px 0; font-size:13px; }
.side-row b { font-weight:600; }
.note { border-left:3px solid #1f1f1f; padding:4px 12px; margin:16px 0; font-size:13px; }
.side ul { padding-left:18px; font-size:13px; color:#555; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Unduh model dari Hugging Face Hub (sekali saja)."""
    return tf.keras.models.load_model(hf_hub_download(REPO_ID, MODEL_FILE))


def predict(image, model):
    """Kembalikan [(kelas, peluang)] urut dari peluang terbesar."""
    # Sama dengan notebook: resize 224x224 (nearest, default flow_from_directory) + preprocess_input MobileNetV2
    x = np.asarray(image.resize((224, 224), Image.NEAREST), dtype="float32")
    x = preprocess_input(x)[None, ...]
    probs = model.predict(x, verbose=0)[0]
    return sorted(zip(CLASS_NAMES, probs), key=lambda p: p[1], reverse=True)


def pct(p):
    return f"{p * 100:.1f}%".replace(".", ",")


# ---------------- Header ----------------
st.markdown('<div class="nav">FireVision<small>Proyek Akhir II</small></div>', unsafe_allow_html=True)

kiri, kanan = st.columns([3, 1])
kiri.markdown(
    '<div class="hero"><h1>Deteksi dini kebakaran hutan<br>dari satu foto.</h1>'
    '<p class="muted">Klasifikasi foto lokasi hutan ke dalam Fire, Smoke, dan No Fire '
    'menggunakan transfer learning MobileNetV2.</p></div>',
    unsafe_allow_html=True,
)
kanan.markdown(
    f'<div class="metric"><span class="lbl">Macro F1 uji</span><div class="val">{MACRO_F1_UJI}</div>'
    f'<span class="lbl">Accuracy uji</span><div class="val">{ACCURACY_UJI}</div></div>',
    unsafe_allow_html=True,
)
st.markdown('<hr style="border-top:2px solid #1f1f1f; margin:8px 0 28px">', unsafe_allow_html=True)

model = load_model()
utama, samping = st.columns([2.7, 1], gap="large")

# ---------------- Area utama ----------------
with utama:
    pratinjau, info = st.columns(2, gap="medium")
    with info:
        st.markdown('<p class="eyebrow">Foto lokasi</p>', unsafe_allow_html=True)
        file = st.file_uploader("Unggah foto (JPG atau PNG)", type=["jpg", "jpeg", "png"],
                                label_visibility="collapsed")

    image = None
    if file is None:
        info.caption("Belum ada gambar. Silakan unggah foto lokasi hutan terlebih dahulu.")
    elif file.size > MAX_MB * 1024 * 1024:
        info.warning(f"Ukuran berkas melebihi {MAX_MB} MB. Silakan kompres atau perkecil foto terlebih dahulu.")
    else:
        try:
            raw = Image.open(file)
            fmt = raw.format or "Gambar"
            image = raw.convert("RGB")  # RGBA / grayscale -> RGB
        except (OSError, Image.DecompressionBombError):
            info.error("Berkas tidak dapat dibaca sebagai gambar JPG/PNG yang valid, atau resolusinya terlalu besar.")

    if image is None:
        pratinjau.markdown('<div class="placeholder">Pratinjau foto yang diunggah</div>', unsafe_allow_html=True)
    else:
        preview = image.copy()
        preview.thumbnail((1024, 1024))  # pratinjau diperkecil agar ringan
        pratinjau.image(preview, use_container_width=True)
        info.markdown(
            f"**{html.escape(file.name)}**  \n"
            f"<span class='muted'>{fmt} · {image.width} × {image.height} · {file.size / 1024 / 1024:.1f} MB</span>",
            unsafe_allow_html=True,
        )

    info.markdown('<p class="muted">Format JPG atau PNG. Gambar RGBA dan grayscale '
                  'dikonversi otomatis ke RGB.</p>', unsafe_allow_html=True)
    deteksi = info.button("Deteksi", type="primary", disabled=image is None)

    latensi = None
    if deteksi and image is not None:
        mulai = time.perf_counter()
        hasil = predict(image, model)
        latensi = (time.perf_counter() - mulai) * 1000
        label, skor = hasil[0]
        yakin = skor >= THRESHOLD

        st.markdown('<div class="thick"></div><p class="eyebrow">Kondisi lokasi</p>', unsafe_allow_html=True)
        a, b = st.columns([1.4, 1])
        if yakin:
            a.markdown(f'<div class="cond">{LABEL[label]}</div><span class="muted">{ARTI[label]}</span>',
                       unsafe_allow_html=True)
        else:
            a.markdown(f'<div class="cond">Tidak yakin</div><span class="muted">Kemungkinan {LABEL[label]}. '
                       f'Coba unggah foto yang lebih jelas.</span>', unsafe_allow_html=True)
        b.markdown(
            f'<div class="conf">{pct(skor)}</div><p class="muted" style="text-align:right">keyakinan, '
            f'{"di atas" if yakin else "di bawah"} ambang {THRESHOLD_TXT}</p>',
            unsafe_allow_html=True,
        )

        for col, (nama, p) in zip(st.columns(len(hasil)), hasil):
            col.markdown(
                f'<div class="bar-row"><b>{LABEL[nama]}</b><span>{pct(p)}</span></div>'
                f'<div class="bar"><div style="width:{p * 100:.1f}%"></div></div>',
                unsafe_allow_html=True,
            )

# ---------------- Panel samping ----------------
with samping:
    st.markdown(
        '<div class="side"><p class="eyebrow">Tentang model</p>'
        '<div class="side-row"><span>Arsitektur</span><b>MobileNetV2</b></div>'
        f'<div class="side-row"><span>Accuracy uji</span><b>{ACCURACY_UJI}</b></div>'
        f'<div class="side-row"><span>Ambang keyakinan</span><b>{THRESHOLD_TXT}</b></div>'
        f'<div class="side-row"><span>Latensi CPU</span><b>{f"{latensi:.0f} ms" if latensi else "–"}</b></div>'
        '<p class="muted" style="font-size:12px;margin-top:8px">Data: <i>Forest_Fire_Smoke_and_Non_Fire_Image_Dataset</i> '
        'oleh Amerzish Minha (<a href="https://www.kaggle.com/datasets/amerzishminha/forest-fire-smoke-and-non-fire-image-dataset">Kaggle</a>), lisensi CC0.</p>'
        '<div class="note"><b>Tidak yakin</b><br><span class="muted">Ditampilkan bila keyakinan tertinggi di bawah '
        f'{THRESHOLD_TXT}, dengan saran mengunggah foto yang lebih jelas.</span></div>'
        '<p class="eyebrow">Keterbatasan</p><ul>'
        '<li>Kabut, awan, dan langit senja bisa terbaca sebagai asap atau api.</li>'
        '<li>Hanya 3 kelas; foto berisi api dan asap sekaligus masuk ke salah satunya.</li>'
        '<li>Foto di luar konteks hutan tetap dipaksa masuk ke salah satu kelas.</li>'
        '<li>Hanya alat bantu pemantauan; <b>tidak menggantikan</b> sistem peringatan resmi '
        'maupun petugas berwenang.</li></ul></div>',
        unsafe_allow_html=True,
    )
