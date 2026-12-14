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
JEDA = 0.35  # jeda tampilan antar langkah (detik) agar proses terlihat; komputasinya sendiri jauh lebih cepat
# Urutan sama dengan train_iterator.class_indices di notebook
CLASS_NAMES = ["Smoke", "fire", "non fire"]
LABEL = {"Smoke": "Smoke", "fire": "Fire", "non fire": "No Fire"}
ARTI = {
    "Smoke": "Terdapat asap tanpa api yang terlihat.",
    "fire": "Terdapat api yang terlihat jelas pada foto.",
    "non fire": "Kondisi hutan normal tanpa tanda kebakaran.",
}
WARNA = {"Smoke": "#9C8A94", "fire": "#D6336C", "non fire": "#2E8B6E"}
ACCURACY_UJI = "97,37%"
MACRO_F1_UJI = "0,9737"

st.set_page_config(page_title="FireVision", page_icon="🔥", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
html, body, .stApp { font-family: 'Plus Jakarta Sans', sans-serif; }
/* Tema terang dipaksa lewat CSS, juga untuk browser mode gelap */
.stApp { background:#FFF5F8; color:#3B1F2B; }
.stApp p, .stApp li, .stApp span, .stApp small, .stApp label, .stApp h1, .stApp h2, .stApp h3 { color:inherit; }
[data-testid="stHeader"] { display:none; }
.block-container { padding-top:1.5rem; max-width:1180px; }
[data-testid="stFileUploaderDropzone"] { background:#fff; border:2px dashed #F3B6CB; color:#3B1F2B; }
[data-testid="stFileChip"] { background:#fff; }
[data-testid="stFileChip"] * { color:#3B1F2B !important; }
[data-testid="stFileUploaderDropzone"] button { background:#D6336C !important; color:#fff !important; border:none !important; }
[data-testid="stFileUploaderDropzone"] button * { color:#fff !important; }
button[kind="primary"] { background:#D6336C !important; border-color:#D6336C !important; color:#fff !important; }
button[kind="primary"] * { color:#fff !important; }
button[kind="primary"]:disabled { background:#F8D9E4 !important; border-color:#F8D9E4 !important; color:#B08597 !important; }
[data-testid="stExpander"] details, [data-testid="stExpander"] summary { background:#fff !important; }
[data-testid="stExpander"] details { border:1px solid #F3B6CB !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color:#3B1F2B !important; }
.band { background:#D6336C; color:#fff; border-radius:18px; padding:28px 32px; margin-bottom:24px;
        display:flex; justify-content:space-between; align-items:flex-end; gap:24px; }
.band h1 { color:#fff !important; font-size:34px; font-weight:800; margin:0; line-height:1.15; }
.band p { color:#FFE3EC !important; margin:8px 0 0; font-size:15px; }
.band .stat { text-align:right; white-space:nowrap; }
.band .stat b { display:block; font-size:24px; color:#FFFFFF; }
.band .stat span { font-size:12px; color:#FFE3EC !important; }
.card { background:#fff; border-radius:16px; padding:20px 22px; border:1px solid #F8D9E4; }
.kicker { font-size:12px; font-weight:800; letter-spacing:.1em; text-transform:uppercase; color:#D6336C; margin:0 0 8px; }
.empty { border:2px dashed #F3B6CB; border-radius:16px; padding:48px 24px; text-align:center; color:#A07A8A; }
.hasil { border-radius:16px; padding:22px 24px; color:#fff; }
.hasil .lbl { font-size:13px; opacity:.85; color:#fff !important; }
.hasil .big { font-size:46px; font-weight:800; line-height:1.05; color:#fff !important; }
.hasil .pct { font-size:30px; font-weight:800; color:#fff !important; }
.bar-row { display:flex; justify-content:space-between; font-size:14px; margin-top:10px; }
.bar { background:#FBE3EC; height:8px; border-radius:8px; margin-top:4px; overflow:hidden; }
.bar > div { height:8px; border-radius:8px; }
.muted { color:#8A5A6E !important; font-size:13px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Unduh model dari Hugging Face Hub (sekali saja) dan siapkan jalur fitur untuk Grad-CAM."""
    model = tf.keras.models.load_model(hf_hub_download(REPO_ID, MODEL_FILE))
    nested = [l for l in model.layers if isinstance(l, tf.keras.Model)]
    if nested:  # model versi portofolio: MobileNetV2 tersarang sebagai satu layer
        base = nested[0]
        head = model.layers[model.layers.index(base) + 1:]

        def forward(x):
            fitur = base(x, training=False)
            out = fitur
            for layer in head:
                out = layer(out, training=False)
            return fitur, out
    else:  # model versi tugas: layer MobileNetV2 menyatu dengan model
        gm = tf.keras.Model(model.inputs, [model.get_layer("out_relu").output, model.output])

        def forward(x):
            return gm(x, training=False)
    return model, forward


def analisis(x, forward):
    """Satu forward pass: peta fitur, peluang kelas, dan peta Grad-CAM untuk kelas teratas."""
    x = tf.convert_to_tensor(x)
    with tf.GradientTape() as tape:
        tape.watch(x)  # agar operasi pada layer beku tetap tercatat
        fitur, probs = forward(x)
        kelas = int(tf.argmax(probs[0]))
        skor = probs[:, kelas]
    grads = tape.gradient(skor, fitur)
    bobot = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(fitur * bobot[:, None, None, :], axis=-1))[0]
    cam = (cam / (tf.reduce_max(cam) + 1e-8)).numpy()
    return fitur.numpy(), probs.numpy()[0], cam


def overlay(image, cam):
    """Tempel peta Grad-CAM (merah = paling berpengaruh) di atas foto, tanpa pustaka tambahan."""
    cam = np.asarray(Image.fromarray((cam * 255).astype("uint8")).resize(image.size, Image.BILINEAR)) / 255.0
    alpha = (0.7 * cam)[..., None]  # makin penting, makin merah
    foto = np.asarray(image, dtype="float32")
    merah = np.array([228, 30, 30], dtype="float32")
    return Image.fromarray((foto * (1 - alpha) + merah * alpha).astype("uint8"))


def pct(p):
    return f"{p * 100:.1f}%".replace(".", ",")


# ---------------- Header ----------------
st.markdown(
    '<div class="band"><div><p class="kicker" style="color:#FFFFFF">FireVision</p>'
    '<h1>Cek kondisi hutan<br>dari satu foto.</h1>'
    '<p>Unggah foto, lalu lihat langkah demi langkah bagaimana model MobileNetV2 '
    'memeriksa foto sebelum memutuskan: Fire, Smoke, atau No Fire.</p></div>'
    f'<div class="stat"><b>{ACCURACY_UJI}</b><span>accuracy uji</span>'
    f'<b style="margin-top:10px">{MACRO_F1_UJI}</b><span>macro F1 uji</span></div></div>',
    unsafe_allow_html=True,
)

model, forward = load_model()
kiri, kanan = st.columns([1, 1.25], gap="large")

# ---------------- Kolom kiri: unggah ----------------
with kiri:
    st.markdown('<p class="kicker">1 · Unggah foto</p>', unsafe_allow_html=True)
    file = st.file_uploader("Unggah foto lokasi hutan (JPG atau PNG)", type=["jpg", "jpeg", "png"],
                            label_visibility="collapsed")

    image, info = None, None
    if file is None:
        st.markdown('<div class="empty">📷<br>Belum ada foto.<br>Unggah foto lokasi hutan untuk mulai.</div>',
                    unsafe_allow_html=True)
    elif file.size > MAX_MB * 1024 * 1024:
        st.warning(f"Ukuran berkas melebihi {MAX_MB} MB. Kompres atau perkecil foto terlebih dahulu.")
    else:
        try:
            raw = Image.open(file)
            info = {"format": raw.format or "Gambar", "mode": raw.mode, "w": raw.width, "h": raw.height}
            image = raw.convert("RGB")
        except (OSError, Image.DecompressionBombError):
            st.error("Berkas tidak dapat dibaca sebagai gambar JPG/PNG yang valid, atau resolusinya terlalu besar.")

    if image is not None:
        preview = image.copy()
        preview.thumbnail((1024, 1024))  # pratinjau diperkecil agar ringan
        st.image(preview, use_container_width=True)
        st.markdown(f'<p class="muted">{html.escape(file.name)} · {info["format"]} · '
                    f'{info["w"]} × {info["h"]} px · {file.size / 1024 / 1024:.1f} MB</p>',
                    unsafe_allow_html=True)

    mulai = st.button("Periksa foto", type="primary", disabled=image is None, use_container_width=True)

# ---------------- Kolom kanan: proses dan hasil ----------------
with kanan:
    st.markdown('<p class="kicker">2 · Proses pemeriksaan</p>', unsafe_allow_html=True)

    if not mulai or image is None:
        st.markdown(
            '<div class="card"><b>Yang akan dilakukan model:</b><ol class="muted" style="margin:8px 0 0">'
            '<li>Membaca foto</li><li>Menyeragamkan ukuran ke 224 × 224 piksel</li>'
            '<li>Menormalkan nilai piksel</li><li>Mengekstrak fitur visual dengan MobileNetV2</li>'
            '<li>Menghitung peluang setiap kelas</li><li>Menandai area yang paling diperhatikan</li></ol></div>',
            unsafe_allow_html=True,
        )
    else:
        t0 = time.perf_counter()
        with st.status("Memeriksa foto…", expanded=True) as status:
            warna_info = "RGB" if info["mode"] == "RGB" else f"{info['mode']} → diubah ke RGB"
            st.write(f"**1. Membaca foto** · {info['format']}, {info['w']} × {info['h']} px, warna {warna_info}")
            time.sleep(JEDA)

            kecil = image.resize((224, 224), Image.NEAREST)  # sama dengan flow_from_directory saat training
            st.write("**2. Menyeragamkan ukuran** · diubah ke 224 × 224 px, ukuran input MobileNetV2")
            st.image(kecil, width=112)
            time.sleep(JEDA)

            arr = np.asarray(kecil, dtype="float32")
            x = preprocess_input(arr.copy())[None, ...]
            lo, hi = (f"{v:.2f}".replace(".", ",") for v in (x.min(), x.max()))
            st.write(f"**3. Menormalkan piksel** · rentang {arr.min():.0f}–{arr.max():.0f} diubah menjadi {lo} sampai {hi}")
            time.sleep(JEDA)

            fitur, probs, cam = analisis(x, forward)
            aktif = (fitur.mean(axis=(0, 1, 2)) > 0).sum()
            st.write(f"**4. Mengekstrak fitur** · MobileNetV2 meringkas foto menjadi peta fitur "
                     f"{fitur.shape[1]} × {fitur.shape[2]} × {fitur.shape[3]} "
                     f"({aktif} dari {fitur.shape[3]} pola visual menyala)")
            time.sleep(JEDA)

            st.write("**5. Menghitung peluang** · " + " · ".join(
                f"{LABEL[n]} {pct(p)}" for n, p in zip(CLASS_NAMES, probs)))
            time.sleep(JEDA)

            st.write("**6. Menandai area penting** · Grad-CAM menunjukkan bagian foto yang paling "
                     "memengaruhi keputusan")
            latensi = (time.perf_counter() - t0 - 5 * JEDA) * 1000
            status.update(label=f"Pemeriksaan selesai · {latensi:.0f} ms di CPU", state="complete", expanded=True)

        urut = sorted(zip(CLASS_NAMES, probs), key=lambda p: p[1], reverse=True)
        label, skor = urut[0]
        yakin = skor >= THRESHOLD

        st.markdown('<p class="kicker" style="margin-top:18px">3 · Hasil</p>', unsafe_allow_html=True)
        warna = WARNA[label] if yakin else "#A07A8A"
        judul = LABEL[label] if yakin else "Tidak yakin"
        ket = ARTI[label] if yakin else (f"Kemungkinan {LABEL[label]}, tetapi keyakinan di bawah ambang "
                                         f"{THRESHOLD_TXT}. Coba unggah foto yang lebih jelas.")
        st.markdown(
            f'<div class="hasil" style="background:{warna}">'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-end">'
            f'<div><span class="lbl">Kondisi lokasi</span><div class="big">{judul}</div></div>'
            f'<div style="text-align:right"><span class="lbl">keyakinan</span><div class="pct">{pct(skor)}</div></div>'
            f'</div><p style="margin:10px 0 0;color:#fff">{ket}</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown("".join(
            f'<div class="bar-row"><b>{LABEL[n]}</b><span>{pct(p)}</span></div>'
            f'<div class="bar"><div style="width:{p * 100:.1f}%;background:{WARNA[n]}"></div></div>'
            for n, p in urut
        ), unsafe_allow_html=True)

        st.markdown('<p class="kicker" style="margin-top:22px">Area yang diperhatikan model</p>',
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        a.image(kecil, caption="Foto (224 × 224)", use_container_width=True)
        b.image(overlay(kecil, cam), caption="Grad-CAM: merah = paling berpengaruh", use_container_width=True)

# ---------------- Informasi ----------------
st.markdown("<br>", unsafe_allow_html=True)
with st.expander("Tentang model, data, dan keterbatasan"):
    st.markdown(
        "- **Model:** transfer learning MobileNetV2 (pretrained ImageNet) dengan kepala klasifikasi 3 kelas.\n"
        f"- **Evaluasi:** accuracy {ACCURACY_UJI} dan macro F1 {MACRO_F1_UJI} pada 10.500 citra uji.\n"
        "- **Data:** [Forest_Fire_Smoke_and_Non_Fire_Image_Dataset]"
        "(https://www.kaggle.com/datasets/amerzishminha/forest-fire-smoke-and-non-fire-image-dataset) "
        "oleh Amerzish Minha (Kaggle), lisensi CC0.\n"
        f"- **Ambang keyakinan:** hasil di bawah {THRESHOLD_TXT} ditampilkan sebagai \"Tidak yakin\".\n"
        "- **Keterbatasan:** kabut, awan, atau langit senja bisa terbaca sebagai asap atau api; "
        "foto berisi api dan asap sekaligus masuk ke salah satunya; foto di luar konteks hutan "
        "tetap dipaksa masuk ke salah satu kelas."
    )
st.warning("FireVision hanya **alat bantu pemantauan** dan **tidak menggantikan** sistem peringatan resmi "
           "maupun petugas berwenang.")
