import numpy as np
import streamlit as st
import tensorflow as tf
from huggingface_hub import hf_hub_download
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

REPO_ID = "peaas/FireVision"
MODEL_FILE = "FireVision.keras"
MAX_MB = 20
# Urutan sama dengan train_iterator.class_indices di notebook
CLASS_NAMES = ["Smoke", "fire", "non fire"]

st.set_page_config(page_title="FireVision", page_icon="🔥")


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


# ---------------- Sidebar: informasi ----------------
with st.sidebar:
    st.header("ℹ️ Informasi")
    st.markdown(
        "**Sumber data:** [Forest Fire, Smoke and Non-Fire Image Dataset]"
        "(https://www.kaggle.com/datasets/amerzishminha/forest-fire-smoke-and-non-fire-image-dataset) "
        "oleh amerzishminha (Kaggle)."
    )
    st.markdown(
        "**Keterbatasan model:**\n"
        "- Dilatih hanya pada foto lokasi hutan; foto di luar konteks tetap "
        "akan dipaksa masuk ke salah satu dari 3 kelas.\n"
        "- Kabut, awan, atau cahaya senja dapat tertukar dengan asap atau api.\n"
        "- Foto yang berisi api dan asap sekaligus akan dimasukkan ke salah satunya saja."
    )
    st.warning(
        "Aplikasi ini hanya **alat bantu pemantauan** dan tidak menggantikan "
        "sistem peringatan resmi maupun petugas berwenang."
    )

# ---------------- Halaman utama ----------------
st.title("🔥 FireVision")
st.write("Klasifikasi foto lokasi hutan: **fire** (api), **Smoke** (asap), atau **non fire** (bukan api).")

model = load_model()

file = st.file_uploader("Unggah foto (JPG atau PNG)", type=["jpg", "jpeg", "png"])

if file is None:
    st.info("Belum ada gambar. Silakan unggah foto lokasi hutan terlebih dahulu.")
elif file.size > MAX_MB * 1024 * 1024:
    st.warning(f"Ukuran berkas melebihi {MAX_MB} MB. Silakan kompres atau perkecil foto terlebih dahulu.")
else:
    try:
        image = Image.open(file).convert("RGB")  # RGBA / grayscale -> RGB
    except (OSError, Image.DecompressionBombError):
        st.error("Berkas tidak dapat dibaca sebagai gambar JPG/PNG yang valid, atau resolusinya terlalu besar.")
    else:
        preview = image.copy()
        preview.thumbnail((1024, 1024))  # pratinjau diperkecil agar ringan
        st.image(preview, caption="Pratinjau gambar")

        hasil = predict(image, model)
        label, skor = hasil[0]
        st.subheader(f"Hasil: {label}")
        st.write(f"Peluang: **{skor:.1%}**")
        st.write("Peluang setiap kelas:")
        for nama, p in hasil:
            st.progress(float(p), text=f"{nama}: {p:.1%}")
