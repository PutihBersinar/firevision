# 🔥 FireVision

Sistem klasifikasi citra kebakaran hutan berbasis transfer learning.

Pemantauan titik api masih banyak bergantung pada pengamatan manual dari menara pantau dan laporan masyarakat, sehingga kebakaran sering terlambat terdeteksi. FireVision membantu mengenali tanda kebakaran secara otomatis dari foto lokasi hutan dan mengklasifikasikannya ke dalam tiga kelas: **fire**, **Smoke**, dan **non fire**.

> Proyek ini merupakan bagian dari **Cyber Academy Divisi Artificial Intelligence, CPS Laboratory**.

## Demo

- Aplikasi: https://firevision-kelompok2.streamlit.app/

![Demo aplikasi](assets/demo.png)

## Dataset

| Atribut | Keterangan |
|---|---|
| Nama | Forest_Fire_Smoke_and_Non_Fire_Image_Dataset |
| Penyusun | Amerzish Minha (amerzishminha) |
| Sumber | https://www.kaggle.com/datasets/amerzishminha/forest-fire-smoke-and-non-fire-image-dataset |
| Lisensi | CC0: Public Domain |
| Tanggal akses | 4 Desember 2026 |
| Kelas | fire, Smoke, non fire |

Dataset ini digunakan sebagai **dataset alternatif** dari dataset utama (Forest Fire Image Classification Dataset, obulisainaren) sesuai Bagian 3.2 panduan. Alasan pemilihan: jumlah citranya besar (sekitar 42.900 citra), sudah tersedia pembagian folder train dan test, data uji seimbang (3.500 citra per kelas) sehingga akurasi tidak bias ke satu kelas, serta berlisensi CC0 sehingga bebas digunakan.

| Kelas | Makna |
|---|---|
| fire | Terdapat api yang terlihat pada citra |
| Smoke | Terdapat asap tanpa api yang terlihat |
| non fire | Kondisi hutan normal tanpa tanda kebakaran |

Pembagian data: train 25.919 · validation 6.479 (20% dari folder train, seed 42) · test 10.500 citra.

## Metodologi

1. **EDA**: jumlah citra per kelas, contoh citra per kelas, ringkasan ukuran citra.
2. **Preprocessing**: resize ke 224×224, normalisasi dengan `preprocess_input` MobileNetV2 (piksel ke rentang -1 sampai 1), augmentasi zoom 0,1, rotasi 15°, dan horizontal flip pada data latih.
3. **Model**: transfer learning dengan MobileNetV2 pretrained ImageNet (dibekukan), ditambah GlobalAveragePooling2D → Dropout 0,3 → Dense 128 ReLU → Dense 3 softmax.
4. **Pelatihan**: optimizer Adam, learning rate 0,001, 2 epoch, batch size 32, callback EarlyStopping (patience 3), ReduceLROnPlateau, dan ModelCheckpoint (menyimpan model dengan `val_loss` terendah).

Riwayat pelatihan:

| Epoch | Train accuracy | Val accuracy | Val loss |
|---|---|---|---|
| 1 | 97,44% | 95,72% | 0,1648 |
| 2 | 97,96% | 95,99% | 0,1551 |

Model terbaik berasal dari epoch 2. Selisih akurasi latih dan validasi sekitar 2%, sehingga tidak terlihat overfitting yang berarti.

## Hasil Evaluasi

Evaluasi pada data uji:

| Metrik | Nilai |
|---|---|
| Accuracy | **97,54%** |

| Kelas | Precision | Recall | F1-score | Jumlah data uji |
|---|---|---|---|---|
| Smoke | 0,98 | 0,98 | 0,98 | 3.500 |
| fire | 0,97 | 0,97 | 0,97 | 3.500 |
| non fire | 0,97 | 0,98 | 0,98 | 3.500 |

![Confusion Matrix](assets/confusion_matrix.png)

Kesalahan yang paling sering terjadi:

- **fire → non fire (80 citra)**: kesalahan terbanyak, sekaligus yang paling berisiko, karena kebakaran terlewat. Kemungkinan terjadi pada api yang kecil atau jauh, atau tertutup vegetasi.
- **Smoke → fire (62 citra)**: asap tebal berwarna jingga atau terkena cahaya api mudah dikira api.
- **non fire → Smoke (46 citra)**: kabut, awan, atau udara berdebu di hutan mirip dengan asap.

Kelas fire memiliki recall terendah (0,97), sehingga peningkatan kemampuan mendeteksi api kecil menjadi prioritas pengembangan berikutnya.

## Cara Menjalankan

Membutuhkan Python 3.11.

```bash
git clone https://github.com/putihbersinar/firevision.git
cd firevision
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka di `http://localhost:8501`. Model diunduh otomatis dari Hugging Face Hub saat pertama kali dijalankan.

## Struktur Repositori

```
firevision/
├── app.py              # aplikasi Streamlit
├── requirements.txt    # pustaka untuk deployment
├── README.md
├── .gitignore
├── notebooks/
│   └── nama_nim.ipynb  # EDA, pelatihan, evaluasi
└── assets/
    ├── demo.png
    └── confusion_matrix.png
```

## Keterbatasan

- Model hanya dilatih pada foto lokasi hutan; foto di luar konteks tetap akan diklasifikasikan ke salah satu dari 3 kelas.
- Tidak ada kelas khusus untuk api dan asap sekaligus; foto seperti itu dimasukkan ke salah satunya saja.
- Kabut, awan, atau cahaya senja dapat tertukar dengan asap atau api.
- Aplikasi ini hanya alat bantu pemantauan dan **tidak menggantikan** sistem peringatan resmi maupun petugas berwenang.

## Tautan Terkait

- Aplikasi Streamlit: https://firevision-kelompok2.streamlit.app/
- Repositori GitHub: https://github.com/putihbersinar/firevision
- Hugging Face Hub: https://huggingface.co/peaas/FireVision
- Postingan LinkedIn: [ISI LINK POSTINGAN]
