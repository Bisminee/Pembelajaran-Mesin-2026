# Laporan Tugas Pertemuan 13 — Deployment Model Day vs Night

## Model

Model klasifikasi citra siang/malam dilatih pada 240 citra latih dan diuji pada 160 citra uji (80 siang, 80 malam). Fitur diambil dengan HOG dari citra grayscale 256×256 (`orientations=9`, `pixels_per_cell=8×8`, `cells_per_block=2×2`, `block_norm='L2-Hys'`), lalu distandardisasi dengan `StandardScaler`. Klasifikatornya MLP dua hidden layer (128 dan 64 neuron, ReLU) dengan output sigmoid. Akurasi pada data uji: **88,8%**.

## Deployment

Aplikasi di-deploy di Streamlit Community Cloud dengan kode di `Pertemuan13/daynight-streamlit/streamlit_app.py`. Saat runtime model tidak memuat TensorFlow: bobot MLP dan parameter scaler disimpan di `model_weights.npz`, sehingga inferensi dihitung dengan NumPy dan aplikasi cukup ringan untuk free tier.

Tautan aplikasi: _(isi URL Streamlit Anda)_

## Hasil Prediksi

![Hasil prediksi](hasil-prediksi.png)

Citra `20250310_135016.jpg` diprediksi **Day (Siang)** dengan probabilitas 99,9%.

## Analisis

Foto di atas diambil malam hari, tetapi subjek dan latar depannya cukup terang (terkena flash/lampu). Karena fitur HOG terutama menangkap kontras tepi dan kecerahan lokal pada citra grayscale, model membaca area yang terang sebagai ciri siang. Ini menunjukkan keterbatasan fitur HOG tanpa informasi warna: foto malam dengan pencahayaan kuat bisa salah diklasifikasikan.

Akurasi 88,8% pada data uji menunjukkan model sudah cukup baik secara umum, tetapi masih ada kesalahan pada kasus pencahayaan campuran. Pengembangan yang bisa dilakukan: menambah fitur histogram warna/HSV, augmentasi kecerahan, atau memakai CNN.

## Kendala

Hugging Face Spaces sekarang mewajibkan paket PRO untuk membuat Docker/Gradio Space, dan Render meminta verifikasi kartu. Sebagai solusi, deployment dipindahkan ke Streamlit Community Cloud yang gratis dan tidak memerlukan kartu kredit.
