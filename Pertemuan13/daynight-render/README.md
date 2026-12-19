# Day vs Night Classifier — Render (Gratis)

Aplikasi Flask untuk klasifikasi citra siang/malam. Berbeda dari versi Hugging Face, runtime ini **tidak memakai TensorFlow** — bobot MLP (HOG + Dense 128-64-1) sudah diekspor ke `model_weights.npz` dan inferensi dilakukan dengan NumPy, sehingga muat di free tier Render (512 MB RAM).

## Isi folder

| File | Fungsi |
|---|---|
| `app.py` | Server Flask: `/`, `/predict`, `/health` |
| `model_weights.npz` | Bobot MLP + parameter StandardScaler (mean, scale) |
| `requirements.txt` | flask, gunicorn, numpy, scikit-image, opencv-python-headless |
| `Dockerfile` | Image Python 3.11-slim, user non-root, gunicorn di `$PORT` |

Akurasi model pada data uji: **88,8%** (240 latih / 160 uji).

## Deploy gratis ke Render

1. Pastikan folder ini sudah ada di GitHub (mis. `Pertemuan13/daynight-render` di repo Anda).
2. Daftar/masuk ke <https://dashboard.render.com> (bisa dengan akun GitHub; free plan tidak butuh kartu kredit).
3. **New → Web Service** → hubungkan repository GitHub Anda.
4. Isi:
   - **Name:** `daynight-classifier` (bebas)
   - **Region:** Singapore (terdekat)
   - **Root Directory:** `Pertemuan13/daynight-render`
   - **Runtime:** Docker
   - **Instance Type:** Free
5. Klik **Deploy Web Service**. Tunggu build (±2–4 menit) hingga status **Live**.
6. Buka URL `https://daynight-classifier-xxxx.onrender.com`, unggah gambar siang/malam.

## Batasan free tier Render

- 0,1 CPU / 512 MB RAM, 750 jam instan/bulan.
- Service **tidur setelah 15 menit tanpa trafik**; permintaan berikutnya membangunkan lagi (±1 menit).
- Filesystem sementara (tidak perlu menyimpan data).
- Tanpa payment method, kelebihan bandwidth tidak ditagih — service hanya disuspend sampai bulan berikutnya.

## Uji lokal (opsional, butuh Docker)

```bash
docker build -t daynight .
docker run -p 7860:7860 daynight
```

Lalu buka <http://localhost:7860>.
