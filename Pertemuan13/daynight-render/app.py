import os
import numpy as np
import cv2
from flask import Flask, request, render_template_string
from skimage.feature import hog

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_w = np.load(os.path.join(BASE_DIR, "model_weights.npz"))
W1 = _w["W1"].astype(np.float32)
b1 = _w["b1"].astype(np.float32)
W2 = _w["W2"].astype(np.float32)
b2 = _w["b2"].astype(np.float32)
W3 = _w["W3"].astype(np.float32)
b3 = _w["b3"].astype(np.float32)
MEAN = _w["scaler_mean"].astype(np.float32)
SCALE = _w["scaler_scale"].astype(np.float32)

PAGE = """<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Day vs Night Classifier</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 560px; margin: 48px auto; padding: 0 16px; color: #1f2937; }
    .card { border: 1px solid #e5e7eb; border-radius: 12px; padding: 24px; }
    h1 { font-size: 1.4rem; margin-top: 0; }
    input[type=file] { margin: 12px 0; }
    button { background: #2563eb; color: #fff; border: 0; border-radius: 8px; padding: 10px 18px; cursor: pointer; font-size: 1rem; }
    .result { font-size: 1.2rem; font-weight: 600; margin: 16px 0; }
    a { color: #2563eb; }
    .muted { color: #6b7280; font-size: .9rem; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Day vs Night Classifier</h1>
    <p class="muted">Unggah citra siang atau malam (JPG/PNG, maks. 5 MB).</p>
    <form action="/predict" method="post" enctype="multipart/form-data">
      <input type="file" name="file" accept="image/*" required><br>
      <button type="submit">Prediksi</button>
    </form>
  </div>
</body>
</html>"""


def predict_proba(x_scaled):
    h1 = np.maximum(0, x_scaled @ W1 + b1)
    h2 = np.maximum(0, h1 @ W2 + b2)
    z = (h2 @ W3 + b3).ravel()
    return 1 / (1 + np.exp(-z))


def preprocess_image(image_bytes):
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("File bukan gambar yang valid")
    img = cv2.resize(img, (256, 256))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    feat = hog(gray, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys",
               visualize=False, feature_vector=True).astype(np.float32)
    x = (feat.reshape(1, -1) - MEAN) / SCALE
    return x.astype(np.float32)


@app.route("/", methods=["GET"])
def home():
    return PAGE


@app.route("/health", methods=["GET"])
def health():
    return "ok", 200


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "File tidak ditemukan", 400
    file = request.files["file"]
    if not file or file.filename == "":
        return "Pilih gambar terlebih dahulu", 400
    try:
        x = preprocess_image(file.read())
        prob = float(predict_proba(x)[0])
    except Exception:
        return "Gagal memproses gambar. Pastikan file adalah citra JPG/PNG yang valid.", 400

    label = "Day (Siang)" if prob > 0.5 else "Night (Malam)"
    return render_template_string(
        """<!doctype html><html lang="id"><head><meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Hasil Prediksi</title>
        <style>body{font-family:system-ui,sans-serif;max-width:560px;margin:48px auto;padding:0 16px;color:#1f2937}
        .card{border:1px solid #e5e7eb;border-radius:12px;padding:24px}
        .result{font-size:1.2rem;font-weight:600;margin:16px 0}
        a{color:#2563eb}</style></head>
        <body><div class="card"><h1>Hasil Prediksi</h1>
        <p class="result">{{ label }}</p>
        <p>Probabilitas <b>day</b>: {{ prob_pct }}</p>
        <p><a href="/">&larr; Prediksi gambar lain</a></p></div></body></html>""",
        label=label,
        prob_pct=f"{prob:.1%}",
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    app.run(host="0.0.0.0", port=port)
