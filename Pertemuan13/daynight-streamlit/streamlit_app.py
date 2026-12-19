from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from skimage.feature import hog

BASE_DIR = Path(__file__).resolve().parent
MAX_BYTES = 5 * 1024 * 1024  # 5 MB


@st.cache_resource
def load_model():
    w = np.load(BASE_DIR / "model_weights.npz")
    return {
        "W1": w["W1"].astype(np.float32), "b1": w["b1"].astype(np.float32),
        "W2": w["W2"].astype(np.float32), "b2": w["b2"].astype(np.float32),
        "W3": w["W3"].astype(np.float32), "b3": w["b3"].astype(np.float32),
        "mean": w["scaler_mean"].astype(np.float32),
        "scale": w["scaler_scale"].astype(np.float32),
    }


def predict_proba(x_scaled, w):
    h1 = np.maximum(0, x_scaled @ w["W1"] + w["b1"])
    h2 = np.maximum(0, h1 @ w["W2"] + w["b2"])
    z = (h2 @ w["W3"] + w["b3"]).ravel()
    return 1 / (1 + np.exp(-z))


def preprocess_image(image_bytes, w):
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("File bukan gambar yang valid")
    img = cv2.resize(img, (256, 256))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    feat = hog(gray, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys",
               visualize=False, feature_vector=True).astype(np.float32)
    x = (feat.reshape(1, -1) - w["mean"]) / w["scale"]
    return x.astype(np.float32)


def main():
    st.set_page_config(page_title="Day vs Night Classifier", page_icon="🌗", layout="centered")
    st.title("Day vs Night Classifier")
    st.caption("Klasifikasi citra siang/malam dengan HOG + MLP (inferensi NumPy).")

    w = load_model()
    uploaded = st.file_uploader("Unggah citra siang atau malam (JPG/PNG, maks. 5 MB)", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        return

    data = uploaded.getvalue()
    st.image(data, caption=uploaded.name)
    if len(data) > MAX_BYTES:
        st.error("Ukuran gambar melebihi 5 MB.")
        return
    try:
        x = preprocess_image(data, w)
        prob = float(predict_proba(x, w)[0])
    except Exception:
        st.error("Gagal memproses gambar. Pastikan file adalah citra JPG/PNG yang valid.")
        return

    label = "Day (Siang)" if prob > 0.5 else "Night (Malam)"
    st.subheader(f"Hasil: {label}")
    st.metric("Probabilitas day", f"{prob:.1%}")
    st.progress(min(max(prob, 0.0), 1.0))


if __name__ == "__main__":
    main()
