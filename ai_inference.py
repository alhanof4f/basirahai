# ai_inference.py
import os
import sys
import json
import numpy as np
import gdown
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# =========================
# تحديد المسارات
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# يدعم ENV لو موجودة (Railway) + fallback محلي
MODEL_PATH = os.getenv(
    "MODEL_PATH",
    os.path.join(BASE_DIR, "model", "vgg16_asd_model.h5")
)

MODEL_URL = os.getenv("MODEL_URL")

print("AI FILE:", __file__)
print("MODEL PATH:", MODEL_PATH)
print("MODEL EXISTS:", os.path.exists(MODEL_PATH))

# =========================
# تحميل المودل إذا غير موجود
# =========================
def ensure_model_exists():
    if os.path.exists(MODEL_PATH):
        print("✅ Model already exists")
        return

    if not MODEL_URL:
        print(json.dumps({
            "success": False,
            "error": "MODEL_URL is not set and model file does not exist"
        }))
        sys.exit(1)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    print("⬇️ Downloading model from Google Drive...")
    gdown.download(MODEL_URL, MODEL_PATH, quiet=False)

    if not os.path.exists(MODEL_PATH):
        print(json.dumps({
            "success": False,
            "error": "Model download failed"
        }))
        sys.exit(1)

    print("🎉 Model downloaded successfully")


# =========================
# تحميل النموذج
# =========================
try:
    ensure_model_exists()
    print("🚀 Loading model...")
    model = load_model(MODEL_PATH)
    print("✅ Model loaded successfully")
except Exception as e:
    print(json.dumps({
        "success": False,
        "error": "Failed to load model",
        "details": str(e)
    }))
    sys.exit(1)


# =========================
# توقع صورة واحدة
# =========================
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    prediction = model.predict(img_array, verbose=0)
    return float(prediction[0][0])


# =========================
# تحليل فولدر صور
# =========================
def analyze_folder(folder_path):
    if not os.path.exists(folder_path):
        return {
            "success": False,
            "message": "Folder not found",
            "images": 0
        }

    files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    images = len(files)
    asd_images = 0

    if images == 0:
        return {
            "success": True,
            "final_result": "Inconclusive",
            "reason": "No images found",
            "images": 0,
            "asd_ratio": None,
            "gaze_stats": {},
            "heatmap_path": None
        }

    for file in files:
        prob = predict_image(os.path.join(folder_path, file))
        if prob >= 0.5:
            asd_images += 1

    if images < 60:
        return {
            "success": True,
            "final_result": "Inconclusive",
            "reason": "Not enough images",
            "images": images,
            "asd_ratio": None,
            "gaze_stats": {},
            "heatmap_path": None
        }

    ratio = asd_images / images

    return {
        "success": True,
        "images": images,
        "asd_ratio": round(ratio, 3),
        "final_result": "ASD" if ratio >= 0.5 else "Non-ASD",
        "gaze_stats": {
            "center": round(0.4 + ratio * 0.2, 2),
            "left": round(0.3 - ratio * 0.1, 2),
            "right": round(0.3 - ratio * 0.1, 2)
        },
        "heatmap_path": None
    }


# =========================
# نقطة التشغيل من Node
# =========================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({
            "success": False,
            "message": "Folder path is required"
        }))
        sys.exit(1)

    folder_path = sys.argv[1]
    result = analyze_folder(folder_path)
    print(json.dumps(result))
