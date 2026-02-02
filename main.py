from fastapi import FastAPI, UploadFile, File, HTTPException
from typing import List, Optional
import os
import shutil
import uuid

from ai_inference import analyze_folder

app = FastAPI(title="Basirah AI Service")

TEMP_DIR = "/tmp/basirah_frames"


# =========================
# Health Check
# =========================
@app.get("/")
def root():
    return {
        "status": "ok",
        "service": "Basirah AI",
    }


# =========================
# Run AI Inference (FILES)
# =========================
@app.post("/analyze")
async def analyze(
    frames: List[UploadFile] = File(...),
    test_id: Optional[str] = None,
):
    if not frames or len(frames) == 0:
        raise HTTPException(
            status_code=400,
            detail="No frames uploaded"
        )

    # مجلد مؤقت لكل طلب
    request_id = test_id or str(uuid.uuid4())
    frames_dir = os.path.join(TEMP_DIR, request_id)

    try:
        os.makedirs(frames_dir, exist_ok=True)

        # حفظ الفريمات
        for frame in frames:
            file_path = os.path.join(frames_dir, frame.filename)
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(frame.file, buffer)

        # تشغيل الذكاء الاصطناعي
        result = analyze_folder(frames_dir)

        return {
            "success": True,
            "result": result
        }

    except Exception as e:
        print("AI ERROR:", e)
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        # تنظيف الملفات
        if os.path.exists(frames_dir):
            shutil.rmtree(frames_dir, ignore_errors=True)
