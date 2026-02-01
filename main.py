from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os

from ai_inference import analyze_folder

app = FastAPI(title="Basirah AI Service")

# =========================
# Request Schema
# =========================
class AnalyzeRequest(BaseModel):
    frames_path: str
    test_id: str  # نحتاجه لاحقًا مع Node.js (ليس للذكاء نفسه)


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
# Run AI Inference
# =========================
@app.post("/analyze")
def analyze(data: AnalyzeRequest):
    frames_path = data.frames_path

    if not os.path.exists(frames_path):
        raise HTTPException(
            status_code=400,
            detail=f"Frames path not found: {frames_path}"
        )

    try:
        # ✅ نمرّر المسار فقط (positional)
        result = analyze_folder(frames_path)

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
