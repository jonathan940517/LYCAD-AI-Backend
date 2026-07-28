from pathlib import Path
import shutil
import uuid

from fastapi import FastAPI, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.inference import detector


BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


app = FastAPI(
    title="LYCAD Chest X-ray Detection API",
    description="Chest X-ray abnormality detection API using YOLO11n.",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "message": "LYCAD Chest X-ray Detection API is running.",
        "endpoint": "POST /predict"
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0)
):
    file_ext = Path(file.filename).suffix.lower()

    if file_ext not in [".png", ".jpg", ".jpeg"]:
        return {
            "success": False,
            "error": "Only PNG, JPG, JPEG files are supported."
        }

    save_name = f"{uuid.uuid4().hex}{file_ext}"
    save_path = UPLOAD_DIR / save_name

    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        result = detector.predict(str(save_path), conf=conf)

        return {
            "success": True,
            "filename": file.filename,
            "confidence_threshold": conf,
            "result": result
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }