from pathlib import Path
from typing import Optional
import shutil
import uuid

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Query,
    HTTPException
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from pydantic import BaseModel, Field, ConfigDict

from backend.inference import detector
from backend.model_manager import model_manager
from backend.metrics_manager import metrics_manager
from backend.config_manager import config_manager


# ==================================================
# Application settings
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(exist_ok=True)


app = FastAPI(
    title="LYCAD Chest X-ray Detection API",
    description=(
        "Chest X-ray abnormality detection, "
        "model management and training metrics API."
    ),
    version="2.0.0"
)


# ==================================================
# CORS
# ==================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==================================================
# Request schemas
# ==================================================

class ConfigUpdate(BaseModel):

    model_config = ConfigDict(extra="forbid")

    model_id: Optional[str] = None

    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0
    )

    iou: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0
    )

    max_det: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        strict=True
    )


# ==================================================
# Basic API
# ==================================================

@app.get("/")
def root():

    return {
        "message": (
            "LYCAD Chest X-ray Detection API is running."
        ),
        "endpoint": "POST /predict"
    }


@app.get("/health")
def health():

    return {
        "status": "online",
        "version": "2.0.0",
        "model_id": detector.model_id,
        "model_loaded": detector.model is not None
    }


# ==================================================
# Model management API
# ==================================================

@app.get("/api/models")
def get_models():

    return model_manager.get_models()


@app.get("/api/models/active")
def get_active_model():

    return model_manager.get_active_model()


@app.get("/api/models/{model_id}")
def get_model(model_id: str):

    try:

        return model_manager.get_model(model_id)

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail="Model not found."
        )


# ==================================================
# Training and validation metrics API
# ==================================================

@app.get("/api/metrics/{model_id}")
def get_metrics(model_id: str):

    try:

        return metrics_manager.get_metrics(model_id)

    except (KeyError, FileNotFoundError):

        raise HTTPException(
            status_code=404,
            detail="Model metrics not found."
        )


@app.get(
    "/api/metrics/{model_id}/curves/{curve_type}"
)
def get_curve(
    model_id: str,
    curve_type: str
):

    try:

        curve_path = metrics_manager.get_curve_path(
            model_id,
            curve_type
        )

        return FileResponse(
            path=curve_path,
            media_type="image/png"
        )

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail="Supported curves: f1, pr, results."
        )

    except (KeyError, FileNotFoundError):

        raise HTTPException(
            status_code=404,
            detail="Curve not found."
        )


# ==================================================
# Inference configuration API
# ==================================================

@app.get("/api/config")
def get_config():

    return config_manager.get_config()


@app.post("/update_config")
def update_config(request: ConfigUpdate):

    updates = request.model_dump(
        exclude_unset=True,
        exclude_none=True
    )

    try:

        config = config_manager.update_config(
            updates
        )

        return {
            "success": True,
            "message": "Configuration updated.",
            "config": config
        }

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )


@app.post("/api/config/reset")
def reset_config():

    config = config_manager.reset_config()

    return {
        "success": True,
        "message": "Default configuration restored.",
        "config": config
    }


# ==================================================
# Image prediction API
# ==================================================

@app.post("/predict")
def predict(
    file: UploadFile = File(...),

    conf: Optional[float] = Query(
        default=None,
        ge=0.0,
        le=1.0
    ),

    iou: Optional[float] = Query(
        default=None,
        ge=0.0,
        le=1.0
    ),

    max_det: Optional[int] = Query(
        default=None,
        ge=1,
        le=100
    )
):

    filename = file.filename or ""

    file_ext = Path(filename).suffix.lower()

    if file_ext not in [
        ".png",
        ".jpg",
        ".jpeg"
    ]:

        return {
            "success": False,
            "error": (
                "Only PNG, JPG, JPEG files "
                "are supported."
            )
        }

    save_name = f"{uuid.uuid4().hex}{file_ext}"

    save_path = UPLOAD_DIR / save_name

    try:

        # Read current official configuration

        config = config_manager.get_config()

        # Explicit request parameters take priority

        actual_conf = (
            conf
            if conf is not None
            else config["confidence"]
        )

        actual_iou = (
            iou
            if iou is not None
            else config["iou"]
        )

        actual_max_det = (
            max_det
            if max_det is not None
            else config["max_det"]
        )

        # Save uploaded image temporarily

        with open(save_path, "wb") as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )

        # Execute inference

        result = detector.predict(
            str(save_path),
            conf=actual_conf,
            iou=actual_iou,
            max_det=actual_max_det
        )

        # Preserve original response format

        return {
            "success": True,
            "filename": filename,
            "confidence_threshold": actual_conf,
            "result": result
        }

    except Exception:

        return {
            "success": False,
            "error": "Image prediction failed."
        }

    finally:

        file.file.close()

        # Remove temporary medical image

        save_path.unlink(missing_ok=True)