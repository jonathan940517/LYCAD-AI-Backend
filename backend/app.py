from pathlib import Path
from typing import Optional
import shutil
import uuid
import logging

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

API_VERSION = "2.1.0"

logger = logging.getLogger(__name__)


app = FastAPI(
    title="LYCAD Chest X-ray Detection API",
    description=(
        "Chest X-ray abnormality detection, "
        "active model switching, inference configuration "
        "and training metrics API."
    ),
    version=API_VERSION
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

class ModelActivate(BaseModel):

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(
        min_length=1
    )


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

    with detector.lock:

        return {
            "status": "online",
            "version": API_VERSION,
            "model_id": detector.model_id,
            "model_loaded": detector.model is not None
        }


# ==================================================
# Model management API
# ==================================================

# Get all available models

@app.get("/api/models")
def get_models():

    with detector.lock:

        return model_manager.get_models()


# Get the currently active model

@app.get("/api/models/active")
def get_active_model():

    with detector.lock:

        return model_manager.get_active_model()


# Activate an official model

@app.post("/api/models/activate")
def activate_model(request: ModelActivate):

    try:

        return model_manager.activate_model(
            request.model_id
        )

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail="Model not found."
        )

    except FileNotFoundError:

        raise HTTPException(
            status_code=404,
            detail="Model weight not found."
        )

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception:

        logger.exception("Model activation failed.")

        raise HTTPException(
            status_code=500,
            detail=(
                "Model activation failed. "
                "The current model has been retained."
            )
        )


# Get detailed model information

@app.get("/api/models/{model_id}")
def get_model(model_id: str):

    try:

        with detector.lock:

            return model_manager.get_model(
                model_id
            )

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail="Model not found."
        )


# ==================================================
# Training and validation metrics API
# ==================================================

# Get model training and validation metrics

@app.get("/api/metrics/{model_id}")
def get_metrics(model_id: str):

    try:

        return metrics_manager.get_metrics(
            model_id
        )

    except (KeyError, FileNotFoundError):

        raise HTTPException(
            status_code=404,
            detail="Model metrics not found."
        )


# Get model training curve images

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

# Get the current official configuration

@app.get("/api/config")
def get_config():

    return config_manager.get_config()


# Update inference parameters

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


# Restore default inference parameters
# without changing the active model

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

    # Validate image format

    if file_ext not in [
        ".png",
        ".jpg",
        ".jpeg"
    ]:

        file.file.close()

        return {
            "success": False,
            "error": (
                "Only PNG, JPG, JPEG files "
                "are supported."
            )
        }

    # Generate a temporary unique filename

    save_name = f"{uuid.uuid4().hex}{file_ext}"

    save_path = UPLOAD_DIR / save_name

    try:

        # Save uploaded image temporarily

        with open(save_path, "wb") as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )

        # Prevent model or configuration changes
        # during inference.

        with detector.lock:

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

            # Execute inference using the active model

            result = detector.predict(
                str(save_path),
                conf=actual_conf,
                iou=actual_iou,
                max_det=actual_max_det
            )

        # Preserve original API response format

        return {
            "success": True,
            "filename": filename,
            "confidence_threshold": actual_conf,
            "result": result
        }

    except Exception:

        logger.exception("Image prediction failed.")

        return {
            "success": False,
            "error": "Image prediction failed."
        }

    finally:

        # Close uploaded file

        file.file.close()

        # Remove temporary medical image

        save_path.unlink(missing_ok=True)
