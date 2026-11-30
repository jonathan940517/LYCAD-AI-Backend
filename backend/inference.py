from pathlib import Path
from typing import List, Dict, Any
import json
import math

import numpy as np
from PIL import Image
from ultralytics import YOLO

from backend.custom_modules import register_custom_modules
from backend.config_manager import config_manager


BASE_DIR = Path(__file__).resolve().parents[1]

CLASS_NAMES_PATH = (
    BASE_DIR / "backend" / "class_names.json"
)

MODEL_ID = "yolo11n_cxr_best"

IMG_SIZE = 640

DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.5
DEFAULT_MAX_DET = 100


register_custom_modules()


class CXRDetector:

    def __init__(self):

        # Shared lock for inference, configuration
        # and model activation.

        self.lock = config_manager.lock

        self.model = None
        self.model_id = None
        self.model_path = None
        self.model_entry = None

        # Load class mapping

        with CLASS_NAMES_PATH.open(
            "r", encoding="utf-8-sig"
        ) as f:

            self.class_names = json.load(f)

        # Load the previously selected model

        config = config_manager.get_config()

        model_id = config["model_id"]

        model, entry, path = self._prepare_model(model_id)

        self.model = model
        self.model_id = model_id
        self.model_path = path
        self.model_entry = entry

        print(f"[MODEL] Loaded: {self.model_id}")

    # Prepare a new model without replacing
    # the currently active model.

    def _prepare_model(self, model_id: str):

        entry = config_manager.find_registered_model(
            model_id
        )

        if entry.get("task") != "detect":

            raise ValueError(
                "Only detection models are supported."
            )

        if entry.get("image_size") != IMG_SIZE:

            raise ValueError(
                "Unsupported model image size."
            )

        if entry.get("num_classes") != len(
            self.class_names
        ):

            raise ValueError(
                "Registry class count mismatch."
            )

        model_path = (
            BASE_DIR / entry["weight_path"]
        ).resolve()

        if not model_path.is_file():

            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        # Load trusted local model weights

        candidate = YOLO(str(model_path))

        if candidate.task != "detect":

            raise ValueError(
                "Unexpected model task."
            )

        # Check class mapping

        actual_names = {
            str(k): v
            for k, v in candidate.names.items()
        }

        if actual_names != self.class_names:

            raise ValueError(
                "Model class mapping mismatch."
            )

        # Warm-up and smoke test using a dummy image

        dummy = np.zeros(
            (IMG_SIZE, IMG_SIZE, 3),
            dtype=np.uint8
        )

        results = candidate.predict(
            source=dummy,
            imgsz=IMG_SIZE,
            conf=DEFAULT_CONF,
            iou=DEFAULT_IOU,
            max_det=DEFAULT_MAX_DET,
            verbose=False,
            save=False
        )

        if not results or results[0].boxes is None:

            raise RuntimeError(
                "Model inference test failed."
            )

        return candidate, entry, model_path

    # Activate an official model

    def activate_model(
        self,
        model_id: str
    ) -> Dict[str, Any]:

        with self.lock:

            previous_model_id = self.model_id

            # No need to reload the same model

            if model_id == previous_model_id:

                return {
                    "success": True,
                    "message": "Model is already active.",
                    "previous_model_id": previous_model_id,
                    "active_model_id": self.model_id,
                    "model_loaded": self.model is not None
                }

            # Prepare the candidate first.
            # If this fails, the current model is unchanged.

            candidate, entry, path = self._prepare_model(
                model_id
            )

            # Persist the selection before committing
            # the new in-memory model.

            config_manager.set_active_model(model_id)

            # Commit the new active model

            self.model = candidate
            self.model_id = model_id
            self.model_path = path
            self.model_entry = entry

            print(
                f"[MODEL] Switched: "
                f"{previous_model_id} -> {model_id}"
            )

            return {
                "success": True,
                "message": "Active model updated.",
                "previous_model_id": previous_model_id,
                "active_model_id": self.model_id,
                "model_loaded": True
            }

    # Get active model information

    def get_model_info(self) -> Dict[str, Any]:

        with self.lock:

            return {
                "model_id": self.model_id,

                "model_name": self.model_entry[
                    "model_name"
                ],

                "architecture": self.model_entry[
                    "architecture"
                ],

                "task": self.model_entry["task"],

                "image_size": IMG_SIZE,

                "num_classes": len(self.class_names),

                "model_size_mib": round(
                    self.model_path.stat().st_size
                    / (1024 ** 2),
                    2
                ),

                "loaded": self.model is not None
            }

    # Execute inference using the active model

    def predict(
        self,
        image_path: str,
        conf: float = DEFAULT_CONF,
        iou: float = DEFAULT_IOU,
        max_det: int = DEFAULT_MAX_DET
    ) -> Dict[str, Any]:

        image_path = Path(image_path)

        if not image_path.is_file():

            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        if not math.isfinite(conf) or not 0 <= conf <= 1:

            raise ValueError(
                "Confidence must be between 0 and 1."
            )

        if not math.isfinite(iou) or not 0 <= iou <= 1:

            raise ValueError(
                "IoU must be between 0 and 1."
            )

        if type(max_det) is not int or not 1 <= max_det <= 100:

            raise ValueError(
                "Max detection must be between 1 and 100."
            )

        # Get original image size

        with Image.open(image_path) as img:

            width, height = img.size

        # Lock prevents model switching during inference

        with self.lock:

            if self.model is None:

                raise RuntimeError("No model loaded.")

            # Capture the actual model ID

            used_model_id = self.model_id

            results = self.model.predict(
                source=str(image_path),
                imgsz=IMG_SIZE,
                conf=conf,
                iou=iou,
                max_det=max_det,
                verbose=False,
                save=False
            )

            result = results[0]

            detections: List[Dict[str, Any]] = []

            if result.boxes is not None and len(result.boxes) > 0:

                boxes = result.boxes.xyxy.cpu().numpy()

                scores = result.boxes.conf.cpu().numpy()

                classes = result.boxes.cls.cpu().numpy()

                for box, score, cls_id in zip(
                    boxes, scores, classes
                ):

                    class_id = int(cls_id)

                    if str(class_id) not in self.class_names:

                        continue

                    x_min, y_min, x_max, y_max = box.tolist()

                    detections.append({
                        "class_id": class_id,

                        "class_name": self.class_names[
                            str(class_id)
                        ],

                        "confidence": round(float(score), 4),

                        "bbox": {
                            "x_min": round(float(x_min), 2),
                            "y_min": round(float(y_min), 2),
                            "x_max": round(float(x_max), 2),
                            "y_max": round(float(y_max), 2)
                        }
                    })

            # Inference speed

            speed = result.speed or {}

            preprocess_time = float(
                speed.get("preprocess") or 0
            )

            inference_time = float(
                speed.get("inference") or 0
            )

            postprocess_time = float(
                speed.get("postprocess") or 0
            )

            return {
                "image_width": width,
                "image_height": height,

                "detections": detections,

                "model_id": used_model_id,

                "detection_count": len(detections),

                "inference_config": {
                    "confidence": conf,
                    "iou": iou,
                    "max_det": max_det,
                    "image_size": IMG_SIZE
                },

                "speed": {
                    "preprocess_ms": round(
                        preprocess_time, 3
                    ),

                    "inference_ms": round(
                        inference_time, 3
                    ),

                    "postprocess_ms": round(
                        postprocess_time, 3
                    ),

                    "total_ms": round(
                        preprocess_time
                        + inference_time
                        + postprocess_time,
                        3
                    )
                }
            }


detector = CXRDetector()