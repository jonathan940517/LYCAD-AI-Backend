from pathlib import Path
import json
from threading import Lock
from typing import List, Dict, Any

from PIL import Image
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "yolo11n_cxr_best.pt"

CLASS_NAMES_PATH = (
    Path(__file__).resolve().parent / "class_names.json"
)

MODEL_ID = "yolo11n_cxr_best"

IMG_SIZE = 640

DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.5
DEFAULT_MAX_DET = 100


class CXRDetector:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        if not CLASS_NAMES_PATH.exists():
            raise FileNotFoundError(
                f"Class names not found: {CLASS_NAMES_PATH}"
            )

        self.model = YOLO(str(MODEL_PATH))

        self.model_id = MODEL_ID

        self.model_path = MODEL_PATH

        self.lock = Lock()

        with open(
            CLASS_NAMES_PATH,
            "r",
            encoding="utf-8"
        ) as f:
            self.class_names = json.load(f)


    def get_model_info(self) -> Dict[str, Any]:

        return {
            "model_id": self.model_id,
            "model_name": "YOLO11n CXR Best",
            "architecture": "YOLO11n",
            "task": "detect",
            "image_size": IMG_SIZE,
            "num_classes": len(self.class_names),
            "model_size_mib": round(
                self.model_path.stat().st_size / (1024 ** 2),
                2
            ),
            "loaded": True
        }


    def predict(
        self,
        image_path: str,
        conf: float = DEFAULT_CONF,
        iou: float = DEFAULT_IOU,
        max_det: int = DEFAULT_MAX_DET
    ) -> Dict[str, Any]:

        image_path = Path(image_path)

        # Check image path

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        # Validate inference parameters

        if not 0.0 <= conf <= 1.0:
            raise ValueError(
                "Confidence must be between 0 and 1."
            )

        if not 0.0 <= iou <= 1.0:
            raise ValueError(
                "IoU must be between 0 and 1."
            )

        if not isinstance(max_det, int) or not 1 <= max_det <= 100:
            raise ValueError(
                "Max detection must be between 1 and 100."
            )

        # Get original image size

        with Image.open(image_path) as img:
            width, height = img.size

        # Run model inference

        with self.lock:

            results = self.model.predict(
                source=str(image_path),
                imgsz=IMG_SIZE,
                conf=conf,
                iou=iou,
                max_det=max_det,
                verbose=False
            )

            result = results[0]

            detections: List[Dict[str, Any]] = []

            # Get bounding boxes

            if result.boxes is not None and len(result.boxes) > 0:

                boxes = result.boxes.xyxy.cpu().numpy()

                scores = result.boxes.conf.cpu().numpy()

                classes = result.boxes.cls.cpu().numpy()

                for box, score, cls_id in zip(
                    boxes, scores, classes
                ):

                    class_id = int(cls_id)

                    if class_id < 0 or class_id > 13:
                        continue

                    x_min, y_min, x_max, y_max = box.tolist()

                    detections.append({
                        "class_id": class_id,

                        "class_name": self.class_names.get(
                            str(class_id),
                            str(class_id)
                        ),

                        "confidence": round(float(score), 4),

                        "bbox": {
                            "x_min": round(float(x_min), 2),
                            "y_min": round(float(y_min), 2),
                            "x_max": round(float(x_max), 2),
                            "y_max": round(float(y_max), 2)
                        }
                    })

            # Get real inference speed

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

        # Return prediction results

        return {
            "image_width": width,
            "image_height": height,

            "detections": detections,

            "model_id": self.model_id,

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