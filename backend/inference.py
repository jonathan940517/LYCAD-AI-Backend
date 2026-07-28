from pathlib import Path
import json
from typing import List, Dict, Any

from PIL import Image
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "yolo11n_cxr_best.pt"
CLASS_NAMES_PATH = Path(__file__).resolve().parent / "class_names.json"

IMG_SIZE = 640


class CXRDetector:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        if not CLASS_NAMES_PATH.exists():
            raise FileNotFoundError(f"Class names not found: {CLASS_NAMES_PATH}")

        self.model = YOLO(str(MODEL_PATH))

        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            self.class_names = json.load(f)

    def predict(self, image_path: str, conf: float = 0.25) -> Dict[str, Any]:
        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        with Image.open(image_path) as img:
            width, height = img.size

        results = self.model.predict(
            source=str(image_path),
            imgsz=IMG_SIZE,
            conf=conf,
            iou=0.5,
            max_det=100,
            verbose=False
        )

        result = results[0]
        detections: List[Dict[str, Any]] = []

        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            for box, score, cls_id in zip(boxes, scores, classes):
                class_id = int(cls_id)

                if class_id < 0 or class_id > 13:
                    continue

                x_min, y_min, x_max, y_max = box.tolist()

                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": self.class_names.get(str(class_id), str(class_id)),
                        "confidence": round(float(score), 4),
                        "bbox": {
                            "x_min": round(float(x_min), 2),
                            "y_min": round(float(y_min), 2),
                            "x_max": round(float(x_max), 2),
                            "y_max": round(float(y_max), 2)
                        }
                    }
                )

        return {
            "image_width": width,
            "image_height": height,
            "detections": detections
        }


detector = CXRDetector()