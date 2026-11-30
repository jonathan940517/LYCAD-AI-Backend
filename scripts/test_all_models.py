from pathlib import Path
import sys
import gc
import json

import torch
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

from backend.custom_modules import register_custom_modules

register_custom_modules()


EXP_DIR = (
    BASE_DIR.parent
    / "architecture_exp"
    / "results"
    / "full_training"
)

IMAGE_PATH = (
    BASE_DIR
    / "examples"
    / "sample_cases"
    / "case_01_input.png"
)

MODELS = {
    "CXR Best": (
        BASE_DIR / "models/yolo11n_cxr_best.pt"
    ),
    "Baseline": (
        EXP_DIR / "yolo11n_baseline_e50/weights/best.pt"
    ),
    "DW": (
        EXP_DIR / "yolo11n_dw_e50/weights/best.pt"
    ),
    "SE": (
        EXP_DIR / "yolo11n_se_e50/weights/best.pt"
    ),
    "DW-SE": (
        EXP_DIR / "yolo11n_dw_se_e50/weights/best.pt"
    ),
}


def main():

    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(IMAGE_PATH)

    device = 0 if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("LYCAD All Models Inference Test")
    print("=" * 60)

    print("Image:", IMAGE_PATH)
    print("Device:", device)

    summary = {}

    for name, weight in MODELS.items():

        print("\n" + "=" * 60)
        print("Model:", name)
        print("=" * 60)

        model = None
        result = None

        try:

            model = YOLO(str(weight))

            # Warm-up
            model.predict(
                source=str(IMAGE_PATH),
                imgsz=640,
                conf=0.25,
                iou=0.5,
                max_det=100,
                device=device,
                verbose=False,
                save=False
            )

            # Actual prediction
            result = model.predict(
                source=str(IMAGE_PATH),
                imgsz=640,
                conf=0.25,
                iou=0.5,
                max_det=100,
                device=device,
                verbose=False,
                save=False
            )[0]

            detections = []

            for box in result.boxes:

                class_id = int(box.cls.item())

                confidence = float(box.conf.item())

                coords = box.xyxy[0].tolist()

                detections.append({
                    "class_id": class_id,
                    "class_name": model.names[class_id],
                    "confidence": round(confidence, 4),
                    "bbox": {
                        "x_min": round(coords[0], 2),
                        "y_min": round(coords[1], 2),
                        "x_max": round(coords[2], 2),
                        "y_max": round(coords[3], 2)
                    }
                })

            speed = {
                "preprocess_ms": round(
                    result.speed["preprocess"], 3
                ),
                "inference_ms": round(
                    result.speed["inference"], 3
                ),
                "postprocess_ms": round(
                    result.speed["postprocess"], 3
                ),
                "total_ms": round(
                    sum(result.speed.values()), 3
                )
            }

            print("Prediction: SUCCESS")

            print("Detection Count:", len(detections))

            print(
                "Detections:",
                json.dumps(
                    detections,
                    indent=4,
                    ensure_ascii=False
                )
            )

            print(
                "Speed:",
                json.dumps(speed, indent=4)
            )

            summary[name] = {
                "status": "PASS",
                "detection_count": len(detections),
                "inference_ms": speed["inference_ms"],
                "total_ms": speed["total_ms"]
            }

        except Exception as e:

            print("Prediction: FAILED")
            print("Error Type:", type(e).__name__)
            print("Error:", str(e))

            summary[name] = {
                "status": "FAILED"
            }

        finally:

            del result
            del model

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("Inference Test Summary")
    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()