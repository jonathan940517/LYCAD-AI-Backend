from pathlib import Path
from ultralytics import YOLO
import ultralytics
import gc
import torch
import json
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from backend.custom_modules import register_custom_modules

register_custom_modules()

BASE_DIR = Path(__file__).resolve().parents[1]

EXP_DIR = (
    BASE_DIR.parent
    / "architecture_exp"
    / "results"
    / "full_training"
)

CLASS_FILE = BASE_DIR / "backend" / "class_names.json"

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

    print("=" * 60)
    print("LYCAD Model Compatibility Check")
    print("=" * 60)

    print("Ultralytics:", ultralytics.__version__)
    print("Source:", ultralytics.__file__)
    print("CUDA:", torch.cuda.is_available())

    with CLASS_FILE.open("r", encoding="utf-8-sig") as f:
        expected_names = json.load(f)

    if isinstance(expected_names, list):
        expected_names = dict(enumerate(expected_names))
    else:
        expected_names = {
            int(k): v for k, v in expected_names.items()
        }

    summary = {}

    for name, weight in MODELS.items():

        print("\n" + "=" * 60)
        print("Model:", name)
        print("=" * 60)

        model = None

        try:

            if not weight.is_file():
                raise FileNotFoundError(weight)

            print("Weight:", weight)

            model = YOLO(str(weight))

            print("Load: SUCCESS")
            print("Task:", model.task)
            print("Classes:", len(model.names))
            print("Class Names:", model.names)

            actual_names = {
                int(k): v for k, v in model.names.items()
            }

            class_match = actual_names == expected_names

            print("Class Mapping Match:", class_match)

            model.info(imgsz=640)

            custom_layers = [
                (i, type(layer).__name__)
                for i, layer in enumerate(model.model.model)
                if type(layer).__name__ in {
                    "SCDown", "C3k2SE"
                }
            ]

            print("Custom Layers:", custom_layers)

            if model.task != "detect":
                raise ValueError("Unexpected model task")

            if not class_match:
                raise ValueError("Class mapping mismatch")

            summary[name] = "PASS"

        except Exception as e:

            print("Check: FAILED")
            print("Error Type:", type(e).__name__)
            print("Error:", str(e))

            summary[name] = "FAILED"

        finally:

            del model
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("Compatibility Summary")
    print("=" * 60)

    for name, status in summary.items():
        print(f"{name:15s}: {status}")


if __name__ == "__main__":
    main()