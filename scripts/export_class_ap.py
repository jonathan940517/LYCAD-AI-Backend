from pathlib import Path
import json
import math
import argparse
import sys
import gc

import torch
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

from backend.custom_modules import register_custom_modules

register_custom_modules()


MODEL_IDS = [
    "yolo11n_cxr_best",
    "yolo11n_baseline",
    "yolo11n_dw",
    "yolo11n_se",
    "yolo11n_dw_se"
]


DATA_PATH = (
    BASE_DIR.parent
    / "datasets"
    / "cxr_unified_external_yolo"
    / "data.yaml"
)


VALIDATION_SETTINGS = {
    "split": "val",
    "imgsz": 640,
    "batch": 8,
    "conf": 0.001,
    "iou": 0.7,
    "max_det": 300
}


def to_number(value):

    try:
        value = float(value)

        return value if math.isfinite(value) else None

    except (TypeError, ValueError):
        return None


def export_class_ap(model_id):

    model_path = BASE_DIR / "models" / f"{model_id}.pt"

    output_dir = BASE_DIR / "metrics" / model_id

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "per_class_ap.json"

    for path in [model_path, DATA_PATH]:

        if not path.is_file():
            raise FileNotFoundError(path)

    print("\n" + "=" * 60)
    print("Model:", model_id)
    print("=" * 60)

    print("Weight:", model_path)
    print("Dataset:", DATA_PATH)

    device = 0 if torch.cuda.is_available() else "cpu"

    # 1. Load model

    model = YOLO(str(model_path))

    metrics = None

    try:

        # 2. Validate model

        metrics = model.val(
            data=str(DATA_PATH),

            **VALIDATION_SETTINGS,

            device=device,
            workers=0,
            plots=False,
            augment=False,
            verbose=True,

            project=str(
                BASE_DIR.parent / "outputs"
            ),

            name=f"backend_validation_{model_id}"
        )

        # 3. Extract per-class AP

        box = metrics.box

        class_indices = {
            int(class_id): index

            for index, class_id in enumerate(
                box.ap_class_index
            )
        }

        per_class_ap = []

        for class_id, class_name in model.names.items():

            class_id = int(class_id)

            index = class_indices.get(class_id)

            if index is None:

                ap50 = None
                ap50_95 = None

            else:

                ap50 = to_number(box.ap50[index])

                ap50_95 = to_number(box.ap[index])

            per_class_ap.append({
                "class_id": class_id,
                "class_name": class_name,

                "ap50": (
                    round(ap50, 6)
                    if ap50 is not None else None
                ),

                "ap50_95": (
                    round(ap50_95, 6)
                    if ap50_95 is not None else None
                )
            })

        # 4. Organize validation results

        output = {
            "model_id": model_id,

            "source": "best.pt validation",

            "validation_settings": {
                **VALIDATION_SETTINGS
            },

            "overall_metrics": {
                "precision": to_number(box.mp),
                "recall": to_number(box.mr),
                "map50": to_number(box.map50),
                "map50_95": to_number(box.map)
            },

            "classes": per_class_ap
        }

        # 5. Check class count

        if len(per_class_ap) != 14:

            raise ValueError(
                f"Expected 14 classes, "
                f"found {len(per_class_ap)}"
            )

        # 6. Export JSON

        with output_path.open(
            "w", encoding="utf-8"
        ) as f:

            json.dump(
                output,
                f,
                ensure_ascii=False,
                indent=4,
                allow_nan=False
            )

        print("\nExport: SUCCESS")

        print("Output:", output_path)

        print("Number of classes:", len(per_class_ap))

        print("\nOverall metrics:")

        print(json.dumps(
            output["overall_metrics"],
            indent=4
        ))

        print("\nPer-class AP:")

        for item in per_class_ap:

            print(
                item["class_name"],
                "AP50:", item["ap50"],
                "AP50-95:", item["ap50_95"]
            )

        return {
            "status": "PASS",
            "num_classes": len(per_class_ap),
            **output["overall_metrics"]
        }

    finally:

        del metrics
        del model

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["all", *MODEL_IDS],
        default="all"
    )

    args = parser.parse_args()

    if args.model == "all":

        selected_models = [
            model_id
            for model_id in MODEL_IDS
            if model_id != "yolo11n_cxr_best"
        ]

    else:

        selected_models = [args.model]

    summary = {}

    for model_id in selected_models:

        try:

            summary[model_id] = export_class_ap(
                model_id
            )

        except Exception as e:

            print("Export: FAILED")

            print(
                "Error:",
                type(e).__name__,
                str(e)
            )

            summary[model_id] = {
                "status": "FAILED",
                "error": str(e)
            }

    print("\n" + "=" * 60)
    print("Validation Export Summary")
    print("=" * 60)

    print(json.dumps(
        summary,
        indent=4,
        ensure_ascii=False
    ))

    if any(
        item["status"] != "PASS"
        for item in summary.values()
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()