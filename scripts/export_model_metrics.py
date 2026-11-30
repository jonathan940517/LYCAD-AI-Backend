from pathlib import Path
import csv
import json
import hashlib
import argparse
import math
import sys
import gc

import torch
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

from backend.custom_modules import register_custom_modules

register_custom_modules()


MODELS = {
    "yolo11n_cxr_best": {
        "model_name": "YOLO11n CXR Best",
        "architecture": "YOLO11n"
    },
    "yolo11n_baseline": {
        "model_name": "YOLO11n Baseline",
        "architecture": "YOLO11n"
    },
    "yolo11n_dw": {
        "model_name": "YOLO11n DW",
        "architecture": "YOLO11n + SCDown"
    },
    "yolo11n_se": {
        "model_name": "YOLO11n SE",
        "architecture": "YOLO11n + C3k2SE"
    },
    "yolo11n_dw_se": {
        "model_name": "YOLO11n DW-SE",
        "architecture": "YOLO11n + SCDown + C3k2SE"
    }
}


METRIC_KEYS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "map50": "metrics/mAP50(B)",
    "map50_95": "metrics/mAP50-95(B)"
}


def to_number(value):

    try:
        value = float(value)

        return value if math.isfinite(value) else None

    except (TypeError, ValueError):
        return None


def export_metrics(model_id):

    model_path = BASE_DIR / "models" / f"{model_id}.pt"

    metrics_dir = BASE_DIR / "metrics" / model_id

    results_path = metrics_dir / "results.csv"

    output_path = metrics_dir / "metrics.json"

    for path in [model_path, results_path]:

        if not path.is_file():
            raise FileNotFoundError(path)

    print("\n" + "=" * 60)
    print("Model:", model_id)
    print("=" * 60)

    # 1. Load model

    model = YOLO(str(model_path))

    try:

        checkpoint = model.ckpt

        train_metrics = checkpoint.get("train_metrics", {})
        train_args = checkpoint.get("train_args", {})

        # 2. Model architecture

        layers, parameters, gradients, gflops = model.info(
            detailed=False,
            verbose=True,
            imgsz=640
        )

        # 3. Read training history

        with results_path.open(
            "r", encoding="utf-8-sig"
        ) as f:

            rows = [
                {
                    key.strip(): value
                    for key, value in row.items()
                }
                for row in csv.DictReader(f)
            ]

        if not rows:
            raise ValueError("Training history is empty")

        # 4. Find best epoch

        matched_epochs = []

        keys = list(METRIC_KEYS.values())

        for row in rows:

            matched = True

            for key in keys:

                csv_value = to_number(row.get(key))

                checkpoint_value = to_number(
                    train_metrics.get(key)
                )

                if (
                    csv_value is None
                    or checkpoint_value is None
                    or abs(
                        csv_value - checkpoint_value
                    ) >= 0.00002
                ):
                    matched = False
                    break

            if matched:
                matched_epochs.append(
                    int(float(row["epoch"]))
                )

        best_epoch = (
            matched_epochs[0]
            if len(matched_epochs) == 1
            else None
        )

        # 5. Organize metrics

        data = {
            "model_id": model_id,

            "model_name": MODELS[model_id]["model_name"],

            "architecture": MODELS[model_id]["architecture"],

            "task": model.task,

            "model_info": {
                "layers": int(layers),
                "parameters": int(parameters),
                "gflops": round(float(gflops), 2),

                "model_size_mib": round(
                    model_path.stat().st_size / (1024 ** 2),
                    2
                ),

                "image_size": train_args.get("imgsz"),
                "num_classes": len(model.names),

                "sha256": hashlib.sha256(
                    model_path.read_bytes()
                ).hexdigest()
            },

            "training_info": {
                "planned_epochs": train_args.get("epochs"),

                "actual_epochs": int(
                    float(rows[-1]["epoch"])
                ),

                "best_epoch": best_epoch,
                "batch_size": train_args.get("batch"),
                "optimizer": train_args.get("optimizer"),
                "patience": train_args.get("patience"),

                "dataset": (
                    "VinBigData + ChestX-Det + SIIM + NIH"
                )
            },

            "validation_metrics": {
                name: to_number(train_metrics.get(key))
                for name, key in METRIC_KEYS.items()
            },

            "validation_loss": {
                "box_loss": to_number(
                    train_metrics.get("val/box_loss")
                ),

                "cls_loss": to_number(
                    train_metrics.get("val/cls_loss")
                ),

                "dfl_loss": to_number(
                    train_metrics.get("val/dfl_loss")
                )
            },

            "classes": model.names,

            "metrics_source": "best.pt checkpoint"
        }

        # 6. Export JSON

        with output_path.open(
            "w", encoding="utf-8"
        ) as f:

            json.dump(
                data,
                f,
                ensure_ascii=False,
                indent=4,
                allow_nan=False
            )

        print("Export: SUCCESS")
        print("Output:", output_path)
        print("Actual epochs:",
              data["training_info"]["actual_epochs"])
        print("Best epoch:", best_epoch)
        print("Matched epochs:", matched_epochs)

        print(
            json.dumps(
                data["validation_metrics"],
                indent=4
            )
        )

        return {
            "status": "PASS",
            "parameters": int(parameters),
            "best_epoch": best_epoch,
            "actual_epochs": data["training_info"][
                "actual_epochs"
            ],
            **data["validation_metrics"]
        }

    finally:

        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["all", *MODELS.keys()],
        default="all"
    )

    args = parser.parse_args()

    if args.model == "all":

        selected_models = [
            model_id
            for model_id in MODELS
            if model_id != "yolo11n_cxr_best"
        ]

    else:

        selected_models = [args.model]

    summary = {}

    for model_id in selected_models:

        try:

            summary[model_id] = export_metrics(model_id)

        except Exception as e:

            print("Export: FAILED")
            print("Error:", type(e).__name__, str(e))

            summary[model_id] = {
                "status": "FAILED",
                "error": str(e)
            }

    print("\n" + "=" * 60)
    print("Export Summary")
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