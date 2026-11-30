from pathlib import Path
import csv
import json
import hashlib

from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_ID = "yolo11n_cxr_best"

MODEL_PATH = BASE_DIR / "models" / f"{MODEL_ID}.pt"
METRICS_DIR = BASE_DIR / "metrics" / MODEL_ID
RESULTS_PATH = METRICS_DIR / "results.csv"
OUTPUT_PATH = METRICS_DIR / "metrics.json"

METRICS_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load model
model = YOLO(str(MODEL_PATH))

checkpoint = model.ckpt
train_metrics = checkpoint.get("train_metrics", {})
train_args = checkpoint.get("train_args", {})


# 2. Model architecture information
layers, parameters, gradients, gflops = model.info(
    detailed=False,
    verbose=True
)


# 3. Read training history
with open(RESULTS_PATH, "r", encoding="utf-8-sig") as f:
    rows = [
        {key.strip(): value for key, value in row.items()}
        for row in csv.DictReader(f)
    ]


# 4. Find the epoch matching the checkpoint metrics
metric_keys = [
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)"
]

matched_epochs = []

for row in rows:
    if all(
        abs(float(row[key]) - float(train_metrics[key])) < 0.00002
        for key in metric_keys
    ):
        matched_epochs.append(int(float(row["epoch"])))

best_epoch = (
    matched_epochs[0]
    if len(matched_epochs) == 1
    else None
)


# 5. Organize model metrics
data = {
    "model_id": MODEL_ID,
    "model_name": "YOLO11n CXR Best",
    "architecture": "YOLO11n",
    "task": "detect",

    "model_info": {
        "layers": int(layers),
        "parameters": int(parameters),
        "gflops": round(float(gflops), 2),
        "model_size_mib": round(
            MODEL_PATH.stat().st_size / (1024 ** 2), 2
        ),
        "image_size": train_args.get("imgsz"),
        "num_classes": len(model.names),
        "sha256": hashlib.sha256(
            MODEL_PATH.read_bytes()
        ).hexdigest()
    },

    "training_info": {
        "planned_epochs": train_args.get("epochs"),
        "actual_epochs": int(float(rows[-1]["epoch"])),
        "best_epoch": best_epoch,
        "batch_size": train_args.get("batch"),
        "optimizer": train_args.get("optimizer"),
        "patience": train_args.get("patience"),
        "dataset": "VinBigData + ChestX-Det + SIIM + NIH"
    },

    "validation_metrics": {
        "precision": train_metrics.get(
            "metrics/precision(B)"
        ),
        "recall": train_metrics.get(
            "metrics/recall(B)"
        ),
        "map50": train_metrics.get(
            "metrics/mAP50(B)"
        ),
        "map50_95": train_metrics.get(
            "metrics/mAP50-95(B)"
        )
    },

    "validation_loss": {
        "box_loss": train_metrics.get("val/box_loss"),
        "cls_loss": train_metrics.get("val/cls_loss"),
        "dfl_loss": train_metrics.get("val/dfl_loss")
    },

    "classes": model.names,

    "metrics_source": "best.pt checkpoint"
}


# 6. Export JSON
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(
        data,
        f,
        ensure_ascii=False,
        indent=4
    )


print("\nExport successful!")
print("Output:", OUTPUT_PATH)
print("Best epoch:", best_epoch)
print("Matched epochs:", matched_epochs)