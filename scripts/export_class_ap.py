from pathlib import Path
import json
import math

from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_ID = "yolo11n_cxr_best"

MODEL_PATH = BASE_DIR / "models" / f"{MODEL_ID}.pt"

DATA_PATH = (
    BASE_DIR.parent
    / "datasets"
    / "cxr_unified_external_yolo"
    / "data.yaml"
)

OUTPUT_DIR = BASE_DIR / "metrics" / MODEL_ID

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Check required files
if not MODEL_PATH.is_file():
    raise FileNotFoundError(MODEL_PATH)

if not DATA_PATH.is_file():
    raise FileNotFoundError(DATA_PATH)

# 2. Load model
model = YOLO(str(MODEL_PATH))

# 3. Validate model
metrics = model.val(
    data=str(DATA_PATH),
    split="val",
    imgsz=640,
    batch=8,
    device=0,
    workers=0,
    conf=0.001,
    iou=0.7,
    max_det=300,
    plots=False,
    augment=False,
    verbose=True,
    project=str(BASE_DIR.parent / "outputs"),
    name="backend_model_validation"
)

# 4. Convert per-class AP to JSON
box = metrics.box

class_indices = {
    int(class_id): index
    for index, class_id in enumerate(box.ap_class_index)
}

per_class_ap = []

for class_id, class_name in model.names.items():

    class_id = int(class_id)
    index = class_indices.get(class_id)

    if index is None:
        ap50 = None
        ap50_95 = None
    else:
        ap50 = float(box.ap50[index])
        ap50_95 = float(box.ap[index])

        if not math.isfinite(ap50):
            ap50 = None

        if not math.isfinite(ap50_95):
            ap50_95 = None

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

# 5. Export results
output = {
    "model_id": MODEL_ID,
    "source": "best.pt validation",
    "validation_settings": {
        "split": "val",
        "imgsz": 640,
        "batch": 8,
        "conf": 0.001,
        "iou": 0.7,
        "max_det": 300
    },
    "overall_metrics": {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map)
    },
    "classes": per_class_ap
}

output_path = OUTPUT_DIR / "per_class_ap.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(
        output,
        f,
        ensure_ascii=False,
        indent=4,
        allow_nan=False
    )

print("\nExport successful!")
print("Output:", output_path)
print("Number of classes:", len(per_class_ap))

print("\nOverall metrics:")
print(json.dumps(output["overall_metrics"], indent=4))

print("\nPer-class AP:")

for item in per_class_ap:
    print(
        item["class_name"],
        "AP50:", item["ap50"],
        "AP50-95:", item["ap50_95"]
    )