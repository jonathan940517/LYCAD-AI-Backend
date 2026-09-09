from pathlib import Path
import random
import shutil
import cv2
import pandas as pd
from ultralytics import YOLO


# =========================================================
# 基本路徑設定
# =========================================================

# 目前這支程式放在：
# LYCAD-AI-Backend/scripts/make_10_lesion_input_output.py
BACKEND_ROOT = Path(__file__).resolve().parent.parent

# 你的 113專研 資料夾
WORKSPACE_ROOT = BACKEND_ROOT.parent

# 模型路徑：使用你 GitHub 專案裡的模型
MODEL_PATH = BACKEND_ROOT / "models" / "yolo11n_cxr_best.pt"

# VinBigData unified train 資料
ANNOTATION_CSV = WORKSPACE_ROOT / "external_datasets" / "vinbigdata" / "unified" / "train" / "annotations.csv"
IMAGE_DIR = WORKSPACE_ROOT / "external_datasets" / "vinbigdata" / "unified" / "train" / "png"

# 輸出資料夾
OUT_DIR = BACKEND_ROOT / "examples" / "sample_cases"

# 要產生幾張測試圖
NUM_SAMPLES = 10

# 隨機種子，固定之後每次挑到的圖片一樣
RANDOM_SEED = 42

# 預測設定
IMG_SIZE = 640
CONF_THRES = 0.15
IOU_THRES = 0.5
DEVICE = 0


CLASS_NAMES = {
    0: "Aortic enlargement",
    1: "Atelectasis",
    2: "Calcification",
    3: "Cardiomegaly",
    4: "Consolidation",
    5: "ILD",
    6: "Infiltration",
    7: "Lung Opacity",
    8: "Nodule/Mass",
    9: "Other lesion",
    10: "Pleural effusion",
    11: "Pleural thickening",
    12: "Pneumothorax",
    13: "Pulmonary fibrosis",
}


def find_image(image_id: str):
    """
    根據 image_id 找圖片。
    有些資料可能叫 xxx.png，有些可能叫 vin_xxx.png，所以都檢查。
    """
    candidates = []

    for ext in [".png", ".jpg", ".jpeg"]:
        candidates.append(IMAGE_DIR / f"{image_id}{ext}")
        candidates.append(IMAGE_DIR / f"vin_{image_id}{ext}")

    for p in candidates:
        if p.exists():
            return p

    return None


def choose_lesion_images():
    """
    從 annotations.csv 裡面挑出有病灶的圖片。
    class_id 0~13 代表疾病。
    class_id 14 是 No finding，不選。
    """
    if not ANNOTATION_CSV.exists():
        raise FileNotFoundError(f"找不到標註檔：{ANNOTATION_CSV}")

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"找不到圖片資料夾：{IMAGE_DIR}")

    df = pd.read_csv(ANNOTATION_CSV)

    if "image_id" not in df.columns or "class_id" not in df.columns:
        raise ValueError("annotations.csv 必須包含 image_id 和 class_id 欄位")

    df["image_id"] = df["image_id"].astype(str)
    df["class_id"] = pd.to_numeric(df["class_id"], errors="coerce")

    lesion_df = df[(df["class_id"] >= 0) & (df["class_id"] <= 13)].copy()

    lesion_image_ids = sorted(lesion_df["image_id"].unique().tolist())

    valid_images = []

    for image_id in lesion_image_ids:
        img_path = find_image(image_id)

        if img_path is not None:
            valid_images.append((image_id, img_path))

    if len(valid_images) < NUM_SAMPLES:
        raise RuntimeError(f"有病灶且找得到圖片的數量不足，目前只有 {len(valid_images)} 張")

    random.seed(RANDOM_SEED)
    selected = random.sample(valid_images, NUM_SAMPLES)

    return selected, lesion_df


def draw_predictions(image_path: Path, results):
    """
    把 YOLO 預測 bbox 畫到圖片上。
    """
    img = cv2.imread(str(image_path))

    if img is None:
        raise RuntimeError(f"OpenCV 讀不到圖片：{image_path}")

    h, w = img.shape[:2]

    # 根據圖片大小調整線條粗細和字體大小
    thickness = max(2, int(min(w, h) / 700))
    font_scale = max(0.7, min(w, h) / 2200)

    result = results[0]

    detections = []

    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        for box, score, cls_id in zip(boxes, scores, classes):
            cls_id = int(cls_id)

            if cls_id < 0 or cls_id > 13:
                continue

            x1, y1, x2, y2 = box.astype(int)

            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            class_name = CLASS_NAMES.get(cls_id, str(cls_id))
            label = f"{class_name} {score:.2f}"

            # 畫 bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 180, 255), thickness)

            # 畫文字背景
            text_size, baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                thickness
            )

            text_w, text_h = text_size

            text_x1 = x1
            text_y1 = max(0, y1 - text_h - baseline - 8)
            text_x2 = min(w - 1, x1 + text_w + 8)
            text_y2 = min(h - 1, y1)

            cv2.rectangle(
                img,
                (text_x1, text_y1),
                (text_x2, text_y2),
                (0, 180, 255),
                -1
            )

            cv2.putText(
                img,
                label,
                (x1 + 4, max(text_h + 2, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                thickness,
                cv2.LINE_AA
            )

            detections.append({
                "class_id": cls_id,
                "class_name": class_name,
                "confidence": float(score),
                "bbox": [int(x1), int(y1), int(x2), int(y2)]
            })

    return img, detections


def main():
    print("=" * 80)
    print("Create 10 lesion input/output sample images")
    print("=" * 80)

    print("Backend root :", BACKEND_ROOT)
    print("Workspace    :", WORKSPACE_ROOT)
    print("Model path   :", MODEL_PATH)
    print("Annotation   :", ANNOTATION_CSV)
    print("Image dir    :", IMAGE_DIR)
    print("Output dir   :", OUT_DIR)
    print()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"找不到模型：{MODEL_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    selected_images, lesion_df = choose_lesion_images()

    print("Loading model...")
    model = YOLO(str(MODEL_PATH))

    summary_rows = []

    for idx, (image_id, image_path) in enumerate(selected_images, 1):
        case_name = f"case_{idx:02d}"

        input_name = f"{case_name}_input.png"
        output_name = f"{case_name}_output.png"

        input_path = OUT_DIR / input_name
        output_path = OUT_DIR / output_name

        print(f"[{idx}/{NUM_SAMPLES}] {image_id}")
        print("Input :", image_path)

        # 複製原圖作為 input
        shutil.copy2(image_path, input_path)

        # YOLO 預測
        results = model.predict(
            source=str(image_path),
            imgsz=IMG_SIZE,
            conf=CONF_THRES,
            iou=IOU_THRES,
            max_det=100,
            device=DEVICE,
            verbose=False
        )

        # 畫預測 bbox
        output_img, detections = draw_predictions(image_path, results)

        # 儲存 output 圖
        cv2.imwrite(str(output_path), output_img)

        # ground truth 類別，用來記錄這張圖原本有哪些病灶標註
        gt_classes = lesion_df[lesion_df["image_id"] == image_id]["class_id"].dropna().astype(int).tolist()
        gt_class_names = sorted(set(CLASS_NAMES.get(c, str(c)) for c in gt_classes if 0 <= c <= 13))

        pred_class_names = sorted(set(d["class_name"] for d in detections))

        summary_rows.append({
            "case": case_name,
            "image_id": image_id,
            "input_image": input_name,
            "output_image": output_name,
            "gt_classes": "; ".join(gt_class_names),
            "pred_classes": "; ".join(pred_class_names),
            "num_predictions": len(detections)
        })

        print("Output:", output_path)
        print("GT    :", ", ".join(gt_class_names))
        print("Pred  :", ", ".join(pred_class_names) if pred_class_names else "None")
        print()

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = OUT_DIR / "sample_cases_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("DONE")
    print("=" * 80)
    print("輸出資料夾：", OUT_DIR)
    print("摘要檔案：", summary_csv)
    print()
    print("產生的檔案格式：")
    print("case_01_input.png")
    print("case_01_output.png")
    print("case_02_input.png")
    print("case_02_output.png")


if __name__ == "__main__":
    main()