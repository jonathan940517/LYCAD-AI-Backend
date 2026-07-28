# API Specification

## POST /predict

### 功能說明

上傳胸腔 X 光影像，後端會使用 YOLO 模型進行偵測，並回傳病灶類別、信心分數與 bbox 座標。

---

## Request

### URL

POST http://127.0.0.1:8000/predict

### Content-Type

multipart/form-data

### 參數

| Name | Type | Required | Description |
|---|---|---|---|
| file | image | Yes | 胸腔 X 光圖片，支援 PNG / JPG / JPEG |
| conf | float | No | 信心分數門檻，預設 0.25 |

---

## Response Example

{
  "success": true,
  "filename": "example.png",
  "confidence_threshold": 0.25,
  "result": {
    "image_width": 1024,
    "image_height": 1024,
    "detections": [
      {
        "class_id": 12,
        "class_name": "Pneumothorax",
        "confidence": 0.873,
        "bbox": {
          "x_min": 120.5,
          "y_min": 88.3,
          "x_max": 460.2,
          "y_max": 530.1
        }
      }
    ]
  }
}

---

## Response 欄位說明

| Field | Description |
|---|---|
| success | API 是否成功 |
| filename | 上傳的檔案名稱 |
| confidence_threshold | 使用的信心分數門檻 |
| image_width | 原始圖片寬度 |
| image_height | 原始圖片高度 |
| detections | AI 偵測到的病灶結果 |
| class_id | 疾病類別 ID |
| class_name | 疾病名稱 |
| confidence | 模型信心分數 |
| bbox | 病灶框座標 |

---

## BBox 座標格式

bbox 使用原始影像上的 pixel 座標：

x_min, y_min, x_max, y_max

意思是：

x_min：框的左邊界  
y_min：框的上邊界  
x_max：框的右邊界  
y_max：框的下邊界  

前端要根據圖片顯示大小，把 bbox 等比例縮放到畫面上的圖片。

---

## 前端串接範例

const formData = new FormData();
formData.append("file", imageFile);

const response = await fetch("http://127.0.0.1:8000/predict?conf=0.25", {
  method: "POST",
  body: formData
});

const data = await response.json();
console.log(data);

---

## 注意事項

本模型僅供研究與輔助判讀使用，不能作為正式醫療診斷依據。