# LYCAD API Specification

Version: 2.1.0

## 1. 基本資訊

Base URL:

http://127.0.0.1:8000

Swagger UI:

http://127.0.0.1:8000/docs

除影像上傳及曲線圖片 API 外，
其餘 API 主要使用 JSON 格式交換資料。

## 2. API Endpoints

| Method | Endpoint | 功能 |
|---|---|---|
| GET | / | Backend 首頁 |
| GET | /health | 服務狀態 |
| POST | /predict | 影像推論 |
| GET | /api/models | 模型清單 |
| GET | /api/models/active | 使用中模型 |
| POST | /api/models/activate | 切換正式模型 |
| GET | /api/models/{model_id} | 模型詳細資訊 |
| GET | /api/metrics/{model_id} | 訓練與驗證數據 |
| GET | /api/metrics/{model_id}/curves/{curve_type} | 曲線圖片 |
| GET | /api/config | 讀取正式設定 |
| POST | /update_config | 更新正式設定 |
| POST | /api/config/reset | 恢復預設設定 |

## 3. Health Check

### GET /health

確認 Backend 是否正常運作，
以及模型是否已成功載入。

Response:

```json
{
    "status": "online",
    "version": "2.1.0",
    "model_id": "yolo11n_cxr_best",
    "model_loaded": true
}
```

## 4. Model Management

| Model ID | 模型架構 |
|---|---|
| yolo11n_cxr_best | YOLO11n（初始交付模型） |
| yolo11n_baseline | YOLO11n Baseline |
| yolo11n_dw | YOLO11n + SCDown |
| yolo11n_se | YOLO11n + C3k2SE |
| yolo11n_dw_se | YOLO11n + SCDown + C3k2SE |

### GET /api/models

取得所有可用的偵測模型。

Response 為 JSON Array，正常交付時包含五個可用模型；以下僅示範其中一個物件。

```json
[
    {
        "model_id": "yolo11n_cxr_best",
        "model_name": "YOLO11n CXR Best",
        "architecture": "YOLO11n",
        "task": "detect",
        "image_size": 640,
        "num_classes": 14,
        "dataset": "VinBigData + ChestX-Det + SIIM + NIH",
        "description": "Original deployed chest X-ray detection model.",
        "available": true,
        "active": true,
        "loaded": true,
        "model_size_mib": 5.24,
        "layers": 182,
        "parameters": 2592570,
        "gflops": 6.45,
        "best_epoch": 32,
        "actual_epochs": 47
    }
]
```

### GET /api/models/active

取得目前載入及使用中的模型。

Response 為單一模型物件，
欄位與模型列表中的物件相同。

### GET /api/models/{model_id}

取得指定模型詳細資訊。

Example:

```text
GET /api/models/yolo11n_cxr_best
```

若指定模型不存在，回傳 HTTP 404。

### POST /api/models/activate

切換全系統正式使用的模型。Content-Type: application/json。

Request:

```json
{"model_id": "yolo11n_dw_se"}
```

Response（原模型為 CXR Best 時）：

```json
{
    "success": true,
    "message": "Active model updated.",
    "previous_model_id": "yolo11n_cxr_best",
    "active_model_id": "yolo11n_dw_se",
    "model_loaded": true
}
```

若已使用指定模型，回傳成功，message 為 `Model is already active.`，不重複載入。

新模型先載入並檢查任務、類別映射與測試推論，再儲存設定及替換記憶體中的模型。載入或設定寫入失敗時保留原模型。切換期間共用 RLock，推論與設定操作可能等待。重新啟動後依設定檔載入模型。Confidence、IoU、Max Detection 不會因切換而重設。

HTTP 404：模型 ID 或權重不存在；400：模型驗證錯誤；422：Request 格式錯誤；500：其他切換失敗。前端成功後應重新查詢 `/api/models/active`、`/api/models`、`/api/config` 與選定模型的 metrics；失敗時重新查詢正式狀態，不可自行標記新模型為 Active。

目前不支援單次請求指定其他模型。

### Frontend activation example

```javascript
async function activateModel(modelId) {
    const response = await fetch("http://127.0.0.1:8000/api/models/activate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: modelId })
    });
    const data = await response.json();
    if (!response.ok || !data.success) {
        throw new Error(JSON.stringify(data.detail || data.error || data));
    }
    return data;
}
```

## 5. Inference Configuration

### GET /api/config

取得目前正式推論設定。

Response:

```json
{
    "model_id": "yolo11n_cxr_best",
    "confidence": 0.25,
    "iou": 0.5,
    "max_det": 100
}
```

### POST /update_config

更新並儲存正式推論參數。

Content-Type:

application/json

Request:

```json
{
    "confidence": 0.35,
    "iou": 0.6,
    "max_det": 50
}
```

所有欄位皆可選填。

未指定或為 null 的欄位不會被修改。

| Field | Type | Range |
|---|---|---|
| model_id | string | 僅接受目前正式模型 ID；不同 ID 回傳 400，請使用 activate API |
| confidence | float | 0–1 |
| iou | float | 0–1 |
| max_det | integer | 1–100 |

Response:

```json
{
    "success": true,
    "message": "Configuration updated.",
    "config": {
        "model_id": "yolo11n_cxr_best",
        "confidence": 0.35,
        "iou": 0.6,
        "max_det": 50
    }
}
```

更新後的設定會寫入 JSON 設定檔。

重新啟動 Backend 後仍會保留設定。

### POST /api/config/reset

恢復 Confidence、IoU、Max Detection 預設值，保留目前正式模型。

不需要 Request Body。

Response:

```json
{
    "success": true,
    "message": "Default configuration restored.",
    "config": {
        "model_id": "yolo11n_cxr_best",
        "confidence": 0.25,
        "iou": 0.5,
        "max_det": 100
    }
}
```

## 6. Image Prediction

### POST /predict

上傳胸腔 X 光影像並執行異常偵測。

Content-Type:

multipart/form-data

### Form Data

| Name | Type | Required | Description |
|---|---|---|---|
| file | image | Yes | PNG / JPG / JPEG |

### Query Parameters

| Name | Type | Required | Range |
|---|---|---|---|
| conf | float | No | 0–1 |
| iou | float | No | 0–1 |
| max_det | integer | No | 1–100 |

若未指定參數，則使用目前正式設定。所有請求均使用當下正式模型，不支援暫時模型切換。

### Request Examples

醫師端正式推論：

```text
POST /predict
```

工程師端暫時測試：

```text
POST /predict?conf=0.35&iou=0.6&max_det=50
```

暫時參數不會修改正式設定檔。

### Response Example

以下為 CXR Best 的既有測試影像回傳範例；實際模型、分數及時間依請求而異。

```json
{
    "success": true,
    "filename": "case_01_input.png",
    "confidence_threshold": 0.25,
    "result": {
        "image_width": 2324,
        "image_height": 2724,
        "detections": [
            {
                "class_id": 3,
                "class_name": "Cardiomegaly",
                "confidence": 0.793,
                "bbox": {
                    "x_min": 831.99,
                    "y_min": 1679.41,
                    "x_max": 2050.14,
                    "y_max": 2154.53
                }
            },
            {
                "class_id": 0,
                "class_name": "Aortic enlargement",
                "confidence": 0.7616,
                "bbox": {
                    "x_min": 1238.94,
                    "y_min": 787.76,
                    "x_max": 1609.07,
                    "y_max": 1219.08
                }
            }
        ],
        "model_id": "yolo11n_cxr_best",
        "detection_count": 2,
        "inference_config": {
            "confidence": 0.25,
            "iou": 0.5,
            "max_det": 100,
            "image_size": 640
        },
        "speed": {
            "preprocess_ms": 2.729,
            "inference_ms": 39.912,
            "postprocess_ms": 13.767,
            "total_ms": 56.408
        }
    }
}
```

### Response Fields

| Field | Description |
|---|---|
| success | 推論是否成功 |
| filename | 原始檔案名稱 |
| confidence_threshold | 實際使用的信心門檻 |
| result.image_width | 原始影像寬度 |
| result.image_height | 原始影像高度 |
| result.detections | 偵測結果陣列 |
| result.model_id | 使用的模型 ID |
| result.detection_count | 偵測框數量 |
| result.inference_config | 實際推論參數 |
| result.speed | 模型處理時間 |

### Bounding Box

bbox 使用原始影像 Pixel 座標。

- x_min：左邊界
- y_min：上邊界
- x_max：右邊界
- y_max：下邊界

前端須依據圖片實際顯示尺寸及位置轉換座標。

若使用 object-fit: contain，
須額外考慮圖片留白所造成的位置偏移。

### Inference Speed

| Field | Description |
|---|---|
| preprocess_ms | 前處理時間 |
| inference_ms | 模型推論時間 |
| postprocess_ms | 後處理時間 |
| total_ms | 上述三項時間總和 |

單位皆為毫秒。

total_ms 不包含網路傳輸、
檔案上傳及完整 API 回應時間。

### Empty Detection

當模型沒有偵測到異常時：

- success 為 true
- detections 為空陣列
- detection_count 為 0

沒有偵測到異常不代表醫療診斷結果正常。

### Frontend Example

```javascript
const BASE_URL = "http://127.0.0.1:8000";

async function predictImage(imageFile, config = null) {
    const formData = new FormData();

    formData.append("file", imageFile);

    let url = `${BASE_URL}/predict`;

    if (config !== null) {
        const params = new URLSearchParams({
            conf: config.confidence,
            iou: config.iou,
            max_det: config.max_det
        });

        url += `?${params.toString()}`;
    }

    const response = await fetch(url, {
        method: "POST",
        body: formData
    });

    const data = await response.json();

    if (!response.ok || !data.success) {
        throw new Error(
            data.error || JSON.stringify(data.detail)
        );
    }

    return data;
}
```

醫師端：

```javascript
const data = await predictImage(imageFile);
```

工程師端：

```javascript
const data = await predictImage(imageFile, {
    confidence: 0.35,
    iou: 0.6,
    max_det: 50
});
```

## 7. Training and Validation Metrics

### GET /api/metrics/{model_id}

取得完整模型訓練與驗證資料。

Example:

```text
GET /api/metrics/yolo11n_cxr_best
```

Response 結構：

```text
model_id
summary
    model_id
    model_info
    training_info
    validation_metrics
    checkpoint_metrics
    validation_settings
    metrics_source
training_history
per_class_ap
```

### Overall Metrics

資料路徑：

summary.validation_metrics

```json
{
    "precision": 0.4492299992590038,
    "recall": 0.39852548808361804,
    "map50": 0.38371010511020875,
    "map50_95": 0.19679232600512994
}
```

此數據來自 best.pt 重新驗證結果，
與 per_class_ap 使用相同驗證來源。

原始權重保存的效能指標位於：

summary.checkpoint_metrics

### Training History

資料路徑：

training_history

每筆資料包含：

```json
{
    "epoch": 1,
    "time": 372.459,
    "train_box_loss": 2.15278,
    "train_cls_loss": 4.12326,
    "train_dfl_loss": 1.9187,
    "val_box_loss": 1.54124,
    "val_cls_loss": 4.85903,
    "val_dfl_loss": 1.49578,
    "precision": 0.33159,
    "recall": 0.19233,
    "map50": 0.1591,
    "map50_95": 0.07902
}
```

CXR Best 有 47 筆 Epoch 紀錄，其餘四個模型各有 50 筆。前端依陣列長度繪圖。

time 為訓練紀錄中的累積時間，單位為秒。

前端可使用 Epoch 作為 X 軸，
繪製 Loss 與各項驗證指標曲線。

### Per-class AP

資料路徑：

per_class_ap

每筆資料包含：

```json
{
    "class_id": 0,
    "class_name": "Aortic enlargement",
    "ap50": 0.900088,
    "ap50_95": 0.572492
}
```

目前共有 14 種異常類別。

AP 數值範圍為 0–1。

若數值為 null，前端應顯示 N/A。

## 8. Curve Images

### GET /api/metrics/{model_id}/curves/{curve_type}

直接取得原始訓練曲線圖片。

| curve_type | Description |
|---|---|
| f1 | F1-Confidence Curve |
| pr | Precision-Recall Curve |
| results | Training Results |

Response Content-Type:

image/png

Example:

```text
GET /api/metrics/yolo11n_cxr_best/curves/f1
GET /api/metrics/yolo11n_cxr_best/curves/pr
GET /api/metrics/yolo11n_cxr_best/curves/results
```

Frontend Example:

```html
<img
  src="http://127.0.0.1:8000/api/metrics/yolo11n_cxr_best/curves/f1"
  alt="F1-Confidence Curve"
/>
```

上述圖片為原始訓練紀錄，
不是重新驗證時產生的圖片。

## 9. Error Handling

| HTTP Status | Description |
|---|---|
| 200 | 請求成功或推論結果回傳 |
| 400 | 不支援的模型或曲線類型 |
| 404 | 指定模型或效能資料不存在 |
| 422 | Request 參數格式或數值不合法 |
| 500 | 未預期的 Backend 錯誤 |

部分影像推論錯誤仍維持舊版格式：

```json
{
    "success": false,
    "error": "Image prediction failed."
}
```

因此前端除了檢查 HTTP Status，
也必須檢查 success 欄位。

## 10. Integration Notes

- 醫師端建議不指定推論參數，
  以使用工程師設定的正式參數。
- 工程師測試時應明確傳入全部三項測試參數。
- 正式設定由 activate、update_config、reset API 修改；單次 predict 不修改設定。
- 前端不得將模型效能與推論時間寫死。
- 支援五個模型，但同一時間僅一個正式模型；不支援暫時模型切換。
- 尚未支援管理員身分驗證。
- 必須以單一 Uvicorn Worker 執行本機版本；共用 RLock 不跨 Process。
- 本系統僅供學術研究及專題展示，不作正式醫療診斷；未加入驗證及存取控制，不應對外開放。
