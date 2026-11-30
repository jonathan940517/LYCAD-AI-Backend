# LYCAD Engineer Dashboard Specification

Version: 2.1.0

## 1. 專案目的

LYCAD 工程師端提供胸腔 X 光異常偵測模型的資訊管理、
推論參數調整、影像推論測試及訓練與驗證成果展示。

透過 FastAPI 提供模型及效能資料，使前端不需要
直接讀取模型權重、CSV 或 JSON 檔案。

## 2. 系統架構

工程師端與醫師端透過 HTTP API 呼叫 AI Backend。

Backend Base URL:

http://127.0.0.1:8000

Swagger UI:

http://127.0.0.1:8000/docs

## 3. Backend 資料夾架構

```text
LYCAD-AI-Backend/
├── backend/
│   ├── app.py
│   ├── inference.py
│   ├── custom_modules.py
│   ├── class_names.json
│   ├── model_manager.py
│   ├── metrics_manager.py
│   └── config_manager.py
├── models/
│   ├── yolo11n_cxr_best.pt
│   ├── yolo11n_baseline.pt
│   ├── yolo11n_dw.pt
│   ├── yolo11n_se.pt
│   ├── yolo11n_dw_se.pt
│   └── model_registry.json
├── configs/
│   └── inference_config.json
├── metrics/
│   ├── yolo11n_baseline/
│   ├── yolo11n_dw/
│   ├── yolo11n_se/
│   ├── yolo11n_dw_se/
│   └── yolo11n_cxr_best/
│       ├── metrics.json
│       ├── per_class_ap.json
│       ├── results.csv
│       ├── results.png
│       ├── BoxF1_curve.png
│       ├── BoxPR_curve.png
│       └── args.yaml
├── scripts/
│   ├── export_model_metrics.py
│   ├── export_class_ap.py
│   ├── test_model_switching.py
│   ├── test_api_model_switching.py
│   └── test_model_switching_failure.py
├── examples/
├── docs/
│   ├── api_spec.md
│   └── admin_dashboard_spec.md
├── requirements.txt
├── README.md
└── .gitignore
```

## 4. 工程師端功能

### 4.1 模型管理（Model Management）

顯示可用模型及目前載入模型的資訊。

| 欄位 | API 欄位 |
|---|---|
| 模型 ID | model_id |
| 模型名稱 | model_name |
| 模型架構 | architecture |
| 模型任務 | task |
| 輸入尺寸 | image_size |
| 類別數量 | num_classes |
| 模型大小 | model_size_mib |
| 模型層數 | layers |
| 參數量 | parameters |
| 運算量 | gflops |
| 最佳 Epoch | best_epoch |
| 實際訓練 Epoch | actual_epochs |
| 是否可用 | available |
| 是否啟用 | active |
| 是否載入 | loaded |

使用 API：

- GET /api/models
- GET /api/models/active
- POST /api/models/activate
- GET /api/models/{model_id}

| Model ID | 模型架構 |
|---|---|
| yolo11n_cxr_best | YOLO11n（初始交付模型） |
| yolo11n_baseline | YOLO11n Baseline |
| yolo11n_dw | YOLO11n + SCDown |
| yolo11n_se | YOLO11n + C3k2SE |
| yolo11n_dw_se | YOLO11n + SCDown + C3k2SE |

五個 metrics 子目錄均含相同種類的效能檔案。

新增正式模型選擇與套用功能：

- 透過 GET /api/models 取得下拉選單，不寫死模型清單。
- 使用 POST /api/models/activate，JSON Body 為 `{"model_id":"yolo11n_dw_se"}`。
- 選取下拉選單不代表正式切換，須按下套用。切換時停用重複提交並顯示載入狀態。
- 成功後重新讀取模型清單、Active Model、設定、效能及曲線；失敗時顯示錯誤並重新讀取正式狀態。
- 切換影響醫師端與工程師端後續推論；設定會持久化。
- 不提供暫時模型切換。

### 4.2 推論參數管理（Inference Configuration）

提供以下三項可調整參數。

| 參數 | 預設值 | 範圍 |
|---|---:|---|
| Confidence | 0.25 | 0–1 |
| NMS IoU | 0.5 | 0–1 |
| Max Detection | 100 | 1–100，整數 |

需要提供：

- 讀取目前正式設定
- 調整推論參數
- 套用正式設定
- 恢復預設設定

使用 API：

- GET /api/config
- POST /update_config
- POST /api/config/reset

更新正式設定的 JSON 範例：

```json
{
    "confidence": 0.35,
    "iou": 0.6,
    "max_det": 50
}
```

正式設定儲存於：

configs/inference_config.json

設定在 Backend 重新啟動後仍會保留。Reset 僅恢復三項推論參數，保留正式模型；不得透過 update_config 切換模型。

### 4.3 推論測試（Inference Test）

讓工程師上傳同一張胸腔 X 光影像，
測試並比較不同推論參數的結果。

需要功能：

- 上傳 PNG、JPG、JPEG 影像
- 調整 Confidence
- 調整 NMS IoU
- 調整 Max Detection
- 顯示原始影像
- 顯示預測 Bounding Box
- 顯示異常類別及 Confidence Score
- 顯示偵測框數量
- 顯示實際模型處理時間
- 比較不同參數的推論結果

使用 API：

POST /predict

Request 格式為 multipart/form-data，
影像欄位名稱為 file。

測試參數透過 Query Parameters 傳入：

```text
POST /predict?conf=0.35&iou=0.6&max_det=50
```

暫時測試參數不會修改正式設定。所有測試均使用當下正式模型；比較不同參數時應確認每筆 result.model_id 一致，並保存實際回傳的 inference_config。

Bounding Box 格式：

```json
{
    "x_min": 831.99,
    "y_min": 1679.41,
    "x_max": 2050.14,
    "y_max": 2154.53
}
```

座標為原始影像的 Pixel 座標。

前端應依據實際顯示尺寸及圖片位置，
將 Bounding Box 座標轉換後再繪製。

推論時間欄位：

| 欄位 | 說明 |
|---|---|
| preprocess_ms | 影像前處理時間 |
| inference_ms | 模型推論時間 |
| postprocess_ms | 影像後處理時間 |
| total_ms | 上述三項時間總和 |

時間單位為毫秒（ms）。

total_ms 不包含網路傳輸、
檔案上傳及完整 API 回應時間。

### 4.4 訓練與驗證成果（Training & Validation）

顯示模型實際訓練紀錄及驗證成果。

#### Overall Metrics

- Precision
- Recall
- mAP@50
- mAP@50:95

資料來源：

summary.validation_metrics

目前使用各模型 best.pt 重新驗證的結果。效能與曲線依 model_id 取得，正式切換後應刷新。CXR Best 有 47 筆 Epoch 紀錄，其餘各 50 筆。

#### Training Information

- Planned Epochs
- Actual Epochs
- Best Epoch
- Batch Size
- Optimizer
- Patience

資料來源：

summary.training_info

#### Training & Validation Loss

顯示以下六條曲線：

- train_box_loss
- train_cls_loss
- train_dfl_loss
- val_box_loss
- val_cls_loss
- val_dfl_loss

資料來源：

training_history

X 軸為 Epoch，Y 軸為 Loss。

#### Validation Metrics Curve

顯示：

- Precision
- Recall
- mAP@50
- mAP@50:95

資料來源：

training_history

X 軸為 Epoch，Y 軸為指標數值。

#### Per-class AP

顯示 14 種胸腔異常類別的：

- Class Name
- AP@50
- AP@50:95

資料來源：

per_class_ap

建議使用長條圖或表格呈現。

若 AP 為 null，應顯示 N/A，
不應將缺少的數據視為 0。

#### Training Curve Images

使用以下 API 直接取得圖片：

```text
GET /api/metrics/{model_id}/curves/f1
GET /api/metrics/{model_id}/curves/pr
GET /api/metrics/{model_id}/curves/results
```

回傳格式為 image/png。

F1、PR 圖片為原始訓練階段產生的圖片，
並非本次重新驗證所產生。

完整模型效能 API：

```text
GET /api/metrics/{model_id}
```

## 5. 醫師端與工程師端設定分離

### 醫師端

正常推論時不指定 Query Parameters：

```text
POST /predict
```

Backend 會使用目前的正式推論設定。

如果舊版醫師端寫死 conf 參數，
需要移除該參數才能完整套用正式設定。

### 工程師端

使用 Query Parameters 執行暫時測試：

```text
POST /predict?conf=0.35&iou=0.6&max_det=50
```

請求中明確指定的參數優先於正式設定。

未指定的參數則使用正式設定。

POST /update_config 更新正式推論參數，POST /api/config/reset 恢復參數，POST /api/models/activate 切換正式模型。單次測試不修改正式設定。

## 6. API 總覽

| Method | Endpoint | 功能 |
|---|---|---|
| GET | / | Backend 首頁 |
| GET | /health | 服務狀態 |
| POST | /predict | 影像推論 |
| GET | /api/models | 模型清單 |
| GET | /api/models/active | 使用中模型 |
| POST | /api/models/activate | 切換正式模型 |
| GET | /api/models/{model_id} | 模型詳細資訊 |
| GET | /api/metrics/{model_id} | 訓練與驗證資料 |
| GET | /api/metrics/{model_id}/curves/{curve_type} | 曲線圖片 |
| GET | /api/config | 讀取正式設定 |
| POST | /update_config | 更新正式設定 |
| POST | /api/config/reset | 恢復預設設定 |

## 7. 開發分工

### Backend

- YOLO 模型載入及推論
- 正式模型切換、持久化及失敗保護
- 模型資訊管理
- 訓練與驗證資料管理
- 推論參數管理
- API 開發及測試
- 提供模型權重及相關資料
- 提供 API 串接文件

### Frontend

- 工程師端頁面設計
- 呼叫 Backend API
- 顯示模型資訊及載入狀態
- 正式模型選擇、套用與狀態刷新
- 推論參數表單
- 影像上傳及 Bounding Box 繪製
- 不同參數的推論結果比較
- 訓練與驗證圖表
- API 錯誤處理

## 8. 目前不支援的功能

- 暫時模型權重切換
- 上傳或刪除模型權重
- 網頁啟動模型訓練
- YOLO 訓練指令產生
- 即時 Training Log
- 資料集統計與修改
- Kaggle 評估結果
- WBF 實驗比較
- 消融實驗比較
- GPU、CPU、RAM 即時監控
- 管理員身分驗證及權限管理

目前 Backend 僅供本機開發及研究展示使用，須使用單一 Uvicorn Worker；未提供跨 Process 同步，不應直接對外開放。

正式部署前應加入身分驗證、
存取權限控制及醫療影像安全管理。

## 9. 工程師端完成標準

- 正確取得模型資訊
- 正確顯示目前載入模型
- 成功套用正式模型並同步所有資訊
- 切換失敗時保留原正式模型並顯示錯誤
- Reset 不改變正式模型
- 正確讀取及修改正式推論參數
- 正確恢復預設設定
- 成功上傳影像並執行推論
- 正確繪製 Bounding Box
- 正確顯示推論時間及偵測數量
- 暫時測試不影響正式設定
- 正確顯示訓練及驗證曲線
- 正確顯示各類別 AP

所有模型數據應透過 Backend API 取得，
不應在前端寫死模擬數據。
