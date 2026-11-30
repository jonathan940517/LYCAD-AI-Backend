# LYCAD AI Backend

Version: 2.1.0

胸腔 X 光異常偵測 FastAPI Backend，提供模型管理、正式模型切換、推論參數管理、影像推論及訓練與驗證成果 API。工程師端與醫師端網頁由整合專案負責。

## Setup

Python 3.10（已測試），Ultralytics 8.4.41。建議使用虛擬環境，依硬體安裝相容的 PyTorch/CUDA 版本。

```powershell
python -m pip install -r requirements.txt
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --workers 1
```

Swagger UI: http://127.0.0.1:8000/docs

## Models

| Model ID | 模型架構 |
|---|---|
| yolo11n_cxr_best | YOLO11n（初始交付模型） |
| yolo11n_baseline | YOLO11n Baseline |
| yolo11n_dw | YOLO11n + SCDown |
| yolo11n_se | YOLO11n + C3k2SE |
| yolo11n_dw_se | YOLO11n + SCDown + C3k2SE |

所有模型輸入尺寸 640、14 類異常偵測。自訂 SE 模組由 backend/custom_modules.py 註冊，無需修改 site-packages。推論僅需已提供的權重及相關資料，無需原始訓練資料集。

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Backend status |
| GET | /health | Health check |
| POST | /predict | Image inference |
| GET | /api/models | Model list |
| GET | /api/models/active | Active model |
| POST | /api/models/activate | Switch official model |
| GET | /api/models/{model_id} | Model details |
| GET | /api/metrics/{model_id} | Training and validation metrics |
| GET | /api/metrics/{model_id}/curves/{curve_type} | Curve image |
| GET | /api/config | Current inference configuration |
| POST | /update_config | Update inference configuration |
| POST | /api/config/reset | Reset configuration |

## Default Inference Configuration

| Parameter | Default | Range |
|---|---:|---|
| Confidence | 0.25 | 0–1 |
| NMS IoU | 0.5 | 0–1 |
| Max Detection | 100 | 1–100 |

正式推論設定儲存於：

configs/inference_config.json

醫師端可直接呼叫 POST /predict，
使用目前的正式推論設定。

工程師端可透過 Query Parameters
指定暫時推論參數，而不修改正式設定。

## Official Model Switching

POST /api/models/activate，JSON Body：`{"model_id":"yolo11n_dw_se"}`。成功後後續推論使用新模型，重新啟動仍保留設定；失敗保留原模型。Reset 僅恢復推論參數。醫師端不應寫死 conf 等參數。

## Tests

已通過五個模型載入、推論、API 回歸、重新啟動持久化及模擬故障保護測試。

```powershell
# Backend 啟動時執行
python .\scripts\test_api_model_switching.py
# 關閉 Backend 後執行
python .\scripts\test_model_switching.py
python .\scripts\test_model_switching_failure.py
```

測試需使用已授權且去識別化的範例影像。測試腳本使用 requests（如未安裝，執行 python -m pip install requests）。效能匯出腳本的 --model all 預設處理四個新增模型；重新驗證需原始資料集，日常推論不需要。

## Documentation

- [API Specification](docs/api_spec.md)
- [Engineer Dashboard Specification](docs/admin_dashboard_spec.md)

## Current Limitations

- 支援五個模型，同一時間僅一個正式模型。
- 不支援暫時模型切換或上傳、刪除模型權重。
- 尚未支援網頁啟動模型訓練。
- 尚未加入管理員身分驗證與權限管理。
- Backend 僅支援 PNG、JPG、JPEG 影像輸入。
- 工程師端網頁由整合專案負責實作。

## Notes

本系統僅供學術研究、專題展示與輔助判讀用途，
不能作為正式醫療診斷依據。

目前僅供本機開發測試使用，必須採單一 Uvicorn Worker，
正式部署前須加入身分驗證、
存取控制及醫療影像安全管理。
