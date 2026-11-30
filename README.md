# LYCAD Chest X-ray AI Detection

Version: 2.0.0

## 專案介紹

LYCAD 為胸腔 X 光異常偵測系統，使用 YOLO11n
進行 14 種胸腔異常偵測，並透過 FastAPI 提供
醫師端與工程師端所需的 AI Backend 服務。

## Features

- 胸腔 X 光異常偵測
- 模型資訊與載入狀態查詢
- Confidence、NMS IoU、Max Detection 調整
- 正式推論參數儲存與重設
- 暫時推論參數測試
- Bounding Box 與 Confidence Score 回傳
- 實際模型推論時間回傳
- 訓練與驗證效能指標
- Training / Validation Loss 曲線
- F1-Confidence Curve
- Precision-Recall Curve
- Per-class AP

## Model Information

| Item | Value |
|---|---|
| Model | YOLO11n |
| Task | Object Detection |
| Input Size | 640 × 640 |
| Classes | 14 |
| Parameters | 2,592,570 |
| Layers | 182 |
| GFLOPs | 6.45 |
| Model Size | 5.24 MiB |
| Planned Epochs | 50 |
| Actual Epochs | 47 |
| Best Epoch | 32 |
| Dataset | VinBigData + ChestX-Det + SIIM + NIH |

## Validation Results

以下為 best.pt 在原始驗證集 2,999 張影像上
重新執行驗證所得的結果。

| Metric | Value |
|---|---:|
| Precision | 0.44923 |
| Recall | 0.39853 |
| mAP@50 | 0.38371 |
| mAP@50:95 | 0.19679 |

完整訓練與驗證資料位於：

metrics/yolo11n_cxr_best/

## Classes

| ID | Class Name |
|---:|---|
| 0 | Aortic enlargement |
| 1 | Atelectasis |
| 2 | Calcification |
| 3 | Cardiomegaly |
| 4 | Consolidation |
| 5 | ILD |
| 6 | Infiltration |
| 7 | Lung Opacity |
| 8 | Nodule/Mass |
| 9 | Other lesion |
| 10 | Pleural effusion |
| 11 | Pleural thickening |
| 12 | Pneumothorax |
| 13 | Pulmonary fibrosis |

## Project Structure

```text
LYCAD-AI-Backend/
├── backend/
│   ├── app.py
│   ├── inference.py
│   ├── class_names.json
│   ├── model_manager.py
│   ├── metrics_manager.py
│   └── config_manager.py
├── models/
│   ├── yolo11n_cxr_best.pt
│   └── model_registry.json
├── configs/
│   └── inference_config.json
├── metrics/
│   └── yolo11n_cxr_best/
├── scripts/
├── examples/
├── docs/
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

建議使用 Python 3.10。

### Clone Repository

```bash
git clone https://github.com/jonathan940517/LYCAD-AI-Backend.git
cd LYCAD-AI-Backend
```

若新版 Backend 尚未合併至 main，
請切換至 backend-dev 分支：

```bash
git switch backend-dev
```

### Create Virtual Environment

```powershell
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

GPU 加速需依照本機 CUDA 與 PyTorch 環境設定。

## Run API Server

請在專案根目錄執行：

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Backend:

http://127.0.0.1:8000

Swagger API Documentation:

http://127.0.0.1:8000/docs

Health Check:

http://127.0.0.1:8000/health

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Backend status |
| GET | /health | Health check |
| POST | /predict | Image inference |
| GET | /api/models | Model list |
| GET | /api/models/active | Active model |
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

## Documentation

- [API Specification](docs/api_spec.md)
- [Engineer Dashboard Specification](docs/admin_dashboard_spec.md)

## Current Limitations

- 目前僅支援單一 YOLO11n 偵測模型。
- 尚未支援動態模型權重切換。
- 尚未支援網頁啟動模型訓練。
- 尚未加入管理員身分驗證與權限管理。
- Backend 僅支援 PNG、JPG、JPEG 影像輸入。
- 工程師端網頁由整合專案負責實作。

## Notes

本系統僅供學術研究、專題展示與輔助判讀用途，
不能作為正式醫療診斷依據。

目前僅供本機開發測試使用，
正式部署前須加入身分驗證、
存取控制及醫療影像安全管理。