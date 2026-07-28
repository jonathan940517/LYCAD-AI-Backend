\# LYCAD Chest X-ray AI Detection



本專案為胸腔 X 光異常偵測系統，使用 YOLO11n 偵測 14 種胸腔異常。



\## Model Information



\- Model: YOLO11n

\- Task: Object Detection

\- Image size: 640

\- Dataset: VinBigData + ChestX-Det + SIIM + NIH bbox

\- Best Kaggle Score:

&#x20; - Private Score: 0.251

&#x20; - Public Score: 0.231



\## Classes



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



\## Installation



```bash

pip install -r requirements.txt

```



\## Run API Server



```bash

uvicorn backend.app:app --reload

```



After running the server, open:



```text

http://127.0.0.1:8000

```



API documentation:



```text

http://127.0.0.1:8000/docs

```



\## API Endpoint



\### POST /predict



Upload a chest X-ray image and get detection results.



Form data:



| Field | Type | Description |

|---|---|---|

| file | image | PNG / JPG / JPEG |

| conf | float | confidence threshold, default 0.25 |



Example response:



```json

{

&#x20; "success": true,

&#x20; "filename": "example.png",

&#x20; "confidence\_threshold": 0.25,

&#x20; "result": {

&#x20;   "image\_width": 1024,

&#x20;   "image\_height": 1024,

&#x20;   "detections": \[

&#x20;     {

&#x20;       "class\_id": 12,

&#x20;       "class\_name": "Pneumothorax",

&#x20;       "confidence": 0.873,

&#x20;       "bbox": {

&#x20;         "x\_min": 120.5,

&#x20;         "y\_min": 88.3,

&#x20;         "x\_max": 460.2,

&#x20;         "y\_max": 530.1

&#x20;       }

&#x20;     }

&#x20;   ]

&#x20; }

}

```



\## Notes



本模型僅作為研究與輔助判讀用途，不能作為正式醫療診斷依據。

