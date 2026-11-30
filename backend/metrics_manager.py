from pathlib import Path
from typing import Dict, List, Any
import csv
import json
import math

from backend.model_manager import model_manager


BASE_DIR = Path(__file__).resolve().parent.parent


class MetricsManager:

    # Get the registered model's metrics directory

    def get_metrics_dir(self, model_id: str) -> Path:

        model = model_manager.find_model(model_id)

        metrics_dir = (
            BASE_DIR / model["metrics_path"]
        )

        if not metrics_dir.is_dir():

            raise FileNotFoundError(
                f"Metrics directory not found: {model_id}"
            )

        return metrics_dir


    # Read JSON file

    def read_json(self, path: Path) -> Dict[str, Any]:

        if not path.is_file():

            raise FileNotFoundError(
                f"File not found: {path.name}"
            )

        with open(
            path,
            "r",
            encoding="utf-8-sig"
        ) as f:

            return json.load(f)


    # Get overall validation metrics

    def get_summary(
        self,
        model_id: str
    ) -> Dict[str, Any]:

        metrics_dir = self.get_metrics_dir(model_id)

        metrics = self.read_json(
            metrics_dir / "metrics.json"
        )

        validation = self.read_json(
            metrics_dir / "per_class_ap.json"
        )

        return {
            "model_id": model_id,

            "model_info": metrics.get(
                "model_info", {}
            ),

            "training_info": metrics.get(
                "training_info", {}
            ),

            "validation_metrics": validation.get(
                "overall_metrics", {}
            ),

            "checkpoint_metrics": metrics.get(
                "validation_metrics", {}
            ),

            "validation_settings": validation.get(
                "validation_settings", {}
            ),

            "metrics_source": validation.get(
                "source"
            )
        }


    # Convert CSV value to a JSON-safe number

    @staticmethod
    def to_number(value):

        try:

            number = float(value)

            return (
                number
                if math.isfinite(number)
                else None
            )

        except (TypeError, ValueError):

            return None


    # Get training history from results.csv

    def get_training_history(
        self,
        model_id: str
    ) -> List[Dict[str, Any]]:

        metrics_dir = self.get_metrics_dir(model_id)

        results_path = metrics_dir / "results.csv"

        if not results_path.is_file():

            raise FileNotFoundError(
                "results.csv not found"
            )

        history = []

        with open(
            results_path,
            "r",
            encoding="utf-8-sig"
        ) as f:

            reader = csv.DictReader(f)

            for raw_row in reader:

                row = {
                    key.strip(): value
                    for key, value in raw_row.items()
                    if key is not None
                }

                epoch = self.to_number(
                    row.get("epoch")
                )

                if epoch is None:

                    continue

                history.append({

                    "epoch": int(epoch),

                    "time": self.to_number(
                        row.get("time")
                    ),

                    "train_box_loss": self.to_number(
                        row.get("train/box_loss")
                    ),

                    "train_cls_loss": self.to_number(
                        row.get("train/cls_loss")
                    ),

                    "train_dfl_loss": self.to_number(
                        row.get("train/dfl_loss")
                    ),

                    "val_box_loss": self.to_number(
                        row.get("val/box_loss")
                    ),

                    "val_cls_loss": self.to_number(
                        row.get("val/cls_loss")
                    ),

                    "val_dfl_loss": self.to_number(
                        row.get("val/dfl_loss")
                    ),

                    "precision": self.to_number(
                        row.get("metrics/precision(B)")
                    ),

                    "recall": self.to_number(
                        row.get("metrics/recall(B)")
                    ),

                    "map50": self.to_number(
                        row.get("metrics/mAP50(B)")
                    ),

                    "map50_95": self.to_number(
                        row.get("metrics/mAP50-95(B)")
                    )
                })

        return history


    # Get per-class AP

    def get_per_class_ap(
        self,
        model_id: str
    ) -> List[Dict[str, Any]]:

        metrics_dir = self.get_metrics_dir(model_id)

        data = self.read_json(
            metrics_dir / "per_class_ap.json"
        )

        return data.get("classes", [])


    # Get a training curve image

    def get_curve_path(
        self,
        model_id: str,
        curve_type: str
    ) -> Path:

        metrics_dir = self.get_metrics_dir(model_id)

        allowed_curves = {
            "f1": "BoxF1_curve.png",
            "pr": "BoxPR_curve.png",
            "results": "results.png"
        }

        if curve_type not in allowed_curves:

            raise ValueError(
                f"Unsupported curve type: {curve_type}"
            )

        curve_path = (
            metrics_dir / allowed_curves[curve_type]
        )

        if not curve_path.is_file():

            raise FileNotFoundError(
                f"Curve not found: {curve_type}"
            )

        return curve_path


    # Get all model metrics

    def get_metrics(
        self,
        model_id: str
    ) -> Dict[str, Any]:

        return {

            "model_id": model_id,

            "summary": self.get_summary(
                model_id
            ),

            "training_history": self.get_training_history(
                model_id
            ),

            "per_class_ap": self.get_per_class_ap(
                model_id
            )
        }


metrics_manager = MetricsManager()