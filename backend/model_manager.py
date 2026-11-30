from pathlib import Path
from typing import Dict, List, Any
import json

from backend.inference import detector


BASE_DIR = Path(__file__).resolve().parent.parent

REGISTRY_PATH = BASE_DIR / "models" / "model_registry.json"


class ModelManager:

    def __init__(self):

        self.registry_path = REGISTRY_PATH


    # Read model registry

    def load_registry(self) -> List[Dict[str, Any]]:

        if not self.registry_path.is_file():

            raise FileNotFoundError(
                f"Registry not found: {self.registry_path}"
            )

        with open(
            self.registry_path,
            "r",
            encoding="utf-8-sig"
        ) as f:

            return json.load(f)


    # Find a registered model

    def find_model(self, model_id: str) -> Dict[str, Any]:

        for model in self.load_registry():

            if model["model_id"] == model_id:

                return model

        raise KeyError(
            f"Model not found: {model_id}"
        )


    # Check model availability

    def is_model_available(self, model_id: str) -> bool:

        model = self.find_model(model_id)

        weight_path = BASE_DIR / model["weight_path"]

        return (
            model.get("task") == "detect"
            and weight_path.is_file()
        )


    # Read model metrics

    def get_model_metrics(
        self,
        model_id: str
    ) -> Dict[str, Any]:

        model = self.find_model(model_id)

        metrics_dir = BASE_DIR / model["metrics_path"]

        metrics_path = metrics_dir / "metrics.json"

        if not metrics_path.is_file():

            return {}

        with open(
            metrics_path,
            "r",
            encoding="utf-8-sig"
        ) as f:

            return json.load(f)


    # Get detailed model information

    def get_model(
        self,
        model_id: str
    ) -> Dict[str, Any]:

        model = self.find_model(model_id)

        weight_path = BASE_DIR / model["weight_path"]

        metrics = self.get_model_metrics(model_id)

        model_info = metrics.get("model_info", {})

        training_info = metrics.get("training_info", {})

        available = self.is_model_available(model_id)

        active = (
            model_id == detector.model_id
        )

        return {
            "model_id": model_id,

            "model_name": model["model_name"],

            "architecture": model["architecture"],

            "task": model["task"],

            "image_size": model["image_size"],

            "num_classes": model["num_classes"],

            "dataset": model.get("dataset"),

            "description": model.get("description"),

            "available": available,

            "active": active,

            "loaded": active,

            "model_size_mib": (
                round(
                    weight_path.stat().st_size / (1024 ** 2),
                    2
                )
                if weight_path.is_file()
                else None
            ),

            "layers": model_info.get("layers"),

            "parameters": model_info.get("parameters"),

            "gflops": model_info.get("gflops"),

            "best_epoch": training_info.get("best_epoch"),

            "actual_epochs": training_info.get("actual_epochs")
        }


    # Get all available detection models

    def get_models(self) -> List[Dict[str, Any]]:

        models = []

        for model in self.load_registry():

            model_id = model["model_id"]

            if self.is_model_available(model_id):

                models.append(
                    self.get_model(model_id)
                )

        return models


    # Get the currently loaded model

    def get_active_model(self) -> Dict[str, Any]:

        return self.get_model(
            detector.model_id
        )
        # Activate the official model

    def activate_model(
        self,
        model_id: str
    ) -> Dict[str, Any]:

        return detector.activate_model(model_id)

model_manager = ModelManager()