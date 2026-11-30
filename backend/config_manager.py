from pathlib import Path
from threading import RLock
from typing import Dict, Any
import json
import math


BASE_DIR = Path(__file__).resolve().parents[1]

CONFIG_PATH = BASE_DIR / "configs" / "inference_config.json"

REGISTRY_PATH = BASE_DIR / "models" / "model_registry.json"


DEFAULT_CONFIG = {
    "model_id": "yolo11n_cxr_best",
    "confidence": 0.25,
    "iou": 0.5,
    "max_det": 100
}


class ConfigManager:

    def __init__(self):

        self.config_path = CONFIG_PATH

        self.lock = RLock()

        self.config_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not self.config_path.is_file():

            self.save_config(DEFAULT_CONFIG.copy())

    # Read model registry

    def find_registered_model(self, model_id: str):

        with REGISTRY_PATH.open(
            "r", encoding="utf-8-sig"
        ) as f:

            registry = json.load(f)

        for model in registry:

            if model["model_id"] == model_id:

                return model

        raise KeyError(f"Model not found: {model_id}")

    # Validate configuration

    def validate_config(
        self,
        config: Dict[str, Any]
    ) -> Dict[str, Any]:

        model_id = config["model_id"]

        confidence = float(config["confidence"])

        iou = float(config["iou"])

        max_det = config["max_det"]

        try:

            model = self.find_registered_model(model_id)

        except KeyError:

            raise ValueError(
                f"Unsupported model: {model_id}"
            )

        if model.get("task") != "detect":

            raise ValueError(
                "Only detection models are supported."
            )

        if not math.isfinite(confidence) or not 0 <= confidence <= 1:

            raise ValueError(
                "Confidence must be between 0 and 1."
            )

        if not math.isfinite(iou) or not 0 <= iou <= 1:

            raise ValueError(
                "IoU must be between 0 and 1."
            )

        if type(max_det) is not int or not 1 <= max_det <= 100:

            raise ValueError(
                "Max detection must be an integer between 1 and 100."
            )

        return {
            "model_id": model_id,
            "confidence": confidence,
            "iou": iou,
            "max_det": max_det
        }

    # Read configuration

    def get_config(self) -> Dict[str, Any]:

        with self.lock:

            with self.config_path.open(
                "r", encoding="utf-8-sig"
            ) as f:

                config = json.load(f)

            return self.validate_config(config)

    # Save configuration atomically

    def save_config(
        self,
        config: Dict[str, Any]
    ) -> Dict[str, Any]:

        with self.lock:

            validated = self.validate_config(config)

            temp_path = self.config_path.with_suffix(".tmp")

            try:

                with temp_path.open(
                    "w", encoding="utf-8"
                ) as f:

                    json.dump(
                        validated,
                        f,
                        ensure_ascii=False,
                        indent=4
                    )

                temp_path.replace(self.config_path)

            finally:

                temp_path.unlink(missing_ok=True)

            return validated

    # Update inference parameters only

    def update_config(
        self,
        updates: Dict[str, Any]
    ) -> Dict[str, Any]:

        with self.lock:

            current = self.get_config()

            for key, value in updates.items():

                if key == "model_id":

                    if value != current["model_id"]:

                        raise ValueError(
                            "Use /api/models/activate "
                            "to switch models."
                        )

                    continue

                if key not in {
                    "confidence", "iou", "max_det"
                }:

                    raise ValueError(
                        f"Unsupported parameter: {key}"
                    )

                current[key] = value

            return self.save_config(current)

    # Internal method used after model loading succeeds

    def set_active_model(
        self,
        model_id: str
    ) -> Dict[str, Any]:

        with self.lock:

            current = self.get_config()

            current["model_id"] = model_id

            return self.save_config(current)

    # Restore inference parameters
    # without changing the active model

    def reset_config(self) -> Dict[str, Any]:

        with self.lock:

            current = self.get_config()

            defaults = DEFAULT_CONFIG.copy()

            defaults["model_id"] = current["model_id"]

            return self.save_config(defaults)


config_manager = ConfigManager()