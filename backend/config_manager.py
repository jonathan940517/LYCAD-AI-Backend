from pathlib import Path
from threading import RLock
from typing import Dict, Any
import json
import math


BASE_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = BASE_DIR / "configs" / "inference_config.json"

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

            self.save_config(DEFAULT_CONFIG)


    # Validate inference parameters

    def validate_config(
        self,
        config: Dict[str, Any]
    ) -> Dict[str, Any]:

        model_id = config["model_id"]

        confidence = float(config["confidence"])

        iou = float(config["iou"])

        max_det = config["max_det"]

        # Currently only one model is enabled

        if model_id != DEFAULT_CONFIG["model_id"]:

            raise ValueError(
                f"Unsupported model: {model_id}"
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


    # Read current configuration

    def get_config(self) -> Dict[str, Any]:

        with self.lock:

            with open(
                self.config_path,
                "r",
                encoding="utf-8-sig"
            ) as f:

                config = json.load(f)

            return self.validate_config(config)


    # Save configuration

    def save_config(
        self,
        config: Dict[str, Any]
    ) -> Dict[str, Any]:

        validated = self.validate_config(config)

        with self.lock:

            temp_path = self.config_path.with_suffix(".tmp")

            with open(
                temp_path,
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    validated,
                    f,
                    ensure_ascii=False,
                    indent=4
                )

            temp_path.replace(self.config_path)

        return validated


    # Update selected parameters

    def update_config(
        self,
        updates: Dict[str, Any]
    ) -> Dict[str, Any]:

        with self.lock:

            current = self.get_config()

            for key, value in updates.items():

                if key not in DEFAULT_CONFIG:

                    raise ValueError(
                        f"Unsupported parameter: {key}"
                    )

                current[key] = value

            return self.save_config(current)


    # Restore default configuration

    def reset_config(self) -> Dict[str, Any]:

        return self.save_config(
            DEFAULT_CONFIG.copy()
        )


config_manager = ConfigManager()