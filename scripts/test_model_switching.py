from pathlib import Path
import sys
import json


BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))


from backend.inference import detector
from backend.config_manager import config_manager


IMAGE_PATH = (
    BASE_DIR
    / "examples"
    / "sample_cases"
    / "case_01_input.png"
)


MODEL_IDS = [
    "yolo11n_baseline",
    "yolo11n_dw",
    "yolo11n_se",
    "yolo11n_dw_se",
    "yolo11n_cxr_best"
]


def main():

    original_model_id = detector.model_id

    try:

        for model_id in MODEL_IDS:

            print("\n" + "=" * 60)
            print("Switch to:", model_id)
            print("=" * 60)

            response = detector.activate_model(model_id)

            print(json.dumps(response, indent=4))

            config = config_manager.get_config()

            result = detector.predict(
                str(IMAGE_PATH),
                conf=config["confidence"],
                iou=config["iou"],
                max_det=config["max_det"]
            )

            assert detector.model_id == model_id

            assert config["model_id"] == model_id

            assert result["model_id"] == model_id

            print("Active model:", detector.model_id)

            print("Saved model:", config["model_id"])

            print("Prediction model:", result["model_id"])

            print("Detection count:",
                  result["detection_count"])

            print("Detections:",
                  json.dumps(result["detections"], indent=4))

            print("Switch test: PASS")

        # Test invalid model selection

        print("\n=== Invalid Model Test ===")

        previous_id = detector.model_id

        previous_config = config_manager.get_config()

        try:

            detector.activate_model("invalid_model")

        except KeyError as e:

            print("Expected error:", str(e))

        else:

            raise AssertionError(
                "Invalid model was accepted."
            )

        assert detector.model_id == previous_id

        assert config_manager.get_config() == previous_config

        print("Invalid model rollback: PASS")

    finally:

        detector.activate_model(original_model_id)

        print("\nRestored model:", detector.model_id)

    print("\nALL MODEL SWITCH TESTS PASSED")


if __name__ == "__main__":
    main()