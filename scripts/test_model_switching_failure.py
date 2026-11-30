from pathlib import Path
from unittest.mock import patch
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


def verify_state(original_config, original_model):

    current_config = config_manager.get_config()

    assert current_config == original_config

    assert detector.model_id == original_config["model_id"]

    assert detector.model is original_model

    print("Active model unchanged: PASS")
    print("Configuration unchanged: PASS")
    print("Model object unchanged: PASS")

    # Verify the original model can still predict

    result = detector.predict(
        str(IMAGE_PATH),
        conf=original_config["confidence"],
        iou=original_config["iou"],
        max_det=original_config["max_det"]
    )

    assert result["model_id"] == original_config["model_id"]

    print("Original model prediction: PASS")
    print("Detection count:", result["detection_count"])


def test_failure(
    title,
    target,
    error,
    target_model_id,
    original_config,
    original_model
):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    try:

        with patch(target, side_effect=error) as mocked:

            try:

                detector.activate_model(target_model_id)

            except type(error) as e:

                print("Expected error:", str(e))

            else:

                raise AssertionError(
                    "Model activation should have failed."
                )

            assert mocked.called

        verify_state(
            original_config,
            original_model
        )

        print("Failure protection: PASS")

    finally:

        # Restore original model/config if necessary

        original_id = original_config["model_id"]

        if detector.model_id != original_id:

            detector.activate_model(original_id)

        if config_manager.get_config() != original_config:

            config_manager.save_config(original_config)


def main():

    original_config = config_manager.get_config()

    original_model = detector.model

    original_id = detector.model_id

    target_model_id = (
        "yolo11n_baseline"
        if original_id != "yolo11n_baseline"
        else "yolo11n_dw_se"
    )

    print("Original model:", original_id)
    print("Target model:", target_model_id)

    print("\nOriginal configuration:")

    print(json.dumps(
        original_config,
        indent=4
    ))

    # 1. Simulate a missing model weight

    test_failure(
        title="Missing Model Weight Test",

        target="backend.inference.YOLO",

        error=FileNotFoundError(
            "Simulated missing model weight."
        ),

        target_model_id=target_model_id,

        original_config=original_config,

        original_model=original_model
    )

    # 2. Simulate a corrupted model weight

    test_failure(
        title="Corrupted Model Weight Test",

        target="backend.inference.YOLO",

        error=RuntimeError(
            "Simulated corrupted model weight."
        ),

        target_model_id=target_model_id,

        original_config=original_config,

        original_model=original_model
    )

    # 3. Simulate a configuration write failure

    test_failure(
        title="Configuration Write Failure Test",

        target="pathlib.Path.replace",

        error=PermissionError(
            "Simulated configuration write failure."
        ),

        target_model_id=target_model_id,

        original_config=original_config,

        original_model=original_model
    )

    print("\n" + "=" * 60)

    print("ALL FAILURE PROTECTION TESTS PASSED")

    print("=" * 60)


if __name__ == "__main__":

    main()