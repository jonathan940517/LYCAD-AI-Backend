from pathlib import Path
import requests


BASE_URL = "http://127.0.0.1:8000"

BASE_DIR = Path(__file__).resolve().parents[1]

IMAGE_PATH = (
    BASE_DIR / "examples/sample_cases/case_01_input.png"
)

MODEL_IDS = [
    "yolo11n_cxr_best",
    "yolo11n_baseline",
    "yolo11n_dw",
    "yolo11n_se",
    "yolo11n_dw_se"
]


def get(endpoint):

    response = requests.get(
        BASE_URL + endpoint,
        timeout=120
    )

    response.raise_for_status()

    return response.json()


def post(endpoint, data=None):

    return requests.post(
        BASE_URL + endpoint,
        json=data,
        timeout=120
    )


def activate(model_id):

    response = post(
        "/api/models/activate",
        {"model_id": model_id}
    )

    response.raise_for_status()

    return response.json()


def predict():

    with IMAGE_PATH.open("rb") as f:

        response = requests.post(
            BASE_URL + "/predict",
            files={
                "file": (
                    IMAGE_PATH.name,
                    f,
                    "image/png"
                )
            },
            timeout=120
        )

    response.raise_for_status()

    data = response.json()

    assert data["success"] is True, data

    return data["result"]


def main():

    original_config = get("/api/config")

    original_model = original_config["model_id"]

    try:

        # 1. Check health

        print("\n=== Health Check ===")

        health = get("/health")

        assert health["version"] == "2.1.0"
        assert health["model_loaded"] is True

        print("Health: PASS")

        # 2. Check model list

        print("\n=== Model Registry Check ===")

        models = get("/api/models")

        assert len(models) == 5

        assert {
            model["model_id"]
            for model in models
        } == set(MODEL_IDS)

        assert sum(
            model["active"]
            for model in models
        ) == 1

        print("Model registry: PASS")

        # 3. Restore default parameters

        response = post("/api/config/reset")

        response.raise_for_status()

        # 4. Test every model

        for model_id in MODEL_IDS:

            print(f"\n=== {model_id} ===")

            response = activate(model_id)

            assert response["success"] is True
            assert response["active_model_id"] == model_id

            active = get("/api/models/active")

            health = get("/health")

            config = get("/api/config")

            models = get("/api/models")

            assert active["model_id"] == model_id
            assert health["model_id"] == model_id
            assert config["model_id"] == model_id

            assert [
                m["model_id"]
                for m in models
                if m["active"]
            ] == [model_id]

            assert [
                m["model_id"]
                for m in models
                if m["loaded"]
            ] == [model_id]

            print("Model activation: PASS")

            # Test actual inference

            result = predict()

            assert result["model_id"] == model_id

            print("Prediction: PASS")

            print(
                "Detections:",
                result["detection_count"]
            )

            # Test metrics

            metrics = get(
                f"/api/metrics/{model_id}"
            )

            assert metrics["model_id"] == model_id

            print("Metrics: PASS")

            # Test curve images

            for curve in ["f1", "pr", "results"]:

                response = requests.get(
                    BASE_URL
                    + f"/api/metrics/{model_id}/curves/{curve}",
                    timeout=120
                )

                assert response.status_code == 200

                assert response.headers.get(
                    "Content-Type", ""
                ).startswith("image/png")

            print("Curve images: PASS")

        # 5. Invalid model selection

        print("\n=== Invalid Model Test ===")

        before = get("/api/config")

        response = post(
            "/api/models/activate",
            {"model_id": "invalid_model"}
        )

        assert response.status_code == 404

        assert get("/api/config") == before

        assert get("/api/models/active")[
            "model_id"
        ] == before["model_id"]

        print("Invalid model rollback: PASS")

        # 6. Prevent switching via update_config

        print("\n=== Unauthorized Config Switching Test ===")

        response = post(
            "/update_config",
            {"model_id": "yolo11n_cxr_best"}
        )

        assert response.status_code == 400

        assert get("/api/config") == before

        print("Config switching protection: PASS")

        # 7. Update inference parameters

        print("\n=== Configuration Update Test ===")

        response = post(
            "/update_config",
            {
                "confidence": 0.35,
                "iou": 0.6,
                "max_det": 50
            }
        )

        response.raise_for_status()

        config = get("/api/config")

        assert config["model_id"] == before["model_id"]

        assert config["confidence"] == 0.35
        assert config["iou"] == 0.6
        assert config["max_det"] == 50

        result = predict()

        assert result["model_id"] == before["model_id"]

        assert result["inference_config"][
            "confidence"
        ] == 0.35

        assert result["inference_config"]["iou"] == 0.6
        assert result["inference_config"]["max_det"] == 50

        print("Configuration update: PASS")

        # 8. Reset parameters without switching model

        print("\n=== Configuration Reset Test ===")

        response = post("/api/config/reset")

        response.raise_for_status()

        config = get("/api/config")

        assert config["model_id"] == before["model_id"]

        assert config["confidence"] == 0.25
        assert config["iou"] == 0.5
        assert config["max_det"] == 100

        print("Configuration reset: PASS")

    finally:

        # Restore original model and parameters

        activate(original_model)

        response = post(
            "/update_config",
            {
                "confidence": original_config["confidence"],
                "iou": original_config["iou"],
                "max_det": original_config["max_det"]
            }
        )

        response.raise_for_status()

        print("\nOriginal configuration restored.")

    print("\n" + "=" * 60)

    print("ALL API MODEL SWITCHING TESTS PASSED")

    print("=" * 60)


if __name__ == "__main__":

    main()