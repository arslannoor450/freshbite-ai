from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.api import ingredients
from backend.app.main import app

client = TestClient(app)


def create_test_image(image_format="JPEG"):
    buffer = BytesIO()

    Image.new(
        "RGB",
        (100, 100),
        color="green",
    ).save(buffer, format=image_format)

    buffer.seek(0)
    return buffer


class FakeIngredientRecognizer:
    def predict(self, image):
        assert image.mode == "RGB"

        return {
            "predictions": [
                {
                    "name": "tomato",
                    "confidence": 0.9998,
                }
            ],
            "top_candidates": [
                {
                    "name": "tomato",
                    "confidence": 0.9998,
                }
            ],
            "threshold": 0.5,
            "model": "ConvNeXt-Food-CLF-75",
        }


def test_valid_image_upload(monkeypatch):
    monkeypatch.setattr(
        ingredients,
        "get_ingredient_recognizer",
        lambda: FakeIngredientRecognizer(),
    )

    response = client.post(
        "/api/v1/ingredients/analyze-image",
        files={
            "file": (
                "tomato.jpg",
                create_test_image(),
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["format"] == "JPEG"
    assert data["width"] == 100
    assert data["height"] == 100
    assert data["analysis_status"] == "completed"
    assert data["ingredients"][0]["name"] == "tomato"
    assert data["ingredients"][0]["confidence"] == 0.9998
    assert data["model"] == "ConvNeXt-Food-CLF-75"


def test_invalid_image_upload():
    response = client.post(
        "/api/v1/ingredients/analyze-image",
        files={
            "file": (
                "invalid.jpg",
                b"not-an-image",
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 400


def test_empty_image_upload():
    response = client.post(
        "/api/v1/ingredients/analyze-image",
        files={
            "file": (
                "empty.jpg",
                b"",
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 400


def test_unsupported_image_format():
    response = client.post(
        "/api/v1/ingredients/analyze-image",
        files={
            "file": (
                "image.bmp",
                create_test_image("BMP"),
                "image/bmp",
            )
        },
    )

    assert response.status_code == 415



class FakeFreshnessRecognizer:
    def predict(self, image):
        assert image.mode == "RGB"

        return {
            "condition": "fresh",
            "confidence": 0.95,
            "class_probabilities": {
                "fresh": 0.95,
                "stale": 0.05,
            },
            "model": "MobileNetV2-Fruit-Vegetable-Freshness",
            "supported_produce": [
                "apple",
                "banana",
                "bitter gourd",
                "capsicum",
                "orange",
                "tomato",
            ],
            "assessment_type": "visual_estimate",
            "safety_notice": (
                "Visual appearance cannot establish food safety."
            ),
        }


def test_valid_freshness_assessment(monkeypatch):
    monkeypatch.setattr(
        ingredients,
        "get_freshness_recognizer",
        lambda: FakeFreshnessRecognizer(),
    )

    response = client.post(
        "/api/v1/ingredients/analyze-freshness",
        files={
            "file": (
                "produce.jpg",
                create_test_image(),
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "produce" not in data
    assert data["analysis_status"] == "completed"
    assert data["freshness"]["condition"] == "fresh"
    assert data["freshness"]["confidence"] == 0.95
    assert data["freshness"]["assessment_type"] == "visual_estimate"


def test_empty_freshness_image():
    response = client.post(
        "/api/v1/ingredients/analyze-freshness",
        data={"produce": "tomato"},
        files={
            "file": (
                "empty.jpg",
                b"",
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 400
