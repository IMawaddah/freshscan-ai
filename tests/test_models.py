"""Load the two model files in models/ and run them on a synthetic image (CPU)."""
import numpy as np
import pytest
from PIL import Image

from freshscan import classifier, freshness_score
from freshscan.config import CLASS_NAMES


@pytest.fixture(scope="module")
def image():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (300, 260, 3), dtype=np.uint8))


@pytest.fixture(scope="module")
def model():
    return classifier.load_classifier()


def test_classifier_prediction(model, image):
    result = classifier.predict(model, image)
    assert result["label"] in CLASS_NAMES
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["array"].shape == (1, 224, 224, 3)


def test_gradcam_overlay(model, image):
    result = classifier.predict(model, image)
    heatmap = classifier.gradcam(model, result["array"], result["class_idx"])
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0
    assert classifier.overlay_heatmap(image, heatmap).size == (224, 224)


def test_freshness_score_in_range(image):
    model = freshness_score.load_score_model()
    assert 0.0 <= freshness_score.predict_score(model, image) <= 10.0


def test_missing_score_model_returns_none(tmp_path, image):
    model = freshness_score.load_score_model(tmp_path / "missing.pth")
    assert model is None
    assert freshness_score.predict_score(model, image) is None
