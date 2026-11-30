from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from config.config import LABELS
from server import api
from server.server import PredictionResponse

client = TestClient(api.app)
FILES = {"files": ("test.jpg", b"fake_bytes", "image/jpeg")}


def test_predict_endpoint_success():
    api.server.agent = MagicMock()
    api.server.classifier = MagicMock()
    api.server.predict = MagicMock(return_value=[PredictionResponse(
        is_healthy=False, findings={l: 0.1 for l in LABELS}, top_finding="Pneumonia", confidence=0.9)])

    response = client.post("/make_predict", files=FILES)

    assert response.status_code == 200
    body = response.json()[0]
    assert body["is_healthy"] is False
    assert body["top_finding"] == "Pneumonia"
    assert body["confidence"] == 0.9
    assert set(body["findings"]) == set(LABELS)


def test_predict_endpoint_503_without_model():
    api.server.agent = api.server.classifier = None
    assert client.post("/make_predict", files=FILES).status_code == 503