import io
import os
import tempfile
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from DataLoader.Loader import DataLoader
from agent.XGBoostAgent import XGBoostAgent
from agent.XrayAgent import XrayAgent
from config.config import LABELS
from server.server import Server, PredictionResponse


@pytest.fixture
def dummy_server():
    server = Server()
    server.agent = XrayAgent()
    server.classifier = XGBoostAgent(server.agent)
    return server


@pytest.fixture
def fake_image_bytes(count=10, width=224, height=224):
    image_bytes = []
    for fake_bytes in range(count):
        fake_bytes = os.urandom(width * height * 1)
        image = Image.frombytes("L", (width, height), fake_bytes)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG")
        image_bytes.append(buffer.getvalue())
    return image_bytes


def probs_for(n, healthy=(), sick=None):
    """Probability matrix (n, labels): 0.1 everywhere, 'No Finding' 0.9 for rows in `healthy`, sick={row: (label, p)}."""
    probs = np.full((n, len(LABELS)), 0.1)
    for row in healthy:
        probs[row, LABELS.index("No Finding")] = 0.9
    for row, (label, p) in (sick or {}).items():
        probs[row, LABELS.index(label)] = p
    return probs


@patch.object(XGBoostAgent, 'load_model', return_value=True)
@patch.object(XrayAgent, 'load_model', return_value=True)
def test_get_agents_success(mock_xray, mock_xgb):
    agent, classifier = Server._get_agents()
    assert agent is not None
    assert isinstance(agent, XrayAgent)
    assert classifier is not None
    assert isinstance(classifier, XGBoostAgent)
    mock_xray.assert_called_once()
    mock_xgb.assert_called_once()


@patch.object(XrayAgent, 'load_model', return_value=False)
def test_get_agents_no_cnn(mock_xray):
    agent, classifier = Server._get_agents()
    assert agent is None
    assert classifier is None


@patch.object(XGBoostAgent, 'load_model', return_value=False)
@patch.object(XrayAgent, 'load_model', return_value=True)
def test_get_agents_xgb(mock_xray, mock_xgb):
    agent, classifier = Server._get_agents()
    assert agent is None
    assert classifier is None


@patch.object(XrayAgent, '__init__', side_effect=Exception("Błąd konfiguracji"))
def test_get_agents_exception(mock_init):
    agent, classifier = Server._get_agents()
    assert agent is None
    assert classifier is None


def test_get_directories_success(dummy_server, fake_image_bytes):
    fake_images_bytes = fake_image_bytes
    with tempfile.TemporaryDirectory() as tmp_dir:
        results = dummy_server._get_directories(fake_images_bytes, tmp_dir)
        assert len(results) == len(fake_images_bytes)
        for result in results:
            assert os.path.exists(result)


def test_get_directories_exception(dummy_server):
    height, width = 224, 224
    images_bytes = [os.urandom(width * height * 1)]
    with tempfile.TemporaryDirectory() as tmp_dir:
        results = dummy_server._get_directories(images_bytes, tmp_dir)
        assert results == []


@patch.object(XGBoostAgent, 'predict')
@patch.object(DataLoader, 'process_image')
@patch.object(Server, '_get_directories')
def test_predict_success(mock_directory, mock_process, mock_predict, dummy_server, fake_image_bytes):
    mock_directory.return_value = [f"tmp/hehe/{i}" for i in range(10)]
    mock_process.return_value = np.zeros((224, 224), dtype=np.uint8)
    mock_predict.return_value = probs_for(10, healthy=range(0, 10, 2))

    result = dummy_server.predict(fake_image_bytes)

    assert result is not None
    assert isinstance(result, list) and all(isinstance(item, PredictionResponse) for item in result)
    assert len(result) == 10
    assert mock_predict.call_args.args[0].shape == (10, 1, 224, 224)      # tensor sent to the classifier


@patch.object(XGBoostAgent, 'predict', side_effect=Exception("Błąd predykcji"))
@patch.object(DataLoader, 'process_image')
@patch.object(Server, '_get_directories')
def test_predict_exception(mock_directories, mock_process, mock_predict, dummy_server):
    mock_directories.return_value = [f"tmp/fake/{i}" for i in range(3)]
    mock_process.return_value = np.zeros((224, 224), dtype=np.uint8)
    result = dummy_server.predict([b"fake_bytes"])
    assert result is None


@patch.object(XGBoostAgent, 'predict', return_value=None)
@patch.object(DataLoader, 'process_image', return_value=np.zeros((224, 224), dtype=np.uint8))
@patch.object(Server, '_get_directories', return_value=["tmp/a"])
def test_predict_returns_none_when_classifier_fails(mock_dirs, mock_process, mock_predict, dummy_server):
    assert dummy_server.predict([b"x"]) is None


def test_predict_unreadable_files(dummy_server):
    assert dummy_server.predict([b"not an image"]) == []


def test_predict_real_images_with_mocked_classifier(dummy_server):
    probs = probs_for(3, healthy=[0], sick={1: ("Pneumonia", 0.8)})
    with patch.object(XGBoostAgent, "predict", return_value=probs):
        result = dummy_server.predict(_jpegs(3))
    assert result[0].is_healthy and result[0].top_finding == "No Finding"
    assert not result[1].is_healthy and result[1].top_finding == "Pneumonia"
    assert result[1].confidence == pytest.approx(0.8)
    assert set(result[1].findings) == set(LABELS)


def _jpegs(count, size=224):
    out = []
    for _ in range(count):
        buf = io.BytesIO()
        Image.frombytes("L", (size, size), os.urandom(size * size)).save(buf, format="JPEG")
        out.append(buf.getvalue())
    return out


def test_to_response_ignores_support_devices(dummy_server):
    probs = probs_for(1, sick={0: ("Support Devices", 0.99)})[0]
    probs[LABELS.index("Edema")] = 0.6
    response = dummy_server._to_response(probs)
    assert not response.is_healthy
    assert response.top_finding == "Edema"                       # Support Devices is not a disease
    assert response.confidence == pytest.approx(0.6)


def test_to_response_healthy_uses_no_finding_probability(dummy_server):
    response = dummy_server._to_response(probs_for(1, healthy=[0])[0])
    assert response.is_healthy and response.top_finding == "No Finding"
    assert response.confidence == pytest.approx(0.9)