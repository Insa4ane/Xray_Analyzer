from unittest.mock import patch, MagicMock

import numpy as np
import pytest
import torch as tc

from agent.XGBoostAgent import XGBoostAgent
from agent.XrayAgent import XrayAgent
from config.config import LABELS, IMG_SIZE


@pytest.fixture
def xgb_agent():
    agent = XGBoostAgent(XrayAgent(), n_estimators=5)
    agent.batch_size = 4
    agent.path_history = "fake/tmp/bubka"
    return agent


def fake_models(labels, probs_per_label):
    """{label: MagicMock with predict_proba} - probs_per_label[i] = probability of class 1 for every sample."""
    models = {}
    for label, p in zip(labels, probs_per_label):
        m = MagicMock()
        m.predict_proba.side_effect = lambda X, p=p: np.array([[1 - v, v] for v in p])
        models[label] = m
    return models


def test_xgboost_initialization():
    agent = XGBoostAgent(XrayAgent())
    assert agent is not None
    assert hasattr(agent, 'batch_size')
    assert hasattr(agent, 'classifiers')
    assert hasattr(agent, 'agent')
    assert hasattr(agent, 'path')
    assert agent.labels == LABELS


def test_extract_features(xgb_agent):
    fake_X = tc.rand(2, 1, 64, 64)
    fake_extracted_features = tc.rand(2, 16, 4, 4)
    xgb_agent.agent.eval = MagicMock()
    with patch.object(xgb_agent.agent.feature_extractor, 'forward', return_value=fake_extracted_features):
        result = xgb_agent.extract_features(fake_X)

    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 256)


def test_extract_features_shape_real_network(xgb_agent):
    f = xgb_agent.extract_features(tc.rand(5, 1, IMG_SIZE, IMG_SIZE))   # 5 images -> 2 batches of size 4
    assert f.shape == (5, 64 * 16)


@patch('agent.XGBoostAgent.xgb.XGBClassifier')
def test_train(mock_classifier, xgb_agent):
    xgb_agent.labels = ["A", "B", "C"]
    features = np.array([[0.1, 0.5], [0.8, 0.2], [0.3, 0.3], [0.9, 0.1]])
    y = np.array([[0, 1, 1], [1, 0, 1], [0, 1, 1], [1, 0, 1]])       # label C has one class -> skipped

    xgb_agent.train(features, y)

    assert mock_classifier.call_count == 2                              # one model for A and one for B
    fit = mock_classifier.return_value.fit
    assert fit.call_count == 2
    np.testing.assert_array_equal(fit.call_args_list[0].args[0], features)
    np.testing.assert_array_equal(fit.call_args_list[0].args[1], y[:, 0])
    np.testing.assert_array_equal(fit.call_args_list[1].args[1], y[:, 1])
    assert xgb_agent.classifiers["C"] is None


def test_train_predict_evaluate_on_features():
    ag = XGBoostAgent(XrayAgent(), n_estimators=5)
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(60, 8)).astype(np.float32)
    y = (rng.random((60, len(LABELS))) > 0.5).astype(np.float32)
    y[:, 0] = 1.0                     # label with a single class -> no model, must not crash
    ag.train(feats, y)
    assert ag.classifiers[LABELS[0]] is None and ag.classifiers[LABELS[1]] is not None
    probs = ag.predict_features(feats)
    assert probs.shape == (60, len(LABELS)) and (probs[:, 0] == 0).all()
    res = ag.evaluate(feats, y)
    assert np.isnan(res["auroc"][LABELS[0]]) and 0 <= res["auroc_macro"] <= 1


@patch.object(XGBoostAgent, 'extract_features')
def test_predict_success(mock_extract_features, xgb_agent):
    fake_X_test = tc.rand(2, 1, 64, 64)
    mock_extract_features.return_value = np.array([[0.1, 0.5], [0.8, 0.2]])
    xgb_agent.labels = ["A", "B"]
    xgb_agent.classifiers = fake_models(["A", "B"], [[0.9, 0.3], [0.2, 0.6]])

    probabilities = xgb_agent.predict(fake_X_test)

    mock_extract_features.assert_called_once_with(fake_X_test)
    assert probabilities.shape == (2, 2)
    np.testing.assert_array_almost_equal(probabilities, np.array([[0.9, 0.2], [0.3, 0.6]]))


@patch.object(XGBoostAgent, 'extract_features')
@patch('logging.error')
def test_predict_exception(mock_log, mock_extract_features, xgb_agent):
    mock_extract_features.side_effect = Exception("Awaria sieci!")
    result = xgb_agent.predict(tc.rand(2, 1, 64, 64))
    assert result is None
    mock_log.assert_called_once()
    assert "Something's gone wrong with predict" in mock_log.call_args[0][0]


def test_predict_returns_none_on_bad_input(xgb_agent):
    assert xgb_agent.predict("not a tensor") is None


def test_evaluate(xgb_agent):
    xgb_agent.labels = ["A", "B"]
    xgb_agent.classifiers = fake_models(["A", "B"], [[0.9, 0.1, 0.9, 0.1], [0.1, 0.1, 0.1, 0.1]])
    features = np.zeros((4, 3))
    y = np.array([[1, 1], [0, 0], [1, 1], [0, 0]])

    result = xgb_agent.evaluate(features, y)

    assert result['auroc']['A'] == 1.0
    assert result['f1']['A'] == 1.0
    assert result['f1']['B'] == 0.0
    assert set(result) == {'auroc', 'f1', 'auroc_macro', 'f1_macro'}


@patch('joblib.dump')
@patch("agent.XGBoostAgent.os.makedirs")
def test_save_model_success(mock_mkdir, mock_joblib_dump, xgb_agent):
    xgb_agent.path = "bubka/fake_xgb_model.joblib"
    xgb_agent.save_model()
    mock_joblib_dump.assert_called_once_with(xgb_agent.classifiers, "bubka/fake_xgb_model.joblib")


@patch('joblib.load')
def test_load_model_success(mock_joblib_load, xgb_agent):
    xgb_agent.path = "bubka/fake_xgb_model.joblib"
    mock_joblib_load.return_value = {"A": "FakeLoadedModel"}
    assert xgb_agent.load_model() is True
    mock_joblib_load.assert_called_once_with("bubka/fake_xgb_model.joblib")
    assert xgb_agent.classifiers == {"A": "FakeLoadedModel"}


def test_load_model_missing(xgb_agent, tmp_path):
    xgb_agent.path = str(tmp_path / "no.joblib")
    assert xgb_agent.load_model() is False


@patch.object(XGBoostAgent, 'evaluate')
@patch.object(XGBoostAgent, 'train')
@patch.object(XGBoostAgent, 'extract_from_dataset')
def test_run_success(mock_extract, mock_train, mock_evaluate, xgb_agent):
    mock_extract.side_effect = [("F_train", "y_train"), ("F_test", "y_test")]
    mock_evaluate.return_value = {'auroc_macro': 0.95, 'f1_macro': 0.9}

    result = xgb_agent.run("train_ds", "test_ds")

    mock_train.assert_called_once_with("F_train", "y_train")
    mock_evaluate.assert_called_once_with("F_test", "y_test")
    assert result['auroc_macro'] == 0.95


@patch.object(XGBoostAgent, 'train')
@patch.object(XGBoostAgent, 'extract_from_dataset', return_value=("F", "y"))
@patch('logging.error')
def test_run_exception(mock_log, mock_extract, mock_train, xgb_agent):
    mock_train.side_effect = Exception("Błąd pamięci")
    result = xgb_agent.run("train_ds", "test_ds")
    assert result is None
    mock_log.assert_called_once()
    assert "Something's gone wrong with train xgb" in mock_log.call_args[0][0]


@patch("agent.XGBoostAgent.json.dump")
@patch("builtins.open")
@patch("agent.XGBoostAgent.os.makedirs")
def test_save_results_success(mock_makedirs, mock_open, mock_json_dump, xgb_agent):
    fake_results = {'auroc_macro': 0.85, 'f1_macro': 0.3}
    success = xgb_agent.save_results(fake_results)
    assert success is True
    mock_json_dump.assert_called_once()
    args, kwargs = mock_json_dump.call_args
    assert args[0] == fake_results


@patch("agent.XGBoostAgent.os.makedirs")
@patch("agent.XGBoostAgent.json.dump")
@patch("builtins.open")
def test_save_results_exception(mock_open, mock_json_dump, mock_mkdir, xgb_agent):
    mock_json_dump.side_effect = Exception("Awaria sieci!")
    success = xgb_agent.save_results({'auroc_macro': 0.85})
    assert success is False


def test_run_save_load_on_fake_data(datasets, tmp_path):
    agent, train_ds, _, test_ds, _ = datasets
    ag = XGBoostAgent(agent, n_estimators=3)
    ag.batch_size = 4
    ag.path, ag.path_history = str(tmp_path / "x" / "xgb.joblib"), str(tmp_path / "h")
    res = ag.run(train_ds, test_ds)
    assert res and "auroc_macro" in res
    ag.save_model()
    assert ag.save_results(res)
    other = XGBoostAgent(agent)
    other.path = ag.path
    assert other.load_model() and set(other.classifiers) == set(ag.classifiers)