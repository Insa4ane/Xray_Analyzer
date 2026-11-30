import json
import os
from unittest.mock import patch, MagicMock

import numpy as np
import pytest
import torch as tc
from torch.utils.data import TensorDataset, DataLoader

from agent.XrayAgent import XrayAgent
from config.config import LABELS, IMG_SIZE

METRIC_KEYS = ['loss', 'auroc_macro', 'f1_macro']
TWO = ["A", "B"]                     # two fake labels in the small unit tests


@pytest.fixture
def dummy_agent(tmp_path):
    """Small agent (64x64 images, 2 labels) writing everything to tmp_path."""
    agent = XrayAgent(labels=TWO)
    agent.input_channels = 1
    agent.channel_sizes = [16, 32]
    agent.size = 64
    agent.epochs = 5
    agent.num_workers = 0
    agent.path = str(tmp_path / "Model_CNN" / "model.pth")
    agent.path_ckpt = str(tmp_path / "Model_CNN" / "ckpt.pt")
    agent.path_history = str(tmp_path / "History")
    agent.feature_extractor = agent._build_feature_extractor()
    agent.classifier = agent._build_classifier()
    agent.device = tc.device("cpu")  # unit tests must not depend on a GPU being present
    agent.to(agent.device)
    return agent


def small_dataset(n=4, size=64, n_labels=2):
    X = tc.randn(n, 1, size, size)
    y = (tc.arange(n * n_labels).view(n, n_labels) % 2).float()   # both classes in every column
    return TensorDataset(X, y)


@patch.object(XrayAgent, '_build_classifier')
@patch.object(XrayAgent, '_build_feature_extractor')
def test_agent_initialization(mock_build_extractor, mock_build_classifier):
    mock_build_extractor.return_value = MagicMock()
    mock_build_classifier.return_value = MagicMock()

    agent = XrayAgent()

    assert agent is not None
    assert hasattr(agent, 'feature_extractor')
    assert hasattr(agent, 'classifier')
    mock_build_extractor.assert_called_once()
    mock_build_classifier.assert_called_once()


def test_agent_default_labels():
    agent = XrayAgent()
    assert agent.labels == LABELS and agent.num_labels == len(LABELS)
    assert agent.hparams["num_labels"] == len(LABELS)


def test_build_feature_extractor(dummy_agent):
    dummy_agent.channel_sizes = [32, 64, 128]
    feature_extractor = dummy_agent._build_feature_extractor()

    assert isinstance(feature_extractor, tc.nn.Sequential)
    assert len(feature_extractor) == 10                       # 3 x (Conv, ReLU, Dropout2d) + AdaptiveAvgPool2d

    assert isinstance(feature_extractor[0], tc.nn.Conv2d)
    assert feature_extractor[0].in_channels == 1
    assert feature_extractor[0].out_channels == 32
    assert feature_extractor[0].kernel_size == (3, 3)

    assert isinstance(feature_extractor[1], tc.nn.ReLU)
    assert isinstance(feature_extractor[2], tc.nn.Dropout2d)

    assert isinstance(feature_extractor[3], tc.nn.Conv2d)
    assert feature_extractor[3].in_channels == 32
    assert feature_extractor[3].out_channels == 64

    assert isinstance(feature_extractor[-1], tc.nn.AdaptiveAvgPool2d)


def test_build_classifier(dummy_agent):
    classifier = dummy_agent._build_classifier()

    assert isinstance(classifier, tc.nn.Sequential)
    assert len(classifier) == 2

    assert isinstance(classifier[0], tc.nn.Flatten)
    assert isinstance(classifier[1], tc.nn.Linear)
    assert classifier[1].in_features == 32 * dummy_agent.pool_size ** 2   # last channel size * 4 * 4
    assert classifier[1].out_features == 2                                 # one logit per label


def test_forward_pass(dummy_agent):
    dummy_image = tc.randn(1, 1, 64, 64)

    output = dummy_agent.forward(dummy_image)
    probabilities = tc.sigmoid(output)
    assert output.shape == (1, 2)
    assert ((0.0 <= probabilities) & (probabilities <= 1.0)).all()


def test_forward_shape_default_agent():
    agent = XrayAgent()
    out = agent(tc.rand(3, 1, IMG_SIZE, IMG_SIZE).to(agent.device))
    assert out.shape == (3, len(LABELS))


def test_pos_weight_is_neg_over_pos():
    counts = {l: 0 for l in LABELS}
    counts.update(n=100, Pneumonia=20, Edema=0)
    w = XrayAgent.compute_pos_weight(counts, LABELS)
    assert w.shape == (len(LABELS),)
    assert w[LABELS.index("Pneumonia")].item() == pytest.approx(4.0)
    assert w[LABELS.index("Edema")].item() == pytest.approx(100.0)  # no positives -> division guarded


def test_score(dummy_agent):
    targets = np.array([[1], [0], [1], [1]], dtype=float)
    probs = np.array([[.9], [.1], [.4], [.8]])         # predictions at 0.5: 1, 0, 0, 1

    result = dummy_agent._score(targets, probs, ["A"])

    assert round(result['f1']['A'], 4) == 0.8
    assert result['auroc']['A'] == 1.0
    assert result['auroc_macro'] == 1.0
    assert round(result['f1_macro'], 4) == 0.8


def test_score_zero_division(dummy_agent):
    targets = np.zeros((4, 1))
    probs = np.zeros((4, 1))

    result = dummy_agent._score(targets, probs, ["A"])

    assert result['f1']['A'] == 0                     # no positives -> f1 = 0, no exception
    assert np.isnan(result['auroc']['A'])             # one class -> AUROC undefined
    assert result['auroc_macro'] == 0.0


def test_score_handles_label_with_one_class():
    targets = np.array([[1, 0], [0, 0], [1, 0], [0, 0]], dtype=float)
    probs = np.array([[.9, .1], [.2, .1], [.8, .2], [.1, .3]])
    r = XrayAgent._score(targets, probs, ["A", "B"])
    assert r["auroc"]["A"] == 1.0
    assert np.isnan(r["auroc"]["B"])
    assert r["auroc_macro"] == 1.0  # NaN label skipped


@patch.object(XrayAgent, 'forward')
def test_predict(mock_forward, dummy_agent):
    dummy_image = tc.randn(4, 1, 64, 64)
    mock_forward.return_value = tc.tensor([[-2.0, 2.0], [2.0, -2.0], [-2.0, 2.0], [2.0, -2.0]])
    probabilities = dummy_agent.predict(dummy_image)
    expected = np.array([[0, 1], [1, 0], [0, 1], [1, 0]])
    assert isinstance(probabilities, np.ndarray)
    assert probabilities.shape == (4, 2)
    assert np.array_equal(probabilities > 0.5, expected.astype(bool))


@patch.object(XrayAgent, 'forward')
def test_evaluate(mock_forward, dummy_agent):
    mock_forward.return_value = tc.tensor([[2.0, -2.0], [-2.0, 2.0], [2.0, -2.0], [2.0, 2.0]])
    y = tc.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    dataset = TensorDataset(tc.randn(4, 1, 64, 64), y)

    results = dummy_agent.evaluate(dataset)

    assert isinstance(results, dict)
    assert results['f1']['A'] == pytest.approx(0.8)
    assert results['f1']['B'] == pytest.approx(1.0)
    assert results['auroc']['B'] == pytest.approx(1.0)
    assert results['auroc_macro'] == pytest.approx((0.75 + 1.0) / 2)


@patch.object(XrayAgent, 'forward')
def test_evaluate_loader_loss(mock_forward, dummy_agent):
    mock_forward.return_value = tc.zeros(4, 2)               # sigmoid = 0.5 -> BCE = ln 2
    loader = DataLoader(small_dataset(), batch_size=4)
    result = dummy_agent._evaluate_loader(loader, tc.nn.BCEWithLogitsLoss())
    assert result['loss'] == pytest.approx(np.log(2), abs=1e-4)


@patch.object(XrayAgent, 'forward')
def test_train_one_epoch(mock_forward, dummy_agent):
    mock_forward.return_value = tc.tensor([[2.0, -2.0], [-2.0, 2.0]], requires_grad=True)

    y = tc.tensor([[1.0, 0.0], [0.0, 1.0]])
    dataloader = DataLoader(TensorDataset(tc.randn(2, 1, 64, 64), y), batch_size=2)
    criterion = tc.nn.BCEWithLogitsLoss()
    optimizer = tc.optim.Adam(dummy_agent.parameters(), lr=1e-3)

    result = dummy_agent._train_one_epoch(dataloader, criterion, optimizer)

    expected_loss = criterion(mock_forward.return_value, y).item()
    assert result['loss'] == pytest.approx(expected_loss, abs=1e-3)
    assert result['f1']['A'] == 1.0 and result['f1']['B'] == 1.0     # predictions equal targets
    assert {'auroc', 'f1', 'auroc_macro', 'f1_macro', 'loss'} <= set(result)


def test_fit(dummy_agent):
    dummy_agent.epochs = 1
    initial_weights = dummy_agent.feature_extractor[0].weight.clone()

    dummy_agent.fit(small_dataset(), small_dataset(), tc.ones(2))

    updated_weights = dummy_agent.feature_extractor[0].weight.clone()
    assert not tc.equal(initial_weights, updated_weights)


@patch.object(XrayAgent, '_evaluate_loader')
@patch.object(XrayAgent, '_train_one_epoch')
def test_fit_history_structure(mock_train_epoch, mock_evaluate, dummy_agent):
    dummy_agent.epochs = 3
    metrics = {'loss': 0.5, 'auroc_macro': 0.9, 'f1_macro': 0.75, 'auroc': {'A': 0.9, 'B': 0.9}, 'f1': {'A': .7, 'B': .8}}
    mock_train_epoch.return_value = metrics
    mock_evaluate.return_value = metrics

    history = dummy_agent.fit(small_dataset(), small_dataset(), tc.ones(2))

    expected_keys = set(METRIC_KEYS) | {f'val_{k}' for k in METRIC_KEYS}
    assert set(history.keys()) == expected_keys
    for key in METRIC_KEYS:
        assert len(history[key]) == 3
        assert len(history[f'val_{key}']) == 3
        assert all(v == metrics[key] for v in history[key])
        assert all(v == metrics[key] for v in history[f'val_{key}'])

    assert mock_train_epoch.call_count == 3
    assert mock_evaluate.call_count == 3


def test_fit_early_stopping(dummy_agent):
    """val loss never improves after the first epoch -> training stops after `patience` more epochs."""
    dummy_agent.epochs, dummy_agent.patience = 20, 2
    metrics = {'loss': 0.5, 'auroc_macro': 0.9, 'f1_macro': 0.75, 'auroc': {}, 'f1': {}}
    with patch.object(XrayAgent, '_train_one_epoch', return_value=metrics), \
         patch.object(XrayAgent, '_evaluate_loader', return_value=metrics):
        history = dummy_agent.fit(small_dataset(), small_dataset(), tc.ones(2))
    assert len(history['loss']) == 3            # epoch 1 improves, epochs 2 and 3 do not -> stop


def test_fit_logs_checkpoints_and_hparams(datasets, isolated_agent):
    _, train_ds, val_ds, _, pos_weight = datasets
    agent = isolated_agent
    history = agent.fit(train_ds, val_ds, pos_weight)

    assert 1 <= len(history["loss"]) <= agent.epochs
    assert len(history["val_loss"]) == len(history["loss"])
    assert os.path.exists(agent.path) and os.path.exists(agent.path_ckpt)  # best + last checkpoint on disk
    assert any(f.startswith("events") for f in os.listdir(agent.tb_dir))   # TensorBoard logs
    assert {"best_epoch", "best_val_loss", "stopped_at_epoch"} <= set(agent.hparams)


def test_fit_writes_train_and_val_curves_to_tensorboard(dummy_agent):
    dummy_agent.epochs = 2
    with patch("agent.XrayAgent.SummaryWriter") as mock_writer:
        dummy_agent.fit(small_dataset(), small_dataset(), tc.ones(2))
    writer = mock_writer.return_value
    tags = {c.args[0] for c in writer.add_scalars.call_args_list}
    assert tags == set(METRIC_KEYS)                                    # train vs val on one plot each
    for call in writer.add_scalars.call_args_list:
        assert set(call.args[1]) == {"train", "val"}
    writer.add_hparams.assert_called_once()                            # hparams logged at the end
    writer.close.assert_called_once()


@patch.object(XrayAgent, 'fit')
@patch.object(XrayAgent, 'evaluate')
def test_run_success(mock_evaluate, mock_fit, dummy_agent):
    mock_evaluate.return_value = {'loss': 0.5, 'auroc_macro': 0.8, 'f1_macro': 0.7}
    mock_fit.return_value = {'test': "elo", 'youhooo': "yep"}

    history, result = dummy_agent.run("train_ds", "val_ds", "test_ds", tc.ones(2))

    mock_fit.assert_called_once()
    assert mock_fit.call_args.args[:2] == ("train_ds", "val_ds")
    mock_evaluate.assert_called_once_with("test_ds")
    assert history['test'] == "elo"
    assert history['youhooo'] == "yep"
    assert result['loss'] == 0.5
    assert result['auroc_macro'] == 0.8


@patch("agent.XrayAgent.logging.error")
@patch.object(XrayAgent, 'fit')
def test_run_exception(mock_fit, mock_logging, dummy_agent):
    mock_fit.side_effect = Exception("Error of memory leak")
    history, result = dummy_agent.run("train_ds", "val_ds", "test_ds", tc.ones(2))
    assert result is None
    assert history is None
    mock_logging.assert_called_once()


def test_run_returns_none_on_error(isolated_agent):
    assert isolated_agent.run(None, None, None, tc.ones(len(LABELS))) == (None, None)


@patch("agent.XrayAgent.os.makedirs")
@patch("agent.XrayAgent.tc.save")
def test_save_success(mock_save, mock_mkdir, dummy_agent):
    dummy_agent.path = "fake/dir"
    dummy_agent.save_model()
    mock_save.assert_called_once()
    args, kwargs = mock_save.call_args
    assert args[1] == "fake/dir"
    assert isinstance(args[0], dict)
    assert "model" in args[0]


@patch("agent.XrayAgent.os.makedirs")
@patch('agent.XrayAgent.tc.save')
@patch('agent.XrayAgent.logging.error')
def test_save_exception(mock_logging_error, mock_save, mock_mkdir, dummy_agent):
    mock_save.side_effect = Exception("Error of memory leak")
    dummy_agent.path = "bubka/test_model_path.pth"
    dummy_agent.save_model()
    mock_logging_error.assert_called_once()

    logged_message = mock_logging_error.call_args[0][0]
    assert "We cannot save the model (xray_agent)" in logged_message
    assert "Error of memory leak" in logged_message


@patch("agent.XrayAgent.os.makedirs")
@patch("agent.XrayAgent.tc.load")
def test_load_success(mock_load, mock_mkdir, dummy_agent):
    dummy_agent.path = "fake/dir"
    mock_load.return_value = {"model": dummy_agent.state_dict()}
    assert dummy_agent.load_model() is True
    mock_load.assert_called_once_with(
        dummy_agent.path, map_location=dummy_agent.device, weights_only=True
    )
    assert dummy_agent.training is False


@patch("agent.XrayAgent.os.makedirs")
@patch('agent.XrayAgent.tc.load')
@patch('agent.XrayAgent.logging.warning')
def test_load_exception(mock_logging_error, mock_torch_load, mock_mkdir, dummy_agent):
    mock_torch_load.side_effect = Exception("We cannot find a file")
    dummy_agent.path = "broken_path.pth"
    assert dummy_agent.load_model() is False

    mock_torch_load.assert_called_once_with("broken_path.pth", map_location=dummy_agent.device, weights_only=True)

    mock_logging_error.assert_called_once()

    logged_message = mock_logging_error.call_args[0][0]
    assert "We cannot load the model (xray_agent)" in logged_message
    assert "We cannot find a file" in logged_message


@patch("agent.XrayAgent.tc.load")
@patch.object(XrayAgent, "load_state_dict", side_effect=RuntimeError("shape mismatch"))
def test_load_state_dict_mismatch(mock_load_state_dict, mock_load, dummy_agent):
    mock_load.return_value = {"model": {"fake": "state_dict"}}
    assert dummy_agent.load_model() is False
    mock_load_state_dict.assert_called_once()


def test_load_model_missing_file_returns_false(tmp_path):
    agent = XrayAgent()
    agent.path = str(tmp_path / "nope.pth")
    assert agent.load_model() is False


@patch("agent.XrayAgent.json.dump")
@patch("builtins.open")
@patch("agent.XrayAgent.os.makedirs")
def test_save_history_and_results_success(mock_makedirs, mock_open, mock_json_dump, dummy_agent):
    dummy_agent.path_history = "fake_history_dir"
    fake_history = {'loss': [0.5, 0.3], 'val_loss': [0.6, 0.4]}
    fake_results = {'auroc_macro': 0.9, 'f1_macro': 0.85}

    success = dummy_agent.save_history_and_results(fake_history, fake_results)

    assert success is True
    mock_makedirs.assert_called_once_with("fake_history_dir", exist_ok=True)
    assert mock_json_dump.call_count == 2

    first_call_args, _ = mock_json_dump.call_args_list[0]
    second_call_args, _ = mock_json_dump.call_args_list[1]
    assert first_call_args[0] == fake_history
    assert second_call_args[0] == {"hyperparameters": dummy_agent.hparams, "test_results": fake_results}


@patch("agent.XrayAgent.json.dump")
@patch("builtins.open")
@patch("agent.XrayAgent.os.makedirs")
@patch("agent.XrayAgent.logging.error")
def test_save_history_and_results_exception(mock_logging_error, mock_makedirs, mock_open, mock_json_dump, dummy_agent):
    mock_json_dump.side_effect = Exception("Disk full")
    dummy_agent.path_history = "fake_history_dir"
    success = dummy_agent.save_history_and_results({'loss': [0.5]}, {'auroc_macro': 0.9})
    assert success is False
    mock_logging_error.assert_called_once()

    logged_message = mock_logging_error.call_args[0][0]
    assert "We cannot save the history" in logged_message
    assert "Disk full" in logged_message


def test_run_and_save_roundtrip(datasets, isolated_agent):
    _, train_ds, val_ds, test_ds, pos_weight = datasets
    agent = isolated_agent
    history, results = agent.run(train_ds, val_ds, test_ds, pos_weight)
    assert history and set(results) >= {"auroc", "f1", "auroc_macro", "f1_macro", "loss"}
    assert agent.save_history_and_results(history, results)
    files = os.listdir(agent.path_history)
    assert any(f.startswith("history_") for f in files) and any(f.startswith("results_agent_") for f in files)
    json.load(open(os.path.join(agent.path_history, [f for f in files if f.startswith("results_agent_")][0])))

    other = XrayAgent()
    other.path = agent.path
    assert other.load_model()
    X = tc.rand(2, 1, IMG_SIZE, IMG_SIZE)
    np.testing.assert_allclose(agent.predict(X), other.predict(X), atol=1e-5)
    assert agent.predict(X).shape == (2, len(LABELS))