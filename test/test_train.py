import os
from unittest.mock import patch

import pandas as pd
import torch as tc

from agent.XGBoostAgent import XGBoostAgent
from agent.XrayAgent import XrayAgent
from config.config import LABELS
from DataLoader.Loader import DataLoader
from DataLoader.XrayDataset import XrayDataset
from train import train, sanity_check


def fake_frame(n):
    df = pd.DataFrame({"path": [f"files/{i}.jpg" for i in range(n)]})
    for label in LABELS:
        df[label] = 0.0
    return df


FAKE_COUNTS = {**{label: 1 for label in LABELS}, "n": 3}


@patch.object(XrayAgent, "save_model")
@patch.object(XGBoostAgent, "save_model")
@patch.object(XGBoostAgent, "run")
@patch.object(XrayAgent, "run")
@patch.object(DataLoader, "count_labels", return_value=FAKE_COUNTS)
@patch.object(DataLoader, "split_data")
@patch.object(XrayAgent, "save_history_and_results", return_value=True)
@patch.object(XGBoostAgent, "save_results", return_value=True)
def test_train_success(mock_xgb_results, mock_history_and_results, mock_split, mock_count,
                       mock_run_agent, mock_run_xgb, mock_save_xgb, mock_save_agent):
    mock_split.return_value = (fake_frame(3), fake_frame(2), fake_frame(3))   # train, val, test
    fake_history = {'loss': [0.5], 'val_loss': [0.4]}
    fake_result_agent = {'auroc_macro': 0.9}
    fake_result_xgb = {'auroc_macro': 0.91}
    mock_run_agent.return_value = (fake_history, fake_result_agent)
    mock_run_xgb.return_value = fake_result_xgb

    result = train.main()

    assert result is True

    args = mock_run_agent.call_args.args                      # train_ds, val_ds, test_ds, pos_weight
    assert all(isinstance(a, XrayDataset) for a in args[:3])
    assert [len(a) for a in args[:3]] == [3, 2, 3]
    assert args[3].shape == (len(LABELS),)                    # one pos_weight per label
    mock_count.assert_called_once()

    xgb_args = mock_run_xgb.call_args.args                    # train_ds, test_ds
    assert xgb_args[0] is args[0]
    assert xgb_args[1] is args[2]

    mock_history_and_results.assert_called_once_with(fake_history, fake_result_agent)
    mock_xgb_results.assert_called_once_with(fake_result_xgb)
    mock_save_agent.assert_called_once()
    mock_save_xgb.assert_called_once()


@patch.object(DataLoader, "split_data")
def test_train_exception(mock_split):
    mock_split.side_effect = Exception("Error! we cannot split data")
    result = train.main()
    assert result is False


@patch.object(XrayAgent, "save_model")
@patch.object(XGBoostAgent, "save_model")
@patch.object(XGBoostAgent, "run")
@patch.object(XrayAgent, "run")
@patch.object(DataLoader, "count_labels", return_value=FAKE_COUNTS)
@patch.object(DataLoader, "split_data")
def test_train_stops_when_agent_training_fails(mock_split, mock_count, mock_run_agent, mock_run_xgb,
                                               mock_save_xgb, mock_save_agent):
    mock_split.return_value = (fake_frame(3), fake_frame(2), fake_frame(3))
    mock_run_agent.return_value = (None, None)

    result = train.main()

    assert result is False
    mock_run_xgb.assert_not_called()
    mock_save_agent.assert_not_called()
    mock_save_xgb.assert_not_called()


@patch.object(XrayAgent, "save_model")
@patch.object(XGBoostAgent, "save_model")
@patch.object(XGBoostAgent, "run")
@patch.object(XrayAgent, "run")
@patch.object(DataLoader, "count_labels", return_value=FAKE_COUNTS)
@patch.object(DataLoader, "split_data")
@patch.object(XrayAgent, "save_history_and_results", return_value=False)
@patch.object(XGBoostAgent, "save_results", return_value=True)
def test_train_continues_when_history_not_saved(mock_xgb_results, mock_history_and_results, mock_split,
                                                mock_count, mock_run_agent, mock_run_xgb,
                                                mock_save_xgb, mock_save_agent):
    mock_split.return_value = (fake_frame(3), fake_frame(2), fake_frame(3))
    mock_run_agent.return_value = ({'loss': [0.5]}, {'auroc_macro': 0.9})
    mock_run_xgb.return_value = {'auroc_macro': 0.91}

    result = train.main()

    assert result is True
    mock_run_xgb.assert_called_once()


@patch.object(XrayAgent, "save_model")
@patch.object(XGBoostAgent, "run", return_value=None)
@patch.object(XrayAgent, "run", return_value=({'loss': [0.5]}, {'auroc_macro': 0.9}))
@patch.object(DataLoader, "count_labels", return_value=FAKE_COUNTS)
@patch.object(DataLoader, "split_data")
@patch.object(XrayAgent, "save_history_and_results", return_value=True)
def test_train_fails_when_xgboost_fails(mock_hist, mock_split, mock_count, mock_run_agent, mock_run_xgb, mock_save_agent):
    mock_split.return_value = (fake_frame(3), fake_frame(2), fake_frame(3))
    assert train.main() is False


def _patched_init(orig, tmp):
    def init(self, *a, **k):
        orig(self, *a, **k)
        self.path, self.path_ckpt, self.path_history = str(tmp / "m" / "model.pth"), str(tmp / "m" / "c.pt"), str(tmp / "h")
        self.batch_size, self.epochs, self.num_workers = 4, 2, 0
    return init


def _patched_xgb(orig, tmp):
    def init(self, agent, **k):
        orig(self, agent, n_estimators=3, **k)
        self.path, self.path_history, self.batch_size = str(tmp / "x" / "xgb.joblib"), str(tmp / "h"), 4
    return init


def test_main_end_to_end_on_fake_data(loader, tmp_path, monkeypatch):
    """Whole pipeline on synthetic data: loader -> CNN -> XGBoost -> files on disk."""
    monkeypatch.setattr(XrayAgent, "__init__", _patched_init(XrayAgent.__init__, tmp_path))
    monkeypatch.setattr(XGBoostAgent, "__init__", _patched_xgb(XGBoostAgent.__init__, tmp_path))
    with patch("train.train.DataLoader", return_value=loader):
        assert train.main() is True
    assert os.path.exists(tmp_path / "m" / "model.pth")
    assert os.path.exists(tmp_path / "x" / "xgb.joblib")
    assert any(f.startswith("results_xgb_") for f in os.listdir(tmp_path / "h"))


def test_sanity_check_overfits_small_batch(loader, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with patch("train.sanity_check.DataLoader", return_value=loader):
        first, last = sanity_check.main(n_samples=8, steps=150)
    assert last < first * 0.5