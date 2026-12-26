import os

import cv2
import numpy as np
import pandas as pd
import pytest

from config.config import LABELS, DROP_LABELS

N_IMAGES = 24

@pytest.fixture(autouse=True)
def no_worker_processes(monkeypatch):
    monkeypatch.setattr("config.config.NUM_WORKERS", 0)
    monkeypatch.setattr("agent.XGBoostAgent.NUM_WORKERS", 0)
    monkeypatch.setattr("DataLoader.ImageStore.PROCESSED_DIR", None)

@pytest.fixture
def mimic_dirs(tmp_path, monkeypatch):
    meta_dir, image_dir = tmp_path / "meta", tmp_path / "images"
    meta_dir.mkdir()
    rng = np.random.default_rng(0)

    rows = []
    for i in range(N_IMAGES):
        subject = 10000001 + i // 2            # two images per patient -> patient-level split is testable
        split = "train" if i < 16 else ("validate" if i < 20 else "test")
        view = "LATERAL" if i % 8 == 7 else ("PA" if i % 2 else "AP")
        rows.append(dict(dicom_id=f"d{i}", subject_id=subject, study_id=50000000 + i, split=split, ViewPosition=view))
    split_df = pd.DataFrame(rows)[["dicom_id", "study_id", "subject_id", "split"]]
    meta_df = pd.DataFrame(rows)[["dicom_id", "subject_id", "study_id", "ViewPosition"]]

    chex = pd.DataFrame(rows)[["subject_id", "study_id"]]
    for label in LABELS + DROP_LABELS:
        chex[label] = rng.choice([1.0, 0.0, -1.0, np.nan], size=len(chex))
    chex[DROP_LABELS] = 0.0
    chex.loc[3, "Fracture"] = 1.0                 # image d3 (PA) must be removed by build_dataset
    chex.loc[0, "Pneumonia"], chex.loc[1, "Pneumonia"] = 1.0, 0.0  # at least both classes present
    chex.loc[2, "Edema"] = -1.0

    split_df.to_csv(meta_dir / "mimic-cxr-2.0.0-split.csv.gz", index=False)
    meta_df.to_csv(meta_dir / "mimic-cxr-2.0.0-metadata.csv.gz", index=False)
    chex.to_csv(meta_dir / "mimic-cxr-2.0.0-chexpert.csv.gz", index=False)

    for r in rows:
        subject = str(r["subject_id"])
        folder = image_dir / f"files/p{subject[:2]}/p{subject}/s{r['study_id']}"
        folder.mkdir(parents=True)
        cv2.imwrite(str(folder / f"{r['dicom_id']}.jpg"), rng.integers(0, 255, (300, 260), dtype=np.uint8))
    return str(meta_dir), str(image_dir)


@pytest.fixture
def loader(mimic_dirs):
    from DataLoader.Loader import DataLoader
    ld = DataLoader()
    ld.meta_dir, ld.image_dir = mimic_dirs
    return ld


@pytest.fixture
def datasets(loader):
    """(agent labels, train_ds, val_ds, test_ds, pos_weight) built from the fake data."""
    from DataLoader.XrayDataset import XrayDataset
    from agent.XrayAgent import XrayAgent
    train, val, test = loader.split_data()
    agent = XrayAgent()
    make = lambda df: XrayDataset(df, agent.labels, loader.load_image)
    return agent, make(train), make(val), make(test), agent.compute_pos_weight(loader.count_labels(train), agent.labels)


@pytest.fixture
def isolated_agent(tmp_path):
    """XrayAgent writing models, checkpoints, history and TensorBoard to tmp_path, with a tiny batch size/epoch limit."""
    from agent.XrayAgent import XrayAgent
    agent = XrayAgent(patience=2)
    agent.path = str(tmp_path / "Model_CNN" / "model.pth")
    agent.path_ckpt = str(tmp_path / "Model_CNN" / "ckpt.pt")
    agent.path_history = str(tmp_path / "History")
    agent.batch_size, agent.epochs, agent.num_workers = 4, 3, 0
    return agent