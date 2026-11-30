from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pytest
import torch as tc

from DataLoader.Loader import DataLoader
from DataLoader.XrayDataset import XrayDataset
from config.config import (IMG_SIZE, CHECXPERT_FILE, SPLIT_FILE, META_FILE, LABELS, DROP_LABELS, UNCERTAIN_AS)
import os

@pytest.fixture
def loader_instance():
    return DataLoader()


@pytest.fixture
def small_meta_dir(tmp_path):
    split = pd.DataFrame({
        "dicom_id":   ["d1", "d2", "d3", "d4", "d5"],
        "study_id":   [1, 1, 2, 3, 4],
        "subject_id": [10000001, 10000001, 10000002, 10000003, 10000004],
        "split":      ["train", "train", "test", "validate", "validate"],
    })
    meta = pd.DataFrame({
        "dicom_id":     ["d1", "d2", "d3", "d4", "d5"],
        "ViewPosition": ["PA", "LATERAL", "AP", "LATERAL", "PA"],
    })
    chex = pd.DataFrame({
        "subject_id": [10000001, 10000002, 10000003, 10000004],
        "study_id":   [1, 2, 3, 4],
    })
    for label in LABELS + DROP_LABELS:           # every label column exists, default 0
        chex[label] = 0.0
    chex["Pneumonia"] = [1.0, 0.0, 0.0, -1.0]    # -1 = uncertain (subject 10000004, frontal image d5)
    split.to_csv(tmp_path / SPLIT_FILE, index=False, compression="gzip")
    meta.to_csv(tmp_path / META_FILE, index=False, compression="gzip")
    chex.to_csv(tmp_path / CHECXPERT_FILE, index=False, compression="gzip")
    return str(tmp_path)


@pytest.fixture
def small_loader(small_meta_dir):
    ld = DataLoader()
    ld.meta_dir = small_meta_dir
    return ld


@patch("DataLoader.Loader.cv2.imread")
@patch("DataLoader.Loader.cv2.resize")
def test_process_image(mock_resize, mock_imread, loader_instance):
    fake_img = np.zeros((300, 300), dtype=np.uint8)
    fake_resized_img = np.zeros((224, 224), dtype=np.uint8)
    mock_imread.return_value = fake_img
    mock_resize.return_value = fake_resized_img
    test_image_path = "fake/image.jpg"
    result = loader_instance.process_image(test_image_path)

    assert result is not None
    assert np.array_equal(result, fake_resized_img)
    mock_imread.assert_called_once_with(test_image_path, cv2.IMREAD_GRAYSCALE)


@patch("DataLoader.Loader.cv2.imread", return_value=None)
def test_process_image_unreadable_file_returns_none(mock_imread, loader_instance):
    assert loader_instance.process_image("fake/broken.jpg") is None


def test_process_image_real_file(loader, mimic_dirs):
    import os
    path = os.path.join(mimic_dirs[1], loader.build_dataset().iloc[0]["path"])
    img = loader.process_image(path)
    assert img.shape == (IMG_SIZE, IMG_SIZE) and img.dtype == np.uint8
    assert loader.process_image("/no/such/file.jpg") is None


def test_load_image_joins_image_dir_and_path(loader_instance):
    loader_instance.image_dir = "root"
    with patch.object(DataLoader, "process_image", return_value="img") as mock_process:
        assert loader_instance.load_image("files/p10/x.jpg") == "img"
    mock_process.assert_called_once_with(os.path.join("root", "files/p10/x.jpg"))


def test_build_dataset_keeps_only_frontal_views(small_loader):
    df = small_loader.build_dataset()
    assert len(df) == 3
    assert set(df["split"]) == {"train", "test", "validate"}
    assert "Fracture" not in df.columns


def test_build_dataset_builds_path(small_loader):
    df = small_loader.build_dataset()
    path = df.loc[df["subject_id"] == 10000001, "path"].iloc[0]
    assert path == "files/p10/p10000001/s1/d1.jpg"


def test_build_dataset_labels(small_loader):
    df = small_loader.build_dataset()
    labels = dict(zip(df["subject_id"], df["Pneumonia"]))
    assert labels[10000001] == 1
    assert labels[10000002] == 0
    assert labels[10000004] == UNCERTAIN_AS    # -1 mapped by the rule from config


def test_no_patient_in_two_splits(small_loader):
    df = small_loader.build_dataset()
    assert df.groupby("subject_id")["split"].nunique().max() == 1


def test_missing_dir_raises(small_loader):
    small_loader.meta_dir = "nie/ma/takiego/folderu"
    with pytest.raises(FileNotFoundError):
        small_loader.build_dataset()


def test_missing_meta_dir_none_raises():
    ld = DataLoader()
    ld.meta_dir = None
    with pytest.raises(FileNotFoundError):
        ld.build_dataset()


def test_split_data_sizes(small_loader):
    train, val, test = small_loader.split_data()
    assert (len(train), len(val), len(test)) == (1, 1, 1)


def test_split_data_rows_belong_to_right_set(small_loader):
    train, val, test = small_loader.split_data()
    assert (train["split"] == "train").all()
    assert (test["split"] == "test").all()
    assert (val["split"] == "validate").all()


def test_split_data_covers_whole_dataset(small_loader):
    dataset = small_loader.build_dataset()
    train, val, test = small_loader.split_data()
    assert len(train) + len(test) + len(val) == len(dataset)


def test_split_data_no_patient_overlap(small_loader):
    train, val, test = small_loader.split_data()
    s_train, s_val, s_test = (set(t["subject_id"]) for t in (train, val, test))
    assert s_train.isdisjoint(s_test)
    assert s_train.isdisjoint(s_val)
    assert s_test.isdisjoint(s_val)


def test_split_data_is_reproducible(small_loader):
    first = small_loader.split_data()
    second = small_loader.split_data()
    for a, b in zip(first, second):
        pd.testing.assert_frame_equal(a, b)


def test_big_build_dataset_only_frontal_views(loader):
    ds = loader.build_dataset()
    assert set(ds["ViewPosition"]) <= {"AP", "PA"}
    assert len(ds) == 20  # 24 images - 3 lateral (7, 15, 23) - 1 with a fracture (d3)


def test_images_with_drop_labels_are_removed(loader):
    ds = loader.build_dataset()
    assert "d3" not in set(ds["dicom_id"])
    assert not set(DROP_LABELS) & set(ds.columns)


def test_labels_are_clean_binary(loader):
    ds = loader.build_dataset()
    assert not ds[LABELS].isna().any().any()
    assert set(np.unique(ds[LABELS].to_numpy())) <= {0.0, 1.0}  # -1 and NaN mapped
    assert (ds[LABELS].dtypes == np.float32).all()


def test_big_split_no_patient_overlap(loader):
    train, val, test = loader.split_data()
    assert len(train) + len(val) + len(test) == len(loader.build_dataset())
    assert not set(train.subject_id) & set(val.subject_id)
    assert not set(train.subject_id) & set(test.subject_id)
    assert not set(val.subject_id) & set(test.subject_id)


def test_count_labels(loader):
    train, _, _ = loader.split_data()
    counts = loader.count_labels(train)
    assert counts["n"] == len(train)
    assert counts["Pneumonia"] == int(train["Pneumonia"].sum())
    assert set(LABELS) <= set(counts)


def test_count_labels_small(small_loader):
    train, _, _ = small_loader.split_data()
    counts = small_loader.count_labels(train)
    assert counts["n"] == 1 and counts["Pneumonia"] == 1 and counts["Edema"] == 0


def test_dataset_item(loader):
    train, _, _ = loader.split_data()
    ds = XrayDataset(train, LABELS, loader.load_image)
    assert len(ds) == len(train)
    X, y = ds[0]
    assert X.shape == (1, IMG_SIZE, IMG_SIZE) and X.dtype == tc.float32
    assert 0.0 <= X.min() and X.max() <= 1.0
    assert y.shape == (len(LABELS),) and y.dtype == tc.float32


def test_dataset_label_vector_matches_table(loader):
    train, _, _ = loader.split_data()
    ds = XrayDataset(train, LABELS, loader.load_image)
    _, y = ds[0]
    np.testing.assert_array_equal(y.numpy(), train.iloc[0][LABELS].to_numpy(dtype=np.float32))


def test_dataset_missing_image_raises(loader):
    train, _, _ = loader.split_data()
    broken = train.copy()
    broken["path"] = "files/nope.jpg"
    with pytest.raises(ValueError):
        XrayDataset(broken, LABELS, loader.load_image)[0]