import pickle

import numpy as np
import pandas as pd

from DataLoader.ImageStore import ImageStore, prepare_images
from tools.build_npy import build_npy


def make_processed(loader, tmp_path, skip=0):
    folder = tmp_path / "processed"
    (folder / "images").mkdir(parents=True)
    paths = loader.build_dataset()["path"].tolist()[skip:]
    rows = pd.DataFrame({"path": paths, "img": [loader.load_image(p).tobytes() for p in paths]})
    rows.iloc[::2].to_parquet(folder / "images" / "part-0.parquet", index=False)
    rows.iloc[1::2].to_parquet(folder / "images" / "part-1.parquet", index=False)
    build_npy(str(folder))
    return str(folder), paths


def test_store_returns_the_same_pixels_as_jpg(loader, tmp_path):
    folder, paths = make_processed(loader, tmp_path)
    store = ImageStore(folder)
    for path in paths:
        assert np.array_equal(store.load_image(path), loader.load_image(path))
    assert store.load_image("files/none.jpg") is None


def test_pickled_store_does_not_carry_images(loader, tmp_path):
    folder, paths = make_processed(loader, tmp_path)
    store = ImageStore(folder)
    store.load_image(paths[0])
    copy = pickle.loads(pickle.dumps(store))
    assert copy._images is None
    assert np.array_equal(copy.load_image(paths[0]), store.load_image(paths[0]))


def test_prepare_images_skips_rows_without_image(loader, tmp_path, monkeypatch):
    folder, paths = make_processed(loader, tmp_path, skip=2)
    monkeypatch.setattr("DataLoader.ImageStore.PROCESSED_DIR", folder)
    dataset = loader.build_dataset()
    _, (available,) = prepare_images(loader, dataset)
    assert len(available) == len(dataset) - 2