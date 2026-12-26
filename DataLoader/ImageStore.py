import logging
import os

import numpy as np
import pandas as pd

from config.config import PROCESSED_DIR


class ImageStore:

    def __init__(self, processed_dir):
        self.npy_path = os.path.join(processed_dir, "images.npy")
        paths = pd.read_parquet(os.path.join(processed_dir, "images_index.parquet"))["path"]
        self.rows = {path: i for i, path in enumerate(paths)}
        self._images = None

    def __getstate__(self):  # DataLoader workers get only the file path, never a copy of the images
        return {**self.__dict__, "_images": None}

    def load_image(self, path):
        if path not in self.rows:
            return None
        if self._images is None:
            self._images = np.load(self.npy_path, mmap_mode="r")
        return self._images[self.rows[path]]

    def only_available(self, df):
        return df[df["path"].isin(self.rows)]


def prepare_images(loader, *frames):
    """Returns (image_loader, frames). PROCESSED_DIR set -> Spark output, not set -> original JPG files."""
    if not PROCESSED_DIR:
        logging.info("Images: original JPG files")
        return loader.load_image, frames
    store = ImageStore(PROCESSED_DIR)
    available = tuple(store.only_available(df) for df in frames)
    missing = sum(map(len, frames)) - sum(map(len, available))
    logging.info(f"Images: {store.npy_path} ({len(store.rows)} images, {missing} rows without an image skipped)")
    return store.load_image, available