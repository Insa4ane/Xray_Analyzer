import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config.config import IMG_SIZE


def build_npy(processed_dir, size=IMG_SIZE):
    files = sorted(glob.glob(os.path.join(processed_dir, "images", "part-*.parquet")))
    if not files:
        raise FileNotFoundError(f"No part-*.parquet in {processed_dir}/images")
    total = sum(pq.read_metadata(f).num_rows for f in files)
    out = np.lib.format.open_memmap(os.path.join(processed_dir, "images.npy"), mode="w+",
                                    dtype=np.uint8, shape=(total, size, size))
    paths = []
    for file in files:
        with pq.ParquetFile(file) as parquet:
            for batch in parquet.iter_batches(batch_size=256):
                for path, img in zip(batch["path"].to_pylist(), batch["img"].to_pylist()):
                    out[len(paths)] = np.frombuffer(img, np.uint8).reshape(size, size)
                    paths.append(path)
    out.flush()
    pd.DataFrame({"path": paths}).to_parquet(os.path.join(processed_dir, "images_index.parquet"), index=False)
    return out.shape


if __name__ == "__main__":
    print(f"Saved images.npy with shape {build_npy(sys.argv[1])}")