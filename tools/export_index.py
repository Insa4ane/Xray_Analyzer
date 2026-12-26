import os
import sys

import pandas as pd

from DataLoader.Loader import DataLoader


def export_index(target, loader=None):
    train, val, test = (loader or DataLoader()).split_data()
    index = pd.concat([train, val, test])[["path"]].drop_duplicates().reset_index(drop=True)
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    index.to_parquet(target, index=False)
    return len(index)


if __name__ == "__main__":
    print(f"Saved {export_index(sys.argv[1])} paths to {sys.argv[1]}")