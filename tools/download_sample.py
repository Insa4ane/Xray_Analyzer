"""Download ONLY the images used by the current (small) experiment from the requester-pays bucket.

Set META_DIR, IMAGE_DIR, BILLING_PROJECT and MAX_TRAIN_ROWS (> 0) in .env, then:
    python -m tools.download_sample
The rows come from DataLoader.split_data(), so they are exactly the ones train.py / sanity_check.py will read.
"""
import logging
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

from DataLoader.Loader import DataLoader
from config.config import BUCKET, BILLING_PROJECT, MAX_TRAIN_ROWS

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def sample_paths(loader=None):
    loader = loader or DataLoader()
    train, val, test = loader.split_data()
    return sorted(set(train["path"]) | set(val["path"]) | set(test["path"]))


def run_command(cmd, **kwargs):
    """subprocess.run, but resolves the program first: on Windows `gcloud` is gcloud.cmd, which a bare name does not find."""
    cmd = [shutil.which(cmd[0]) or cmd[0]] + list(cmd[1:])
    return subprocess.run(cmd, **kwargs)


def download(paths, image_dir, bucket=BUCKET, project=BILLING_PROJECT, runner=run_command, workers=8):
    """Copy every path from `bucket` into `image_dir` (same relative layout). Returns the list of failed paths."""

    def one(path):
        target = os.path.join(image_dir, path)
        if os.path.exists(target):
            return None
        os.makedirs(os.path.dirname(target), exist_ok=True)
        cmd = ["gcloud", "storage", "cp", f"--billing-project={project}", f"{bucket}/{path}", target]
        result = runner(cmd, capture_output=True, text=True)
        return None if result.returncode == 0 else path

    with ThreadPoolExecutor(workers) as pool:
        failed = [p for p in pool.map(one, paths) if p]
    logging.info(f"Done: {len(paths) - len(failed)} ok, {len(failed)} failed")
    return failed


def main():
    loader = DataLoader()
    if not loader.image_dir or not BILLING_PROJECT or not MAX_TRAIN_ROWS:
        raise SystemExit("Set IMAGE_DIR, BILLING_PROJECT and MAX_TRAIN_ROWS (> 0) in .env first")
    paths = sample_paths(loader)
    logging.info(f"{len(paths)} images to fetch into {loader.image_dir}")
    return download(paths, loader.image_dir)


if __name__ == "__main__":
    main()