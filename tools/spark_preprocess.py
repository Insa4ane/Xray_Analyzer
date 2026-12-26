import argparse

import fsspec
import pandas as pd
from pyspark.sql import SparkSession

from DataLoader.preprocess import preprocess_bytes


def make_worker(prefix, size):
    def process(batches):
        for batch in batches:
            rows = []
            for path in batch["path"]:
                try:
                    with fsspec.open(f"{prefix}/{path}", "rb") as f:
                        img = preprocess_bytes(f.read(), size)
                except Exception as e:
                    print(f"Cannot read {path}: {e}")
                    img = None
                if img is not None:
                    rows.append((path, img.tobytes()))
            yield pd.DataFrame(rows, columns=["path", "img"])
    return process


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--partitions", type=int, default=8)
    args = parser.parse_args()

    spark = (SparkSession.builder.appName("xray-preprocess")
             .config("spark.sql.execution.arrow.maxRecordsPerBatch", "256")
             .getOrCreate())
    index = spark.read.parquet(args.index).select("path").repartition(args.partitions)
    worker = make_worker(args.input.rstrip("/"), args.size)
    (index.mapInPandas(worker, schema="path string, img binary")
          .write.mode("overwrite").parquet(args.output))

    expected, done = index.count(), spark.read.parquet(args.output).count()
    print(f"DONE: {done} of {expected} images, {expected - done} failed")
    spark.stop()


if __name__ == "__main__":
    main()