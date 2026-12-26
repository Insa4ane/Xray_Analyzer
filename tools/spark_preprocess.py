import argparse

import fsspec
import pandas as pd
from pyspark.sql import SparkSession

from DataLoader.preprocess import preprocess_bytes


def make_worker(prefix, size, project=None):
    options = {"requester_pays": project} if project else {}

    def process(batches):
        for batch in batches:
            rows = []
            for path in batch["path"]:
                try:
                    with fsspec.open(f"{prefix}/{path}", "rb", **options) as f:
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
    parser.add_argument("--project")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--memory", default="1g")
    args = parser.parse_args()

    builder = (SparkSession.builder.appName("xray-preprocess")
               .config("spark.driver.memory", args.memory)
               .config("spark.sql.execution.arrow.maxRecordsPerBatch", "256"))
    if args.threads:
        builder = builder.master(f"local[{args.threads}]")
    spark = builder.getOrCreate()
    index = spark.read.parquet(args.index).select("path")
    if args.limit:
        index = index.orderBy("path").limit(args.limit)
    index = index.repartition(args.partitions).cache()
    worker = make_worker(args.input.rstrip("/"), args.size, args.project)
    (index.mapInPandas(worker, schema="path string, img binary")
          .write.mode("overwrite").parquet(args.output))

    expected, done = index.count(), spark.read.parquet(args.output).count()
    print(f"DONE: {done} of {expected} images, {expected - done} failed")
    spark.stop()


if __name__ == "__main__":
    main()