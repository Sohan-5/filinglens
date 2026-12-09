"""Databricks ingestion job: EDGAR -> Delta (bronze / silver / gold).

  bronze.filings_raw   one row per filing: metadata + raw HTML (downloaded on the driver, rate-limited)
  silver.chunks        parsed, sectioned, chunked passages (same parser as the local pipeline)
  gold.section_stats   per company / year / section counts, for monitoring corpus drift

On Databricks (Free Edition works for this size):
    python ingest_job.py --catalog main --schema filinglens
    with FILINGLENS_SEC_USER_AGENT set as a job environment variable / secret.

Locally or in CI (no workspace, no network):
    python pipelines/databricks/ingest_job.py --local --sample 200 --out /tmp/delta
which starts from the committed chunk corpus and exercises the Spark + Delta writes.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

CHUNK_SCHEMA = (
    "chunk_id string, ticker string, company string, cik long, form string, fiscal_year int, filing_date string, "
    "accession string, section string, section_title string, page int, url string, text string"
)


def get_spark(local: bool):
    from pyspark.sql import SparkSession

    if not local:
        return SparkSession.builder.getOrCreate()  # Databricks provides Spark + Delta
    from delta import configure_spark_with_delta_pip

    b = (SparkSession.builder.master("local[2]").appName("filinglens-ingest")
         .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
         .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
         .config("spark.sql.shuffle.partitions", "4"))
    return configure_spark_with_delta_pip(b).getOrCreate()


def parse_partition(rows_iter):
    """mapInPandas UDF: raw filing rows -> chunk rows, using the shared parser."""
    import pandas as pd

    from filinglens.ingest import parse_filing

    words = int(os.environ.get("FILINGLENS_CHUNK_WORDS", 220))
    overlap = int(os.environ.get("FILINGLENS_CHUNK_OVERLAP", 40))
    for pdf in rows_iter:
        out = []
        for r in pdf.to_dict("records"):
            meta = {k: r[k] for k in ("ticker", "cik", "company", "form", "fiscal_year", "filing_date", "accession", "url")}
            out.extend(parse_filing(r["html"], meta, words, overlap))
        yield pd.DataFrame(out, columns=[c.split()[0] for c in CHUNK_SCHEMA.split(", ")])


def bronze_from_edgar(spark, per_company: int):
    from filinglens.companies import COMPANIES
    from filinglens.config import get_settings
    from filinglens.edgar.client import EdgarClient
    from filinglens.ingest import iter_filings

    s = get_settings()
    client = EdgarClient(s.sec_user_agent, Path("/tmp/filinglens_raw"), max_rps=s.sec_max_rps)
    rows = [{**meta, "html": html.decode("utf-8", "ignore")} for html, meta in
            iter_filings(client, COMPANIES, ("10-K",), per_company)]
    return spark.createDataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--out", default="/tmp/delta")
    ap.add_argument("--catalog", default="main")
    ap.add_argument("--schema", default="filinglens")
    ap.add_argument("--per-company", type=int, default=2)
    a = ap.parse_args()

    from pyspark.sql import functions as F

    spark = get_spark(a.local)

    if a.local:
        with gzip.open(ROOT / "data" / "corpus" / "chunks.jsonl.gz", "rt", encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        if a.sample:
            rows = rows[: a.sample]
        silver = spark.createDataFrame(rows, schema=CHUNK_SCHEMA)
        target = lambda name: ("path", f"{a.out}/{name}")  # noqa: E731
    else:
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {a.catalog}.{a.schema}")
        bronze = bronze_from_edgar(spark, a.per_company)
        bronze.write.format("delta").mode("overwrite").saveAsTable(f"{a.catalog}.{a.schema}.filings_raw")
        silver = bronze.repartition(8).mapInPandas(parse_partition, schema=CHUNK_SCHEMA)
        target = lambda name: ("table", f"{a.catalog}.{a.schema}.{name}")  # noqa: E731

    silver = silver.withColumn("n_words", F.size(F.split("text", r"\s+")))
    gold = (silver.groupBy("ticker", "fiscal_year", "section", "section_title")
            .agg(F.count("*").alias("chunks"), F.sum("n_words").alias("words"), F.min("page").alias("first_page")))

    for name, df in (("chunks", silver), ("section_stats", gold)):
        kind, where = target(name)
        w = df.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
        w.save(where) if kind == "path" else w.saveAsTable(where)
        print(f"wrote {name}: {df.count()} rows -> {where}")

    if a.local:  # read back to prove the Delta tables are valid
        back = spark.read.format("delta").load(f"{a.out}/chunks")
        assert back.count() == silver.count()
        back.groupBy("ticker").count().orderBy("ticker").show()
    spark.stop()


if __name__ == "__main__":
    main()
