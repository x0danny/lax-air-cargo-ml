# Databricks notebook source
# MAGIC %md
# MAGIC # 09 - Export the LAX rows for spark-submit (run once in Databricks)
# MAGIC
# MAGIC Dr. Woo asked for the models to run with **spark-submit** on the lab cluster (HDFS). This cell exports the exact
# MAGIC rows notebook 03e trained and scored on (`t100_lax_rows`), as ONE parquet file you can download and copy to HDFS.
# MAGIC
# MAGIC - Big-data step (2.58 GB raw -> cleaned -> features) stays in Databricks notebooks 01-03. That is the data
# MAGIC   engineering. The cluster run uses the small model-ready file (about 7,268 rows), as planned.
# MAGIC - Adds one column, `cap_lbs` = the safety cap 03e used (2x the biggest training month in the NATIONAL data).
# MAGIC   The LAX file alone can't recompute it, so it travels with the rows.

# COMMAND ----------

from pyspark.sql import functions as F

OUT = "/Volumes/workspace/default/t100_raw/figures/lax_rows.parquet"

data = spark.table("t100_model_prepped")
cap = 2.0 * data.filter("split = 'train'").agg(F.max("label")).first()[0]

lax = spark.table("t100_lax_rows").withColumn("cap_lbs", F.lit(float(cap)))
counts = {r["split"]: r["n"] for r in lax.groupBy("split").agg(F.count("*").alias("n")).collect()}
print("rows per split:", counts, "| total:", sum(counts.values()))
print("expected: train 6441, validate 323, test 354, demo_2026 150 (total 7268)")
print(f"cap_lbs: {cap:,.0f}")

# Spark writes the file (toPandas() fails on Serverless with "PlanMetrics is not JSON serializable").
# coalesce(1) = one part file; then copy it to a clean name you can download.
TMP = "/Volumes/workspace/default/t100_raw/figures/lax_rows_spark"
lax.coalesce(1).write.mode("overwrite").parquet(TMP)
parts = [f.path for f in dbutils.fs.ls(TMP) if f.name.startswith("part-") and f.name.endswith(".parquet")]
assert len(parts) == 1, f"expected 1 part file, found {len(parts)}: {parts}"
try:
    dbutils.fs.rm(OUT)          # remove an old copy if there is one, so the new file replaces it
except Exception:
    pass
dbutils.fs.cp(parts[0], OUT)

check = spark.read.parquet(OUT)
n = check.count()
print("saved:", OUT, f"({n:,} rows, {len(check.columns)} columns)")
assert n == sum(counts.values()), "row count changed during export - stop and look"
print("Download it: Catalog > workspace > default > t100_raw > figures > lax_rows.parquet > Download")
