# Databricks notebook source
# MAGIC %md
# MAGIC # 03c - Cross Validation, TrainValidationSplit, Permutation Feature Importance
# MAGIC
# MAGIC **Input:** `t100_model_prepped` (saved by notebook 03). Nothing from notebooks 02, 03 or 03b is changed.
# MAGIC
# MAGIC **What this notebook does (all on the best model, Random Forest):**
# MAGIC | Part | Question | Rough time |
# MAGIC |---|---|---|
# MAGIC | A. TrainValidationSplit | The lab method: random 80/20 split of the training rows. Does it pick the same depth (8 vs 10)? | ~3-5 min |
# MAGIC | B. CrossValidator | The lab method, but each fold is a block of whole years (not random rows). Same question. | ~8-15 min |
# MAGIC | C. Compare | Our method (train 2003-2023, pick on 2024) vs A vs B, side by side. | ~2 min |
# MAGIC | D. Permutation Feature Importance | Shuffle one clue at a time in the 2025 test rows. How much worse does the forecast get? | ~5-10 min |
# MAGIC
# MAGIC **Why our main results don't use A or B:** both reuse rows from across time. A random split can train on
# MAGIC Nov 2024 and check on Oct 2024, which is seeing the future. Year-block folds are better but still train on later
# MAGIC years to score earlier ones. So the main results (notebook 03) use the honest version: train on the past, tune on
# MAGIC 2024, test on 2025. Here we run the lab tools anyway, to see if they agree with that choice.
# MAGIC
# MAGIC **Output tables:** `t100_cv_results`, `t100_perm_importance`.

# COMMAND ----------

import time
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit, CrossValidator

SEED = 42
TUNE_FRACTION = 0.3          # same 30% training sample notebook 03 tuned on
DEPTHS = [8, 10]             # same grid notebook 03 tried for Random Forest

# Same clue list notebook 03 used for the main models (postal_contract left out, see notebook 03).
MAIN_CLUES = [
    "wt_lag1", "wt_lag2", "wt_lag3", "wt_lag12", "wt_avg3", "wt_avg12", "wt_vs_avg12",
    "freight_lag1", "mail_lag1", "mail_avg12", "mail_share_lag1",
    "dep_lag1", "dep_avg12", "active_months_12", "route_age_months",
    "payload_per_departure", "weight_util_lag1", "cargo_config_share", "n_aircraft_types",
    "block_min_per_departure", "distance", "is_international",
    "carrier_wt_lag1", "carrier_yoy_growth", "origin_out_wt_lag1", "dest_in_wt_lag1",
    "mkt_wt_lag1", "mkt_wt_avg3", "has_market",
    "label_month_of_year", "is_peak_season",
]
CAT_G = ["carrier_g", "origin_g", "dest_g", "main_aircraft_type_g"]

data = spark.table("t100_model_prepped")      # ratio caps and "Other" groups already applied by notebook 03
train = data.filter("split = 'train'")
validate = data.filter("split = 'validate'")
test = data.filter("split = 'test'")
train_tune = train.sample(fraction=TUNE_FRACTION, seed=SEED)
CAP = 2.0 * train.agg(F.max("label")).first()[0]   # same safety rail as notebook 03

def rf_pipeline(depth=10, seed=SEED):
    """Same Random Forest setup as notebook 03. It predicts the change from last month."""
    idx = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in CAT_G]
    asm = VectorAssembler(inputCols=MAIN_CLUES + [c + "_idx" for c in CAT_G], outputCol="features")
    rf = RandomForestRegressor(featuresCol="features", labelCol="change", numTrees=30, subsamplingRate=0.7,
                               featureSubsetStrategy="onethird", maxBins=64, minInstancesPerNode=50,
                               seed=seed, maxDepth=depth)
    return Pipeline(stages=idx + [asm, rf]), rf

def score_lbs(pred_df, lag_col="wt_lag1"):
    """RMSE (k lbs) and WAPE in pounds, with the same 0 / 2x-max rails as notebook 03."""
    p = F.least(F.greatest(F.col(lag_col) + F.col("prediction"), F.lit(0.0)), F.lit(CAP))
    e = p - F.col("label")
    r = pred_df.agg(F.sqrt(F.avg(e * e)).alias("rmse"), F.sum(F.abs(e)).alias("sae"),
                    F.sum(F.abs("label")).alias("y")).first()
    return r["rmse"] / 1e3, r["sae"] / r["y"]

# RMSE on "change" = RMSE in pounds before the safety rails (last month is added to both sides).
evaluator = RegressionEvaluator(labelCol="change", predictionCol="prediction", metricName="rmse")
print("train rows:", train.count(), "| tuning sample:", train_tune.count(), "| test rows:", test.count())

# COMMAND ----------

# Serverless needs a UC volume temp path, or Spark's built-in TrainValidationSplit / CrossValidator fail
# ("SPARKML_TEMP_DFS_PATH must be set"). With this set, both built-in tools ran (Oct 18).
import os
dbutils.fs.mkdirs("/Volumes/workspace/default/t100_raw/tmp_ml")
os.environ["SPARKML_TEMP_DFS_PATH"] = "/Volumes/workspace/default/t100_raw/tmp_ml"
print("set:", os.environ["SPARKML_TEMP_DFS_PATH"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Hardware / software (for the specs slide)
# MAGIC Some of these settings don't exist on Serverless; those print "n/a".

# COMMAND ----------

def conf(k):
    try:
        return spark.conf.get(k)
    except Exception:
        return "n/a"

print("Spark version:", spark.version)
for k in ["spark.databricks.clusterUsageTags.sparkVersion",
          "spark.databricks.clusterUsageTags.clusterNodeType",
          "spark.databricks.clusterUsageTags.clusterWorkers",
          "spark.databricks.clusterUsageTags.clusterName"]:
    print(k.split(".")[-1] + ":", conf(k))

# COMMAND ----------

# MAGIC %md
# MAGIC ## A. TrainValidationSplit (lab method)
# MAGIC Random 80% of the tuning sample trains each setting, the other 20% scores it (RMSE). Rows from every year end up
# MAGIC on both sides, so this "peeks" across time. If Spark's built-in tool fails on this cluster, the same thing is
# MAGIC done by hand (and the output says which ran).

# COMMAND ----------

results = []   # (method, depth, metric_name, value, seconds, note)

pipe, rf = rf_pipeline()
grid = ParamGridBuilder().addGrid(rf.maxDepth, DEPTHS).build()

t0 = time.time()
try:
    tvs = TrainValidationSplit(estimator=pipe, estimatorParamMaps=grid, evaluator=evaluator,
                               trainRatio=0.8, seed=SEED)
    tvs_model = tvs.fit(train_tune)
    tvs_metrics = list(tvs_model.validationMetrics)
    tvs_note = "Spark TrainValidationSplit"
except Exception as e:
    print("built-in TrainValidationSplit failed, doing it by hand:", str(e)[:150])
    tr, va = train_tune.randomSplit([0.8, 0.2], seed=SEED)
    tvs_metrics = []
    for d in DEPTHS:
        p, _ = rf_pipeline(depth=d)
        tvs_metrics.append(evaluator.evaluate(p.fit(tr).transform(va)))
    tvs_note = "manual random 80/20"
secs = round(time.time() - t0, 1)
for d, m in zip(DEPTHS, tvs_metrics):
    results.append(("A. TrainValidationSplit (random 80/20)", d, "RMSE_k_lbs", m / 1e3, secs, tvs_note))
    print(f"TrainValidationSplit depth {d}: RMSE {m/1e3:,.1f}k lbs")
print("picked depth:", DEPTHS[tvs_metrics.index(min(tvs_metrics))], f"({secs}s)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## B. CrossValidator with year-block folds (lab method, time-aware version)
# MAGIC 4 folds, each a block of whole label years: 2003-2008, 2009-2013, 2014-2018, 2019-2023. Each fold takes a turn as
# MAGIC the scoring block while the other 3 train. Better than random rows (a whole block of time is held out), but it
# MAGIC still trains on later years to score earlier ones. Uses Spark's `foldCol` option; falls back to a hand loop if
# MAGIC this cluster doesn't support it.

# COMMAND ----------

yr = F.year("label_month")
cv_data = train_tune.withColumn(
    "fold", F.when(yr <= 2008, 0).when(yr <= 2013, 1).when(yr <= 2018, 2).otherwise(3).cast("int"))
cv_data.groupBy("fold").agg(F.count("*").alias("rows"), F.min("label_month").alias("from"),
                            F.max("label_month").alias("to")).orderBy("fold").show()

pipe, rf = rf_pipeline()
grid = ParamGridBuilder().addGrid(rf.maxDepth, DEPTHS).build()

t0 = time.time()
try:
    cv = CrossValidator(estimator=pipe, estimatorParamMaps=grid, evaluator=evaluator,
                        numFolds=4, foldCol="fold", seed=SEED)
    cv_model = cv.fit(cv_data)
    cv_metrics = list(cv_model.avgMetrics)
    cv_note = "Spark CrossValidator, foldCol = year block"
except Exception as e:
    print("built-in CrossValidator failed, doing it by hand:", str(e)[:150])
    cv_metrics = []
    for d in DEPTHS:
        fold_scores = []
        for k in range(4):
            p, _ = rf_pipeline(depth=d)
            m = p.fit(cv_data.filter(F.col("fold") != k))
            fold_scores.append(evaluator.evaluate(m.transform(cv_data.filter(F.col("fold") == k))))
        cv_metrics.append(sum(fold_scores) / 4)
        print(f"depth {d} fold RMSEs (k lbs):", [round(s / 1e3, 1) for s in fold_scores])
    cv_note = "manual 4-fold, year blocks"
secs = round(time.time() - t0, 1)
for d, m in zip(DEPTHS, cv_metrics):
    results.append(("B. CrossValidator (4 year-block folds)", d, "RMSE_k_lbs", m / 1e3, secs, cv_note))
    print(f"CrossValidator depth {d}: average RMSE {m/1e3:,.1f}k lbs")
print("picked depth:", DEPTHS[cv_metrics.index(min(cv_metrics))], f"({secs}s)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## C. Our method vs A vs B
# MAGIC Our method (notebook 03): train on the 30% sample of 2003-2023, score on 2024. Here it is scored by RMSE too, so
# MAGIC all three use the same yardstick. (Notebook 03 picked by WAPE; both pointed to depth 10 there.)

# COMMAND ----------

t0 = time.time()
ours = {}
for d in DEPTHS:
    p, _ = rf_pipeline(depth=d)
    ours[d] = score_lbs(p.fit(train_tune).transform(validate))
secs = round(time.time() - t0, 1)
for d in DEPTHS:
    results.append(("C. Ours: train to 2023, score 2024", d, "RMSE_k_lbs", ours[d][0], secs, f"2024 WAPE {ours[d][1]:.4f}"))

res = spark.createDataFrame(results, "method string, depth int, metric string, value double, seconds double, note string")
res.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_cv_results")

side = (spark.table("t100_cv_results")
        .groupBy("method").pivot("depth", DEPTHS).agg(F.round(F.first("value"), 1))
        .withColumnRenamed("8", "depth_8_RMSE_k").withColumnRenamed("10", "depth_10_RMSE_k")
        .withColumn("picked", F.when(F.col("depth_10_RMSE_k") <= F.col("depth_8_RMSE_k"), 10).otherwise(8))
        .join(spark.table("t100_cv_results").groupBy("method").agg(F.max("seconds").alias("seconds")), "method")
        .orderBy("method"))
side.show(truncate=False)
# Lower RMSE = better. If all three pick 10, the depth choice holds up no matter how you split the data.
# The RMSE values are NOT comparable across rows: each method scores different rows (random 20%, year blocks, 2024).

# COMMAND ----------

# MAGIC %md
# MAGIC ## D. Permutation Feature Importance (on the 2025 test rows)
# MAGIC 1. Refit the main model (Random Forest depth 10, seed 42, all of 2003-2023), same as notebook 03.
# MAGIC 2. Score 2025 normally (should match notebook 03: WAPE about 0.1766).
# MAGIC 3. For each clue: shuffle that one column across the 2025 rows (breaks its link to the answer), score again.
# MAGIC 4. Importance = how much worse RMSE and WAPE get. Bigger = the model leans on that clue more.
# MAGIC
# MAGIC Notes: one shuffle per clue (seed 42). Clues that carry the same information (wt_lag1, freight_lag1, wt_avg3)
# MAGIC split the credit, so each can look smaller than the idea they share. Last month's weight is used twice: as a clue
# MAGIC (which gets shuffled) and as the starting point the change is added to (which is NOT shuffled, so we only measure
# MAGIC the clue).

# COMMAND ----------

t0 = time.time()
pipe, _ = rf_pipeline(depth=10, seed=SEED)
pfi_model = pipe.fit(train)
fit_secs = round(time.time() - t0, 1)

key = ["carrier", "origin", "dest", "label_month"]
base = (test.select(*key, "label", "is_ups_lax", F.col("wt_lag1").alias("base_lag1"), *MAIN_CLUES, *CAT_G)
        .withColumn("rid", F.row_number().over(Window.orderBy(*key))))
base.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_perm_base")
base = spark.table("t100_perm_base")

def score_both(df):
    p = F.least(F.greatest(F.col("base_lag1") + F.col("prediction"), F.lit(0.0)), F.lit(CAP))
    e = p - F.col("label")
    u = F.col("is_ups_lax")
    r = (pfi_model.transform(df)
         .agg(F.sqrt(F.avg(e * e)).alias("rmse"), F.sum(F.abs(e)).alias("sae"), F.sum(F.abs("label")).alias("y"),
              F.sum(F.when(u, F.abs(e))).alias("u_sae"), F.sum(F.when(u, F.abs("label"))).alias("u_y"))
         .first())
    return r["rmse"] / 1e3, r["sae"] / r["y"], r["u_sae"] / r["u_y"]

b_rmse, b_wape, b_ups = score_both(base)
print(f"refit in {fit_secs}s | 2025 baseline: RMSE {b_rmse:,.1f}k, WAPE {b_wape:.4f} (nb 03: 0.1766), UPS-LAX WAPE {b_ups:.4f}")

# COMMAND ----------

perm, t0 = [], time.time()
for i, c in enumerate(MAIN_CLUES + CAT_G):
    shuffled = (base.select(c).withColumn("rid", F.row_number().over(Window.orderBy(F.rand(SEED + i)))))
    df = base.drop(c).join(shuffled, "rid")
    rmse, wape, ups = score_both(df)
    perm.append((c, rmse - b_rmse, wape - b_wape, ups - b_ups, rmse, wape))
    print(f"{i+1:2d}/{len(MAIN_CLUES) + len(CAT_G)} {c:26s} RMSE +{rmse - b_rmse:7.1f}k | WAPE +{wape - b_wape:.4f}")
print(f"done in {round(time.time() - t0)}s")

(spark.createDataFrame(perm, "clue string, rmse_increase_k double, wape_increase double, "
                             "ups_lax_wape_increase double, rmse_shuffled_k double, wape_shuffled double")
 .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_perm_importance"))

# COMMAND ----------

pi = spark.table("t100_perm_importance")
print("Top 15 clues by how much shuffling them hurts the 2025 forecast (WAPE):")
(pi.orderBy(F.desc("wape_increase"))
   .select("clue", F.round("rmse_increase_k", 1).alias("RMSE_up_k_lbs"),
           F.round("wape_increase", 4).alias("WAPE_up"),
           F.round(F.col("wape_increase") / F.lit(b_wape) * 100, 1).alias("WAPE_up_pct"),
           F.round("ups_lax_wape_increase", 4).alias("UPS_LAX_WAPE_up"))
   .show(15, truncate=False))
# Compare with notebook 03's tree importance (wt_vs_avg12 #1, then month of year, wt_lag1, carrier/origin).
# A clue near 0 (or slightly negative) means the model barely needs it: shuffling it doesn't hurt.
# UPS-LAX is only 128 rows, so read that column as a rough hint.
