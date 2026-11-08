# Databricks notebook source
# MAGIC %md
# MAGIC # 03e - The five models, trained on UPS + FedEx at LAX only
# MAGIC
# MAGIC **Why this notebook exists (Oct 22, 2026):** Dr. Woo approved focusing the project on UPS and FedEx at LAX.
# MAGIC The full 2.58 GB raw T-100 download is still loaded and cleaned by notebooks 01-02 (that is the data engineering
# MAGIC step he described). Notebook 03d showed the national training pool did not reliably beat LAX-only training, so the
# MAGIC main models now learn only from UPS + FedEx LAX route-months.
# MAGIC
# MAGIC **Input:** `t100_model_prepped` (saved by notebook 03). Nothing from earlier notebooks is changed.
# MAGIC
# MAGIC **Same as notebook 03:** five models, same clues (postal flag left out), same target (next month's pounds),
# MAGIC same safety rails, same three baselines, same time split (train 2003-2023, pick settings on 2024, test 2025,
# MAGIC demo Jan-Jun 2026).
# MAGIC
# MAGIC **What changes:** training rows = UPS (5X) + FedEx (FX) routes touching LAX only (about 6,441 route-months).
# MAGIC Settings are picked by 2024 WAPE on those same LAX rows.
# MAGIC Note on wording: the models train on LAX rows only, but four clues (`carrier_wt_lag1`, `carrier_yoy_growth`,
# MAGIC `origin_out_wt_lag1`, `dest_in_wt_lag1`) were built earlier from wider carrier / airport totals. They describe
# MAGIC last month's activity around the route; no other route's rows are used for training.
# MAGIC
# MAGIC **Run order:** run Step 1 first and check it prints `ALL DATA CHECKS PASSED`. Then run the rest.
# MAGIC
# MAGIC | Step | What it does | Rubric item |
# MAGIC |---|---|---|
# MAGIC | 1 | Pull the LAX rows, checks | Data engineering |
# MAGIC | 2 | Tune all five models on 2024 | Spark ML, >= 4 algorithms |
# MAGIC | 3 | Final fit, score 2024 / 2025 / 2026 vs 3 baselines (RF and GBT with 3 seeds) | Train/test, metrics, comparison tables |
# MAGIC | 4 | Side by side: national models (notebook 03) vs LAX-only models, same rows | Comparison table |
# MAGIC | 5 | Tree feature importance | Influential columns |
# MAGIC | 6 | TrainValidationSplit + CrossValidator (lab tools) on Random Forest | CV + TVS |
# MAGIC | 7 | Permutation importance on the best model, 2025 rows | Influential columns |
# MAGIC | 8 | Training time + summary numbers for slides | Runtime + metrics |
# MAGIC
# MAGIC **Rough run time on Databricks Free Edition:** 15-30 minutes total (small data, but each Spark fit has overhead).
# MAGIC Set `RUN_CV` or `RUN_PERM` to False to skip Steps 6 or 7.
# MAGIC
# MAGIC **Honest framing:** 2024-2026 results were already looked at in earlier notebooks, so this is an exploratory case
# MAGIC study, not an untouched final exam. UPS-LAX is about 7 routes and FedEx-LAX about 19, so per-carrier numbers are hints.
# MAGIC
# MAGIC **Output tables:** `t100_lax_rows`, `t100_lax_tuning`, `t100_lax_predictions`, `t100_lax_model_scores`,
# MAGIC `t100_lax_vs_national`, `t100_lax_feature_importance`, `t100_lax_cv_results`, `t100_lax_perm_importance`.

# COMMAND ----------

import os
import time
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import (LinearRegression, GeneralizedLinearRegression,
                                   DecisionTreeRegressor, RandomForestRegressor, GBTRegressor)
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit, CrossValidator

SEED = 42
SEEDS = [42, 1, 2]        # Random Forest and GBT are fit 3 times; Spark trees move a little from seed to seed
MAX_BINS = 64
RUN_CV = True             # Step 6
RUN_PERM = True           # Step 7

# Same clue list as notebooks 03 / 03c / 03d (postal_contract left out, see notebook 03 top cell).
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
LINEAR_DROP = {"freight_lag1", "wt_avg3", "is_peak_season", "label_month_of_year"}   # exact twins, see notebook 03
LOG_COLS = ["wt_lag1", "wt_lag2", "wt_lag3", "wt_lag12", "wt_avg3", "wt_avg12",
            "freight_lag1", "mail_lag1", "mail_avg12", "dep_lag1", "dep_avg12",
            "route_age_months", "payload_per_departure", "block_min_per_departure", "distance",
            "carrier_wt_lag1", "carrier_yoy_growth", "origin_out_wt_lag1", "dest_in_wt_lag1",
            "mkt_wt_lag1", "mkt_wt_avg3"]

KEY = ["carrier", "origin", "dest", "label_month"]
KEEP = ["carrier", "origin", "dest", "route", "label_month", "split", "is_ups_lax", "is_fedex_lax", "label", "wt_lag1"]
MODEL_NAMES = ["Linear Regression", "Generalized Linear Regression", "Decision Tree",
               "Random Forest", "Gradient-Boosted Trees"]
BASELINES = {"last_month": "wt_lag1", "same_month_last_year": "wt_lag12", "avg_12_months": "wt_avg12"}
PERIOD = {"validate": "2024 (picks settings)", "test": "2025", "demo_2026": "2026 Jan-Jun"}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Pull the UPS + FedEx LAX rows
# MAGIC The safety cap (2x the biggest month any route carried in national training) is kept the same as notebooks
# MAGIC 03 and 03d so the numbers stay comparable.

# COMMAND ----------

for t in ["t100_model_prepped", "t100_predictions"]:
    assert spark.catalog.tableExists(t), f"missing table {t} - run notebooks 01-03 first"
print("required tables found: t100_model_prepped, t100_predictions")

data = spark.table("t100_model_prepped")
CAP = 2.0 * data.filter("split = 'train'").agg(F.max("label")).first()[0]
lax = F.col("is_ups_lax") | F.col("is_fedex_lax")

data.filter(lax).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_rows")
lax_data = spark.table("t100_lax_rows")

train = lax_data.filter("split = 'train'")
validate = lax_data.filter("split = 'validate'")
test = lax_data.filter("split = 'test'")
scored = lax_data.filter(F.col("split").isin(*PERIOD.keys()))

print("prediction cap (lbs):", f"{CAP:,.0f}")
(lax_data.groupBy("split")
 .agg(F.count("*").alias("rows"),
      F.sum(F.col("is_ups_lax").cast("int")).alias("UPS_rows"),
      F.sum(F.col("is_fedex_lax").cast("int")).alias("FedEx_rows"),
      F.countDistinct("carrier", "origin", "dest").alias("routes"),
      F.min("label_month").alias("from"), F.max("label_month").alias("to"))
 .orderBy("split").show(truncate=False))

n_train = train.count()
print(f"training rows: {n_train:,}  (notebook 03d had 6,441)")
print("training rows after Dec 2023 (must be 0):",
      train.filter(F.col("label_month") > F.to_date(F.lit("2023-12-01"))).count())
print("scoring rows 2024 / 2025 / 2026 (03d had 323 / 354 / 150):",
      validate.count(), "/", test.count(), "/", lax_data.filter("split = 'demo_2026'").count())

# --- Data checks BEFORE any training. Any failure stops the notebook here. ---
bad_carrier = lax_data.filter(~F.col("carrier").isin("5X", "FX")).count()
bad_airport = lax_data.filter((F.col("origin") != "LAX") & (F.col("dest") != "LAX")).count()
bad_flag = lax_data.filter((F.col("is_ups_lax") & (F.col("carrier") != "5X"))
                           | (F.col("is_fedex_lax") & (F.col("carrier") != "FX"))).count()
dupes = lax_data.groupBy(*KEY).count().filter("count > 1").count()
blanks = lax_data.select([F.sum(F.col(c).isNull().cast("int")).alias(c)
                          for c in ["label", "wt_lag1", "wt_lag12", "wt_avg12"]]).first().asDict()
print("rows not UPS (5X) or FedEx (FX) (must be 0):", bad_carrier)
print("rows not touching LAX (must be 0):", bad_airport)
print("UPS/FedEx flag mismatches (must be 0):", bad_flag)
print("duplicate carrier-route-months (must be 0):", dupes)
print("blank answer / baseline values (must all be 0):", blanks)

_e = test.agg(F.sum(F.abs(F.col("wt_lag1") - F.col("label"))).alias("e"), F.sum(F.abs("label")).alias("y")).first()
lm_2025 = _e["e"] / _e["y"]
print(f"2025 'same as last month' WAPE, both carriers = {lm_2025:.4f} (notebook 03d: 0.1128)")

assert bad_carrier == 0 and bad_airport == 0 and bad_flag == 0 and dupes == 0, "row filter check failed - stop and look"
assert all(v == 0 for v in blanks.values()), "blank values in answer/baseline columns - stop and look"
assert n_train > 0, "no training rows"
assert abs(lm_2025 - 0.1128) < 0.0005, "baseline does not match 03d - the data changed, stop and look"
print("ALL DATA CHECKS PASSED - safe to continue")

# Clues that never change in the LAX training rows break the straight-line models' math. Leave them out of LR / GLR.
_cands = MAIN_CLUES + ["log_" + c for c in LOG_COLS]
_sd = train.agg(*[F.stddev(c).alias(c) for c in _cands]).first()
ZERO_VAR = {c for c in _cands if not _sd[c]}
print("clues with no variation in LAX training (left out of LR/GLR):", sorted(ZERO_VAR))

# COMMAND ----------

# Serverless needs a UC volume temp path or Spark's TrainValidationSplit / CrossValidator fail (found Oct 18, 03c).
try:
    dbutils.fs.mkdirs("/Volumes/workspace/default/t100_raw/tmp_ml")
    os.environ["SPARKML_TEMP_DFS_PATH"] = "/Volumes/workspace/default/t100_raw/tmp_ml"
    print("set:", os.environ["SPARKML_TEMP_DFS_PATH"])
except Exception as e:
    print("could not set temp path (Step 6 will fall back to hand loops):", str(e)[:150])

# COMMAND ----------

# MAGIC %md
# MAGIC ## How each model is set up (same as notebook 03)
# MAGIC - Linear Regression, Decision Tree, Random Forest, GBT predict the **change from last month**; final answer =
# MAGIC   last month + predicted change.
# MAGIC - Generalized Linear Regression predicts the weight itself (Poisson / Tweedie / log-Gaussian, best one kept).
# MAGIC - Every prediction is kept between 0 and the cap.

# COMMAND ----------

def build(kind, params, clues=MAIN_CLUES, seed=SEED):
    """Return (pipeline, feature names in vector order)."""
    linear = kind in ("lr", "glr")
    cats = CAT_G + (["month_g"] if linear else [])
    stages = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cats]
    if linear:
        stages.append(OneHotEncoder(inputCols=[c + "_idx" for c in cats],
                                    outputCols=[c + "_vec" for c in cats], handleInvalid="keep"))
        cat_feats = [c + "_vec" for c in cats]
        num = [c for c in clues if c not in LINEAR_DROP]
        if kind == "glr":
            num = [("log_" + c if c in LOG_COLS else c) for c in num]
        num = [c for c in num if c not in ZERO_VAR]
    else:
        cat_feats = [c + "_idx" for c in cats]
        num = list(clues)
    stages.append(VectorAssembler(inputCols=num + cat_feats, outputCol="features", handleInvalid="error"))

    params = dict(params)
    variant = params.pop("variant", None)
    label = {"tweedie": "label_m", "poisson": "label_m", "gaussian_log": "log_label"}.get(variant, "change")
    common = dict(featuresCol="features", labelCol=label)
    if kind in ("dt", "rf", "gbt"):
        params = {**dict(maxBins=MAX_BINS, minInstancesPerNode=50, seed=seed), **params}

    if kind == "lr":
        est = LinearRegression(maxIter=100, elasticNetParam=0.0, **common, **params)
    elif kind == "glr" and variant == "tweedie":
        est = GeneralizedLinearRegression(family="tweedie", variancePower=1.5, linkPower=0.0,
                                          maxIter=50, **common, **params)
    elif kind == "glr" and variant == "poisson":
        est = GeneralizedLinearRegression(family="poisson", link="log", maxIter=50, **common, **params)
    elif kind == "glr" and variant == "gaussian_log":
        est = GeneralizedLinearRegression(family="gaussian", link="identity", maxIter=50, **common, **params)
    elif kind == "dt":
        est = DecisionTreeRegressor(**common, **params)
    elif kind == "rf":
        est = RandomForestRegressor(numTrees=30, subsamplingRate=0.7, featureSubsetStrategy="onethird",
                                    **common, **params)
    elif kind == "gbt":
        est = GBTRegressor(maxIter=50, stepSize=0.1, subsamplingRate=0.8, **common, **params)
    else:
        raise ValueError(f"unknown model kind {kind} / variant {variant}")
    return Pipeline(stages=stages + [est]), num + cat_feats


def to_lbs(variant, base="wt_lag1"):
    """Model output -> pounds next month (before the safety rails)."""
    p = F.col("prediction")
    if variant in ("tweedie", "poisson"):
        return p * 1e6
    if variant == "gaussian_log":
        return F.expm1(p)
    return F.col(base) + p


def clip(expr):
    return F.least(F.greatest(expr, F.lit(0.0)), F.lit(CAP))


def predict(model, df, name, variant=None, seed=0):
    return model.transform(df).select(*KEEP, F.lit(name).alias("model"), F.lit(seed).alias("seed"),
                                      clip(to_lbs(variant)).alias("pred"))


def wape(pred_df):
    r = pred_df.agg(F.sum(F.abs(F.col("pred") - F.col("label"))).alias("e"), F.sum(F.abs("label")).alias("y")).first()
    return r["e"] / r["y"] if r["y"] else None

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Tune each model on 2024 (UPS + FedEx LAX rows)
# MAGIC Every setting trains on all LAX training rows (2003-2023) and is scored by 2024 WAPE. Lowest wins.
# MAGIC The grids are a little wider than notebook 03 because the data is small enough to try more.
# MAGIC
# MAGIC | Model | Settings tried |
# MAGIC |---|---|
# MAGIC | Linear Regression | regParam 0, 0.01, 0.1 |
# MAGIC | Generalized LR | Poisson / Tweedie / log-Gaussian (regParam 0.01) |
# MAGIC | Decision Tree | depth 4, 6, 8 x min rows per leaf 10, 50 |
# MAGIC | Random Forest | depth 6, 8, 10 x min rows per leaf 10, 50 |
# MAGIC | GBT | depth 3, 4, 6 (min rows per leaf 10) |

# COMMAND ----------

MODELS = {
    "Linear Regression": ("lr", [{"regParam": 0.0}, {"regParam": 0.01}, {"regParam": 0.1}]),
    "Generalized Linear Regression": ("glr", [{"variant": "poisson", "regParam": 0.01},
                                              {"variant": "tweedie", "regParam": 0.01},
                                              {"variant": "gaussian_log", "regParam": 0.01}]),
    "Decision Tree": ("dt", [{"maxDepth": d, "minInstancesPerNode": m} for d in [4, 6, 8] for m in [10, 50]]),
    "Random Forest": ("rf", [{"maxDepth": d, "minInstancesPerNode": m} for d in [6, 8, 10] for m in [10, 50]]),
    "Gradient-Boosted Trees": ("gbt", [{"maxDepth": d, "minInstancesPerNode": 10} for d in [3, 4, 6]]),
}

tuning, best = [], {}
for name, (kind, grid) in MODELS.items():
    for params in grid:
        pipe, _ = build(kind, params)
        t0 = time.time()
        try:
            m = pipe.fit(train)
            score = wape(predict(m, validate, name, params.get("variant")))
        except Exception as e:
            print(f"{name} {params} FAILED: {str(e)[:200]}")
            score = None
        secs = round(time.time() - t0, 1)
        tuning.append((name, str(params), score, secs))
        print(f"{name:30s} {str(params):48s} 2024 WAPE {'failed' if score is None else f'{score:.4f}'}  ({secs}s)")
        if score is not None and (name not in best or score < best[name][1]):
            best[name] = (params, score)

spark.createDataFrame(tuning, "model string, params string, wape_2024 double, seconds double") \
     .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_tuning")
print("\nWinning settings:")
for k, v in best.items():
    print(f"  {k:30s} {v[0]}  (2024 WAPE {v[1]:.4f})")

# All five models must have at least one working setting. (One GLR version failing is fine if another works.)
missing = [m for m in MODEL_NAMES if m not in best]
assert not missing, f"these models failed every setting: {missing} - stop and look"
print("all five models have a working setting")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Final fit on all 2003-2023 LAX rows, score 2024 / 2025 / 2026
# MAGIC Random Forest and GBT are fit with 3 seeds (42, 1, 2); tables show the average and the best-worst range.
# MAGIC Linear Regression, GLR and the Decision Tree have no random part, so they are fit once.

# COMMAND ----------

fitted, fit_secs = {}, {}
first = True
for name, (kind, _) in MODELS.items():
    if name not in best:
        print(f"{name}: every setting failed, skipped")
        continue
    params = best[name][0]
    variant = params.get("variant")
    for sd in (SEEDS if kind in ("rf", "gbt") else [SEED]):
        pipe, feats = build(kind, params, seed=sd)
        t0 = time.time()
        m = pipe.fit(train)
        secs = round(time.time() - t0, 1)
        if sd == SEED:
            fitted[name] = (m, kind, feats, variant)
            fit_secs[name] = secs
        out = predict(m, scored, name, variant, seed=sd if kind in ("rf", "gbt") else 0)
        w = out.write.mode("overwrite").option("overwriteSchema", "true") if first else out.write.mode("append")
        w.saveAsTable("t100_lax_predictions")
        first = False
        print(f"{name:30s} seed {sd:2d}: trained on {n_train:,} rows in {secs}s")

for bname, col in BASELINES.items():
    (scored.select(*KEEP, F.lit(bname).alias("model"), F.lit(0).alias("seed"), F.col(col).cast("double").alias("pred"))
     .write.mode("append").saveAsTable("t100_lax_predictions"))

_p = spark.table("t100_lax_predictions")
_bad = _p.filter(F.col("pred").isNull() | F.isnan("pred") | F.col("label").isNull()).count()
_per = sorted({r["n"] for r in _p.groupBy("model", "seed").agg(F.count("*").alias("n")).collect()})
print("blank/NaN predictions:", _bad, "| rows per model+seed:", _per)
assert _bad == 0 and len(_per) == 1, "prediction check failed - stop and look"

# COMMAND ----------

def add_slices(df):
    return (df.withColumn("slice", F.lit("UPS+FedEx LAX"))
            .unionByName(df.filter("is_ups_lax").withColumn("slice", F.lit("UPS-LAX")))
            .unionByName(df.filter("is_fedex_lax").withColumn("slice", F.lit("FedEx-LAX"))))


def score(df, group):
    """RMSE, MAE (thousands of lbs), R2 and WAPE. Same formulas as notebook 03."""
    y, e = F.col("label"), F.col("pred") - F.col("label")
    return (df.groupBy(*group)
            .agg(F.count("*").alias("rows"), F.var_pop(y).alias("_var"), F.sum(F.abs(y)).alias("_sy"),
                 F.sum(e * e).alias("_sse"), F.sum(F.abs(e)).alias("_sae"))
            .select(*group, "rows",
                    (F.sqrt(F.col("_sse") / F.col("rows")) / 1e3).alias("rmse_k"),
                    (F.col("_sae") / F.col("rows") / 1e3).alias("mae_k"),
                    (1 - F.col("_sse") / (F.col("_var") * F.col("rows"))).alias("r2"),
                    (F.col("_sae") / F.col("_sy")).alias("wape")))


per_seed = score(add_slices(spark.table("t100_lax_predictions")), ["split", "slice", "model", "seed"])
summary = (per_seed.groupBy("split", "slice", "model")
           .agg(F.first("rows").alias("rows"), F.count("*").alias("seeds"),
                F.avg("wape").alias("wape"), F.min("wape").alias("wape_best"), F.max("wape").alias("wape_worst"),
                F.avg("rmse_k").alias("rmse_k"), F.avg("mae_k").alias("mae_k"), F.avg("r2").alias("r2")))
lm = summary.filter(F.col("model") == "last_month").select("split", "slice", F.col("wape").alias("_lm"))
summary = (summary.join(lm, ["split", "slice"], "left")
           .withColumn("vs_last_month_pct", (1 - F.col("wape") / F.col("_lm")) * 100).drop("_lm"))
summary.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_model_scores")
ms = spark.table("t100_lax_model_scores")

_lm25 = ms.filter((F.col("split") == "test") & (F.col("slice") == "UPS+FedEx LAX") & (F.col("model") == "last_month")).first()
print(f"Self-check: scored 2025 last-month WAPE {_lm25['wape']:.4f} must equal Step 1's {lm_2025:.4f}")
assert abs(_lm25["wape"] - lm_2025) < 1e-9, "scoring table does not match Step 1 - stop and look"

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results
# MAGIC `vs_last_month_pct` = how much less error than "same as last month" (positive = better, negative = worse).
# MAGIC `wape_best` / `wape_worst` = range across seeds (same number for one-seed models).
# MAGIC Read RMSE too: a model can tie on WAPE and still make a few much bigger misses.

# COMMAND ----------

order = (F.when(F.col("model") == "last_month", 0)
         .when(F.col("model").isin(list(BASELINES)), 1).otherwise(2))
for split in ["test", "demo_2026", "validate"]:
    for sl in ["UPS+FedEx LAX", "UPS-LAX", "FedEx-LAX"]:
        print(f"\n=== {PERIOD[split]} | {sl} ===")
        (ms.filter((F.col("split") == split) & (F.col("slice") == sl))
         .orderBy(order, "wape")
         .select("model", "rows", "seeds",
                 F.round("wape", 4).alias("WAPE"), F.round("wape_best", 4).alias("best_seed"),
                 F.round("wape_worst", 4).alias("worst_seed"),
                 F.round("rmse_k", 1).alias("RMSE_k_lbs"), F.round("mae_k", 1).alias("MAE_k_lbs"),
                 F.round("r2", 3).alias("R2"), F.round("vs_last_month_pct", 1).alias("vs_last_month_pct"))
         .show(truncate=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - National models (notebook 03) vs LAX-only models, on the exact same rows
# MAGIC Notebook 03's models trained on 1M+ national route-months and picked settings by all-routes 2024 WAPE, with one
# MAGIC seed. Here they are scored only on the UPS + FedEx LAX rows. This is a side-by-side for the paper, not a second
# MAGIC fair contest (03d is the fair contest for Random Forest).

# COMMAND ----------

lax_keys = scored.select(*KEY, "split", "is_ups_lax", "is_fedex_lax", "label")
n_scored = scored.count()
nat_all = (spark.table("t100_predictions").filter(F.col("model").isin(MODEL_NAMES))
           .select(*KEY, "model", "pred"))
nat = nat_all.join(lax_keys, KEY)

# Key check: every national model must cover every LAX scoring row exactly once (no missing, no doubles).
cover = {r["model"]: (r["n"], r["keys"]) for r in
         nat.groupBy("model").agg(F.count("*").alias("n"), F.countDistinct(*KEY).alias("keys")).collect()}
print("LAX scoring rows:", n_scored)
for mname in MODEL_NAMES:
    print(f"  {mname:30s} matched rows / distinct keys: {cover.get(mname, (0, 0))}")
keys_ok = all(cover.get(mn, (0, 0)) == (n_scored, n_scored) for mn in MODEL_NAMES)

if keys_ok:
    print("key check passed: national and LAX-only models scored the exact same route-months")
    nat_scores = score(add_slices(nat), ["split", "slice", "model"]).withColumn("trained_on", F.lit("national"))
    lax_scores = ms.filter(F.col("model").isin(MODEL_NAMES)).select(
        "split", "slice", "model", "rows", "rmse_k", "mae_k", "r2", "wape").withColumn("trained_on", F.lit("LAX only"))
    nat_scores.unionByName(lax_scores).write.mode("overwrite").option("overwriteSchema", "true") \
        .saveAsTable("t100_lax_vs_national")
else:
    print("KEY CHECK FAILED - national predictions don't line up with the LAX rows. Step 4 table skipped; "
          "paste this output back. The rest of the notebook still runs.")

for split in (["test", "demo_2026"] if keys_ok else []):
    print(f"\n=== {PERIOD[split]} | WAPE by training data (lower is better) ===")
    (spark.table("t100_lax_vs_national").filter(F.col("split") == split)
     .groupBy("model", "trained_on")
     .pivot("slice", ["UPS+FedEx LAX", "UPS-LAX", "FedEx-LAX"]).agg(F.round(F.first("wape"), 4))
     .orderBy("model", "trained_on").show(truncate=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 - What the tree models paid attention to (built-in importance, seed 42)

# COMMAND ----------

imp_rows = []
for name in ["Decision Tree", "Random Forest", "Gradient-Boosted Trees"]:
    if name in fitted:
        m, kind, feats, _ = fitted[name]
        vals = m.stages[-1].featureImportances.toArray()
        imp_rows += [(name, f, float(v)) for f, v in zip(feats, vals)]
if imp_rows:
    spark.createDataFrame(imp_rows, "model string, clue string, importance double") \
         .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_feature_importance")
    fi = spark.table("t100_lax_feature_importance")
    for name in ["Decision Tree", "Random Forest", "Gradient-Boosted Trees"]:
        print(f"\n=== {name}: top 10 clues ===")
        (fi.filter(F.col("model") == name).orderBy(F.desc("importance"))
         .select("clue", F.round("importance", 3).alias("importance")).show(10, truncate=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 - Lab tools: TrainValidationSplit and CrossValidator (Random Forest)
# MAGIC Same question as 03c, now on LAX rows: do the lab tools pick the same depth as our "train to 2023, pick on 2024"
# MAGIC method? Min rows per leaf is fixed at the value Step 2 picked.
# MAGIC - **TVS:** random 80/20 split of the LAX training rows (mixes years, so it peeks across time).
# MAGIC - **CV:** 4 folds, each a block of whole years (2003-08, 2009-13, 2014-18, 2019-23).
# MAGIC Scored by RMSE on the change from last month (same as RMSE in pounds before the safety rails).
# MAGIC RMSE values are not comparable across methods: each scores different rows.
# MAGIC
# MAGIC **Course-method demonstration only.** Both lab tools can train on later years and check earlier ones (year
# MAGIC blocks reduce this, they don't remove it). All forecasting conclusions come from the chronological evaluation
# MAGIC (train 2003-2023, pick on 2024, test 2025 / 2026), not from this step.

# COMMAND ----------

DEPTHS = [6, 8, 10]
cv_results = []
if RUN_CV and "Random Forest" in best:
    rf_min = best["Random Forest"][0].get("minInstancesPerNode", 50)
    evaluator = RegressionEvaluator(labelCol="change", predictionCol="prediction", metricName="rmse")

    def rf_pipe(depth=None):
        p = {"minInstancesPerNode": rf_min}
        if depth:
            p["maxDepth"] = depth
        return build("rf", p)[0]

    # A. TrainValidationSplit
    pipe = rf_pipe(10)
    grid = ParamGridBuilder().addGrid(pipe.getStages()[-1].maxDepth, DEPTHS).build()
    t0 = time.time()
    try:
        tvs_metrics = list(TrainValidationSplit(estimator=pipe, estimatorParamMaps=grid, evaluator=evaluator,
                                                trainRatio=0.8, seed=SEED).fit(train).validationMetrics)
        note = "Spark TrainValidationSplit"
    except Exception as e:
        print("built-in TVS failed, doing it by hand:", str(e)[:150])
        tr, va = train.randomSplit([0.8, 0.2], seed=SEED)
        tvs_metrics = [evaluator.evaluate(rf_pipe(d).fit(tr).transform(va)) for d in DEPTHS]
        note = "manual random 80/20"
    secs = round(time.time() - t0, 1)
    cv_results += [("A. TrainValidationSplit (random 80/20)", d, v / 1e3, secs, note) for d, v in zip(DEPTHS, tvs_metrics)]

    # B. CrossValidator with year-block folds
    yr = F.year("label_month")
    cv_data = train.withColumn("fold", F.when(yr <= 2008, 0).when(yr <= 2013, 1).when(yr <= 2018, 2)
                               .otherwise(3).cast("int"))
    cv_data.groupBy("fold").agg(F.count("*").alias("rows"), F.min("label_month").alias("from"),
                                F.max("label_month").alias("to")).orderBy("fold").show()
    pipe = rf_pipe(10)
    grid = ParamGridBuilder().addGrid(pipe.getStages()[-1].maxDepth, DEPTHS).build()
    t0 = time.time()
    try:
        cv_metrics = list(CrossValidator(estimator=pipe, estimatorParamMaps=grid, evaluator=evaluator,
                                         numFolds=4, foldCol="fold", seed=SEED).fit(cv_data).avgMetrics)
        note = "Spark CrossValidator, foldCol = year block"
    except Exception as e:
        print("built-in CV failed, doing it by hand:", str(e)[:150])
        cv_metrics = []
        for d in DEPTHS:
            fs = [evaluator.evaluate(rf_pipe(d).fit(cv_data.filter(F.col("fold") != k))
                                     .transform(cv_data.filter(F.col("fold") == k))) for k in range(4)]
            cv_metrics.append(sum(fs) / 4)
        note = "manual 4-fold, year blocks"
    secs = round(time.time() - t0, 1)
    cv_results += [("B. CrossValidator (4 year-block folds)", d, v / 1e3, secs, note) for d, v in zip(DEPTHS, cv_metrics)]

    # C. Ours: train to 2023, score 2024 (RMSE in pounds after rails, same yardstick family)
    t0 = time.time()
    for d in DEPTHS:
        pr = predict(rf_pipe(d).fit(train), validate, "rf")
        rmse = pr.agg(F.sqrt(F.avg((F.col("pred") - F.col("label")) ** 2))).first()[0]
        cv_results.append(("C. Ours: train to 2023, score 2024", d, rmse / 1e3, round(time.time() - t0, 1),
                           f"2024 WAPE {wape(pr):.4f}"))

    spark.createDataFrame(cv_results, "method string, depth int, rmse_k double, seconds double, note string") \
         .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_cv_results")
    cvr = spark.table("t100_lax_cv_results")
    (cvr.groupBy("method").pivot("depth", DEPTHS).agg(F.round(F.first("rmse_k"), 1)).orderBy("method")
     .show(truncate=False))
    for meth in sorted({r[0] for r in cv_results}):
        rows = [r for r in cv_results if r[0] == meth]
        print(f"{meth:42s} picks depth {min(rows, key=lambda r: r[2])[1]}")
else:
    print("Step 6 skipped")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7 - Permutation importance (best model, 2025 LAX rows)
# MAGIC Best model = lowest 2024 WAPE from Step 2. For each clue: shuffle it across the 2025 rows and see how much worse
# MAGIC the forecast gets. Bigger increase = the model leans on that clue more. One shuffle per clue.
# MAGIC Last month's weight is also the starting point the change is added to; that copy is NOT shuffled, so we only
# MAGIC measure the clue. When a clue has a log twin (used by GLR) or `month_g` (month one-hot), both move together.
# MAGIC Small data: ~354 rows. Read small numbers as noise.

# COMMAND ----------

best_name = min(best, key=lambda k: best[k][1])
print("Best model on 2024:", best_name, best[best_name][0])

if RUN_PERM and best_name in fitted:
    pm, pkind, _, pvariant = fitted[best_name]
    base = (test.withColumn("base_lag1", F.col("wt_lag1"))
            .withColumn("rid", F.row_number().over(Window.orderBy(*KEY))))
    base.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_perm_base")
    base = spark.table("t100_lax_perm_base")

    def score_perm(df):
        e = clip(to_lbs(pvariant, base="base_lag1")) - F.col("label")
        u, x = F.col("is_ups_lax"), F.col("is_fedex_lax")
        r = (pm.transform(df)
             .agg(F.sqrt(F.avg(e * e)).alias("rmse"), F.sum(F.abs(e)).alias("sae"), F.sum(F.abs("label")).alias("y"),
                  F.sum(F.when(u, F.abs(e))).alias("u_e"), F.sum(F.when(u, F.abs("label"))).alias("u_y"),
                  F.sum(F.when(x, F.abs(e))).alias("x_e"), F.sum(F.when(x, F.abs("label"))).alias("x_y"))
             .first())
        return r["rmse"] / 1e3, r["sae"] / r["y"], r["u_e"] / r["u_y"], r["x_e"] / r["x_y"]

    b = score_perm(base)
    print(f"2025 unshuffled: RMSE {b[0]:,.1f}k | WAPE both {b[1]:.4f} | UPS {b[2]:.4f} | FedEx {b[3]:.4f}")

    TWINS = {"label_month_of_year": ["month_g"]}
    perm, t0 = [], time.time()
    clue_list = MAIN_CLUES + CAT_G
    for i, c in enumerate(clue_list):
        cols = [c] + (["log_" + c] if c in LOG_COLS else []) + TWINS.get(c, [])
        sh = base.select(*cols).withColumn("rid", F.row_number().over(Window.orderBy(F.rand(SEED + i))))
        s = score_perm(base.drop(*cols).join(sh, "rid"))
        perm.append((c, s[0] - b[0], s[1] - b[1], s[2] - b[2], s[3] - b[3]))
        print(f"{i + 1:2d}/{len(clue_list)} {c:26s} WAPE +{s[1] - b[1]:.4f}")
    print(f"done in {round(time.time() - t0)}s")

    spark.createDataFrame(perm, "clue string, rmse_up_k double, wape_up double, ups_wape_up double, fedex_wape_up double") \
         .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_perm_importance")
    print(f"\nTop 12 clues for {best_name} (2025, both carriers):")
    (spark.table("t100_lax_perm_importance").orderBy(F.desc("wape_up"))
     .select("clue", F.round("rmse_up_k", 1).alias("RMSE_up_k_lbs"), F.round("wape_up", 4).alias("WAPE_up"),
             F.round(F.col("wape_up") / F.lit(b[1]) * 100, 1).alias("WAPE_up_pct"),
             F.round("ups_wape_up", 4).alias("UPS_WAPE_up"), F.round("fedex_wape_up", 4).alias("FedEx_WAPE_up"))
     .show(12, truncate=False))
else:
    print("Step 7 skipped")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8 - Training time and summary numbers (for the slides)

# COMMAND ----------

print("Spark version:", spark.version)
spark.createDataFrame([(k, n_train, v) for k, v in fit_secs.items()],
                      "model string, train_rows long, train_seconds double").show(truncate=False)


def g(split, sl, model):
    r = ms.filter((F.col("split") == split) & (F.col("slice") == sl) & (F.col("model") == model)).first()
    return r


print(f"Best model by 2024 WAPE: {best_name}\n")
for split in ["test", "demo_2026"]:
    for sl in ["UPS+FedEx LAX", "UPS-LAX", "FedEx-LAX"]:
        r, l = g(split, sl, best_name), g(split, sl, "last_month")
        if r and l:
            print(f"{PERIOD[split]:13s} {sl:14s} {best_name} WAPE {r['wape']:.4f} vs last month {l['wape']:.4f}  "
                  f"({r['vs_last_month_pct']:+.1f}% less error)  rows {r['rows']}")
print("\nPaste everything this notebook printed back into the chat.")
