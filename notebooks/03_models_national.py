# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Five Spark ML models vs the baselines
# MAGIC
# MAGIC **Input:** `t100_model_rows` and `t100_forecast_rows` (from notebook 02).
# MAGIC
# MAGIC **The five models (the ones promised in the abstract):**
# MAGIC | # | Model | One-line idea |
# MAGIC |---|---|---|
# MAGIC | 1 | Linear Regression | Next month = a weighted sum of the clues (straight-line math). |
# MAGIC | 2 | Generalized Linear Regression | Same idea, but works in "percent" terms (log link). Tries Tweedie, Poisson and log-Gaussian versions; on the real data Poisson won and Tweedie failed to run (see Step 2). |
# MAGIC | 3 | Decision Tree | A flowchart of yes/no questions ("was last month over 2M lbs?"). |
# MAGIC | 4 | Random Forest | 30 flowcharts, each trained on a different slice of the data, averaged. |
# MAGIC | 5 | Gradient-Boosted Trees | 50 small flowcharts in a row; each one fixes the mistakes of the ones before it. |
# MAGIC
# MAGIC **The bar to beat (from notebook 02):** "same as last month" scored **WAPE 0.196** on all routes in the 2025 test,
# MAGIC and **0.139** on UPS-LAX. A model that can't beat that isn't worth using.
# MAGIC
# MAGIC **Order of work (no peeking):**
# MAGIC 1. Prepare clues (rules decided from training data only).
# MAGIC 2. Tune each model on 2024 (validate). 3. Retrain the winner settings on all of 2003-2023.
# MAGIC 4. Score 2024, 2025 (test: chronological backtest) and 2026 (demo). 5. Extra experiments. 6. Forecast July 2026.
# MAGIC
# MAGIC **Oct 18 changes (after outside review):** the Oct 17 July forecast is frozen before anything is overwritten
# MAGIC (Step 0); scores keep unrounded values (`WAPE_exact`) and gains / winners use them; predictions are checked for
# MAGIC blanks; a 5-seed loop measures how much the best tree model moves from seed to seed (Step 6b).
# MAGIC
# MAGIC **Output tables:** `t100_model_prepped`, `t100_tuning_results`, `t100_predictions`, `t100_model_scores`,
# MAGIC `t100_feature_importance`, `t100_forecast_jul2026`.

# COMMAND ----------

import time
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import (LinearRegression, GeneralizedLinearRegression,
                                   DecisionTreeRegressor, RandomForestRegressor, GBTRegressor)

SEED = 42
TUNE_FRACTION = 0.3   # tune on a 30% random sample of the training rows (free Databricks is slow); final fit uses 100%
RUN_EXTRAS = True     # set False to skip the extra experiments in Step 6 and save time
TEST_END = "2025-12-01"

# Copied from notebook 02 so both notebooks use the same clue lists.
NUMERIC_CLUES = [
    "wt_lag1", "wt_lag2", "wt_lag3", "wt_lag12", "wt_avg3", "wt_avg12", "wt_vs_avg12",
    "freight_lag1", "mail_lag1", "mail_avg12", "mail_share_lag1",
    "dep_lag1", "dep_avg12", "active_months_12", "route_age_months",
    "payload_per_departure", "weight_util_lag1", "cargo_config_share", "n_aircraft_types",
    "block_min_per_departure", "distance", "is_international",
    "carrier_wt_lag1", "carrier_yoy_growth", "origin_out_wt_lag1", "dest_in_wt_lag1",
    "mkt_wt_lag1", "mkt_wt_avg3", "has_market",
    "postal_contract", "label_month_of_year", "is_peak_season",
]
MARKET_CLUES = ["mkt_wt_lag1", "mkt_wt_avg3", "has_market"]

# The main five models leave out postal_contract. Reason: in 2003-2023 the flag is 1 exactly when the carrier is
# FedEx, so in training it is a copy of "carrier = FX". A model can't learn what the contract does from that, and
# when UPS shows up with flag = 1 in 2025 it applies FedEx's pattern to UPS. (Our fake-data test showed Linear
# Regression predicting 0 lbs for UPS LAX->SDF because of this.) The flag is tested in Step 6 instead, where the
# training data includes Oct-Dec 2024, the first months UPS held the contract.
MAIN_CLUES = [c for c in NUMERIC_CLUES if c != "postal_contract"]

KEEP = ["carrier", "origin", "dest", "route", "feature_month", "label_month", "split",
        "is_continuing", "is_ups_lax", "is_fedex_lax", "label", "wt_lag1"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 0 - Freeze the Oct 17 July forecast (run once, before Step 7 overwrites it)
# MAGIC
# MAGIC Step 7 rewrites `t100_forecast_jul2026` every run. The honest July test (notebook 03b) must use the forecast
# MAGIC made on Oct 17, before anyone saw July. This copies it once; later runs leave the copy alone.

# COMMAND ----------

FROZEN = "t100_forecast_jul2026_oct17"
if not spark.catalog.tableExists(FROZEN):
    if spark.catalog.tableExists("t100_forecast_jul2026"):
        spark.table("t100_forecast_jul2026").write.saveAsTable(FROZEN)
        print("froze", FROZEN, "rows:", spark.table(FROZEN).count())
    else:
        print("no Oct 17 forecast table found - nothing to freeze")
else:
    print(FROZEN, "already frozen, rows:", spark.table(FROZEN).count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Prepare the clues
# MAGIC
# MAGIC **a) Group rare codes into "Other" (the maxBins trap).** There are hundreds of airports. Tree models in Spark
# MAGIC choke on a text column with that many values. We keep the top carriers / airports / aircraft types by **training**
# MAGIC weight (2003-2023 only, so the test years can't influence the choice) and call the rest "Other".
# MAGIC LAX, SDF, MEM, UPS (5X) and FedEx (FX) are all big enough to keep their own names. Any carrier outside the
# MAGIC training top 40 becomes "Other".
# MAGIC
# MAGIC **b) Cap a few ratio clues** so one bad report can't wreck the straight-line models. Example: if a carrier reported
# MAGIC almost nothing a year ago, its "growth vs last year" could come out as 500x. We cap it at 5x.
# MAGIC Caps are fixed numbers, not learned from data:
# MAGIC | Clue | Allowed range |
# MAGIC |---|---|
# MAGIC | `weight_util_lag1` (how full) | 0 to 2 |
# MAGIC | `carrier_yoy_growth` | 0 to 5 |
# MAGIC | `wt_vs_avg12` | 0 to 12 (it can't go higher by its math) |
# MAGIC | `mail_share_lag1`, `cargo_config_share` | 0 to 1 |
# MAGIC
# MAGIC **c) Log versions of the pound columns** for the Generalized Linear Regression only. `log(1 + lbs)` turns
# MAGIC "2M vs 6M lbs" into "14.5 vs 15.6", so the model thinks in percent changes instead of raw pounds.

# COMMAND ----------

mr = spark.table("t100_model_rows")
train_raw = mr.filter(F.col("split") == "train")

TOP_K = {"carrier": 40, "origin": 60, "dest": 60, "main_aircraft_type": 40}
MAX_BINS = 64   # must be bigger than the largest group count (60 airports + "Other")

def top_list(col, k):
    rows = (train_raw.groupBy(col).agg(F.sum("label").alias("w"))
            .orderBy(F.desc("w"), F.asc(col)).limit(k).collect())
    return [r[col] for r in rows]

TOP = {c: top_list(c, k) for c, k in TOP_K.items()}
for c in ["carrier", "origin", "dest"]:
    print(c, "kept:", len(TOP[c]), "| first 10:", TOP[c][:10])
print("5X kept:", "5X" in TOP["carrier"], "| FX kept:", "FX" in TOP["carrier"],
      "| LAX kept:", "LAX" in TOP["origin"] and "LAX" in TOP["dest"])

RATIO_CAPS = {"weight_util_lag1": 2.0, "carrier_yoy_growth": 5.0, "wt_vs_avg12": 12.0,
              "mail_share_lag1": 1.0, "cargo_config_share": 1.0}
LOG_COLS = ["wt_lag1", "wt_lag2", "wt_lag3", "wt_lag12", "wt_avg3", "wt_avg12",
            "freight_lag1", "mail_lag1", "mail_avg12", "dep_lag1", "dep_avg12",
            "route_age_months", "payload_per_departure", "block_min_per_departure", "distance",
            "carrier_wt_lag1", "carrier_yoy_growth", "origin_out_wt_lag1", "dest_in_wt_lag1",
            "mkt_wt_lag1", "mkt_wt_avg3"]

def prep(df):
    for c in TOP:
        df = df.withColumn(c + "_g", F.when(F.col(c).isin(TOP[c]), F.col(c)).otherwise(F.lit("Other")))
    df = df.withColumn("month_g", F.col("label_month_of_year").cast("string"))
    for c, hi in RATIO_CAPS.items():
        df = df.withColumn(c, F.least(F.greatest(F.col(c), F.lit(0.0)), F.lit(hi)))
    for c in LOG_COLS:
        df = df.withColumn("log_" + c, F.log1p(F.greatest(F.col(c), F.lit(0.0))))
    # "change" = how much next month differs from last month (used by 4 of the 5 models, see Step 2)
    # label_m (millions of lbs) and log_label are the answer columns for the GLR versions (see Step 2)
    return (df.withColumn("change", F.col("label") - F.col("wt_lag1"))
              .withColumn("label_m", F.col("label") / 1e6)
              .withColumn("log_label", F.log1p(F.col("label"))))

prep(mr).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_model_prepped")
data = spark.table("t100_model_prepped")
train, validate = data.filter("split = 'train'"), data.filter("split = 'validate'")

# Largest weight any route carried in one month in training. Predictions are capped at 2x this (see Step 2).
CAP = 2.0 * train.agg(F.max("label")).first()[0]
print("prediction cap (lbs):", f"{CAP:,.0f}")

# Clues that never change in training (same value on every row) break the two straight-line models' math.
# Find them from training data and leave them out of LR / GLR. Expected to print an empty list on the real data.
_cands = NUMERIC_CLUES + ["log_" + c for c in LOG_COLS]
_sd = train.agg(*[F.stddev(c).alias(c) for c in _cands]).first()
ZERO_VAR = {c for c in _cands if not _sd[c]}
print("clues with no variation in training (left out of LR/GLR):", sorted(ZERO_VAR))

# No-peeking check: training rows must all be forecasts of Dec 2023 or earlier.
print("train rows after Dec 2023 (must be 0):", train.filter(F.col("label_month") > F.to_date(F.lit("2023-12-01"))).count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - How each model is set up
# MAGIC
# MAGIC **What the models predict.**
# MAGIC - Linear Regression, Decision Tree, Random Forest and GBT predict the **change from last month**
# MAGIC   (`label - wt_lag1`). The final answer is *last month + predicted change*.
# MAGIC   Ramp version: start from what LAX -> SDF carried in October (5.86M lbs), then the model decides whether
# MAGIC   November goes up or down and by how much. This way every model starts from the strong "last month" guess
# MAGIC   and only has to learn the adjustment. (For unpenalized Linear Regression, regParam 0, which won, this gives the
# MAGIC   same predictions as predicting the weight directly; for trees it matters a lot, because a tree can only output
# MAGIC   averages it has seen before.)
# MAGIC - Generalized Linear Regression predicts the **weight itself**. It tries three versions and keeps the one with
# MAGIC   the best 2024 score:
# MAGIC   | Version | Answer column | Idea |
# MAGIC   |---|---|---|
# MAGIC   | `tweedie` | weight in millions of lbs | Textbook choice for a number that is never negative, often 0, sometimes huge (log link) |
# MAGIC   | `poisson` | weight in millions of lbs | Simpler cousin of Tweedie, also log link; usually more stable |
# MAGIC   | `gaussian_log` | log(1 + lbs) | Plain least squares on the log of the weight, converted back with exp |
# MAGIC   Poisson here is a loss choice (it fits a log-mean model), not a claim that pounds are Poisson counts. No
# MAGIC   Poisson confidence intervals are used.
# MAGIC   Why three: on the real data the first run of Tweedie in raw pounds failed to solve ("sum of weights cannot be
# MAGIC   zero", its math ran off to 0 or infinity). Working in millions of lbs keeps the numbers small, and the other two
# MAGIC   versions make sure the abstract's fifth model always produces a result. Whichever one wins is reported by name.
# MAGIC   **Real-data outcome (Oct 17 run):** Poisson ran and won (2024 WAPE 0.192). Log-Gaussian ran but was very poor
# MAGIC   (0.839); one likely reason is that exp(average of logs) comes out lower than the average weight
# MAGIC   (retransformation bias), not proven. Tweedie failed with "Failed to find a default value for link": an
# MAGIC   unresolved error, cause not proven. Not fixed further because Poisson filled the slot.
# MAGIC
# MAGIC **Two safety rails on every prediction** (applied the same way to all five models):
# MAGIC weight can't be below 0, and can't be above 2x the biggest month any route ever carried in training.
# MAGIC
# MAGIC **Which clues each model gets.**
# MAGIC | | Linear Regression | Generalized LR | Trees (DT, RF, GBT) |
# MAGIC |---|---|---|---|
# MAGIC | Pound columns | raw lbs | log(1 + lbs) | raw lbs |
# MAGIC | Carrier / airports / aircraft | one-hot (one 0/1 column per value) | one-hot | one index number each, treated as categories |
# MAGIC | Month of year | one-hot (12 columns) | one-hot | number 1-12 |
# MAGIC | Left out | `freight_lag1`, `wt_avg3`, `is_peak_season`, `label_month_of_year`, plus any clue with no variation in training | same | nothing |
# MAGIC
# MAGIC Why the straight-line models drop 4 clues: in raw pounds they are exact copies of other clues, and straight-line
# MAGIC math can't split credit between twins. `freight_lag1 = wt_lag1 - mail_lag1`; `wt_avg3` is the average of lags 1-3;
# MAGIC Nov-Dec peak season is already two of the 12 month columns. (After the log step used by GLR the first two are no
# MAGIC longer exact copies; dropping them there is a design choice to keep LR and GLR on the same clue list.)

# COMMAND ----------

CAT_G = ["carrier_g", "origin_g", "dest_g", "main_aircraft_type_g"]
LINEAR_DROP = {"freight_lag1", "wt_avg3", "is_peak_season", "label_month_of_year"}

def build(kind, params, numeric, seed=SEED):
    """Return (pipeline, label column, list of feature names in vector order for trees)."""
    linear = kind in ("lr", "glr")
    cats = CAT_G + (["month_g"] if linear else [])
    stages = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cats]
    if linear:
        stages.append(OneHotEncoder(inputCols=[c + "_idx" for c in cats],
                                    outputCols=[c + "_vec" for c in cats], handleInvalid="keep"))
        cat_feats = [c + "_vec" for c in cats]
        num = [c for c in numeric if c not in LINEAR_DROP]
        if kind == "glr":
            num = [("log_" + c if c in LOG_COLS else c) for c in num]
        num = [c for c in num if c not in ZERO_VAR]
    else:
        cat_feats = [c + "_idx" for c in cats]
        num = list(numeric)
    stages.append(VectorAssembler(inputCols=num + cat_feats, outputCol="features", handleInvalid="error"))

    params = dict(params)
    variant = params.pop("variant", None)
    label = {"tweedie": "label_m", "poisson": "label_m", "gaussian_log": "log_label"}.get(variant, "change")
    common = dict(featuresCol="features", labelCol=label)
    tree = dict(maxBins=MAX_BINS, minInstancesPerNode=50, seed=seed)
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
        est = DecisionTreeRegressor(**common, **tree, **params)
    elif kind == "rf":
        est = RandomForestRegressor(numTrees=30, subsamplingRate=0.7, featureSubsetStrategy="onethird",
                                    **common, **tree, **params)
    elif kind == "gbt":
        est = GBTRegressor(maxIter=50, stepSize=0.1, subsamplingRate=0.8, **common, **tree, **params)
    return Pipeline(stages=stages + [est]), num + cat_feats

def to_lbs(variant):
    """Model output -> pounds next month (before the safety rails)."""
    p = F.col("prediction")
    if variant in ("tweedie", "poisson"):
        return p * 1e6                       # answer was in millions of lbs
    if variant == "gaussian_log":
        return F.expm1(p)                    # answer was log(1 + lbs)
    return F.col("wt_lag1") + p              # answer was the change from last month

def predict(model, df, kind, name, split_override=None, variant=None):
    """Turn model output into pounds next month, with the two safety rails."""
    out = model.transform(df)
    raw = to_lbs(variant)
    split = F.lit(split_override) if split_override else F.col("split")
    cols = [split.alias("split") if c == "split" else F.col(c) for c in KEEP]   # same column order as KEEP
    return out.select(*cols, F.lit(name).alias("model"),
                      F.least(F.greatest(raw, F.lit(0.0)), F.lit(CAP)).alias("pred"))

def wape(pred_df):
    r = pred_df.agg(F.sum(F.abs(F.col("pred") - F.col("label"))).alias("e"),
                    F.sum(F.abs("label")).alias("y")).first()
    return r["e"] / r["y"] if r["y"] else None

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Tune each model on 2024 (validate)
# MAGIC
# MAGIC Each model gets 2-3 settings to try. Each setting is trained on a 30% sample of 2003-2023 and scored on 2024
# MAGIC by WAPE (all routes). The setting with the lowest WAPE wins.
# MAGIC
# MAGIC **Why not CrossValidator like in the lab?** CrossValidator shuffles rows into random folds, which would train on
# MAGIC Nov 2024 and test on Oct 2024 (seeing the future). For time data, the honest version is: train on the past,
# MAGIC tune on the next year. That's what this loop does.
# MAGIC
# MAGIC | Model | Settings tried | What the setting means |
# MAGIC |---|---|---|
# MAGIC | Linear Regression | regParam 0, 0.01, 0.1 | How hard to shrink the weights toward 0 (guards against over-fitting) |
# MAGIC | Generalized LR | family: tweedie / poisson / gaussian-on-log (regParam 0.01) | Which kind of curve fits the weights best |
# MAGIC | Decision Tree | maxDepth 6, 10 | How many yes/no questions deep |
# MAGIC | Random Forest | maxDepth 8, 10 | Depth of each of the 30 trees |
# MAGIC | GBT | maxDepth 4, 6 | Depth of each of the 50 small trees |

# COMMAND ----------

MODELS = {
    "Linear Regression":             ("lr",  [{"regParam": 0.0}, {"regParam": 0.01}, {"regParam": 0.1}]),
    "Generalized Linear Regression": ("glr", [{"variant": "tweedie", "regParam": 0.01},
                                              {"variant": "poisson", "regParam": 0.01},
                                              {"variant": "gaussian_log", "regParam": 0.01}]),
    "Decision Tree":                 ("dt",  [{"maxDepth": 6}, {"maxDepth": 10}]),
    "Random Forest":                 ("rf",  [{"maxDepth": 8}, {"maxDepth": 10}]),
    "Gradient-Boosted Trees":        ("gbt", [{"maxDepth": 4}, {"maxDepth": 6}]),
}

train_tune = train.sample(fraction=TUNE_FRACTION, seed=SEED)
tuning, best = [], {}
for name, (kind, grid) in MODELS.items():
    for params in grid:
        pipe, _ = build(kind, params, MAIN_CLUES)
        t0 = time.time()
        try:
            m = pipe.fit(train_tune)
            score = wape(predict(m, validate, kind, name, variant=params.get("variant")))
        except Exception as e:          # e.g. a setting that fails to converge: record it and move on
            print(f"{name} {params} FAILED: {str(e)[:200]}")
            score = None
        secs = round(time.time() - t0, 1)
        tuning.append((name, str(params), score, secs))
        print(f"{name:32s} {str(params):22s} validate WAPE = {score if score is None else round(score, 4)}  ({secs}s)")
        if score is not None and (name not in best or score < best[name][1]):
            best[name] = (params, score)

spark.createDataFrame(tuning, "model string, params string, validate_wape double, seconds double") \
     .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_tuning_results")
print("\nWinning settings:", {k: v[0] for k, v in best.items()})

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Retrain each winner on all of 2003-2023, then score 2024, 2025 and 2026
# MAGIC
# MAGIC - **validate (2024):** we picked settings using these months, so this score is a little flattering.
# MAGIC - **test (2025):** chronological backtest. Settings and the best model are picked on 2024 only. We have looked
# MAGIC   at 2025 across runs, so call it a backtest, not an untouched final exam. The untouched check is July 2026 (03b).
# MAGIC - **demo_2026:** Jan-Jun 2026, shown for the presentation.
# MAGIC
# MAGIC The three baselines go into the same table so every number lines up side by side.

# COMMAND ----------

scored_splits = data.filter(F.col("split").isin("validate", "test", "demo_2026"))
fitted, fit_secs = {}, {}
first = True
for name, (kind, _) in MODELS.items():
    if name not in best:
        print(f"{name}: every setting failed, skipped")
        continue
    pipe, feat_names = build(kind, best[name][0], MAIN_CLUES)
    t0 = time.time()
    m = pipe.fit(train)
    fit_secs[name] = round(time.time() - t0, 1)
    fitted[name] = (m, kind, feat_names)
    w = predict(m, scored_splits, kind, name, variant=best[name][0].get("variant")).write
    if first:
        w.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_predictions")
    else:
        w.mode("append").saveAsTable("t100_predictions")
    first = False
    print(f"{name}: trained on {train.count():,} rows in {fit_secs[name]}s")

BASELINES = {"last_month": "wt_lag1", "same_month_last_year": "wt_lag12", "avg_12_months": "wt_avg12"}
for bname, col in BASELINES.items():
    (scored_splits.select(*KEEP, F.lit(bname).alias("model"), F.col(col).cast("double").alias("pred"))
     .write.mode("append").saveAsTable("t100_predictions"))

# Every model must score the exact same rows, and no prediction may be blank or NaN.
_p = spark.table("t100_predictions")
_bad = _p.filter(F.col("pred").isNull() | F.isnan("pred") | F.col("label").isNull()).count()
_per_model = [r["n"] for r in _p.groupBy("model").agg(F.count("*").alias("n")).collect()]
print("blank/NaN predictions:", _bad, "| rows per model:", sorted(set(_per_model)))
assert _bad == 0 and len(set(_per_model)) == 1, "prediction check failed - stop and look"

# COMMAND ----------

def add_slices(df):
    """Stack the same rows 4 ways so one groupBy scores every slice (same as notebook 02)."""
    return (df.withColumn("slice", F.lit("all routes"))
            .unionByName(df.filter("is_ups_lax").withColumn("slice", F.lit("UPS-LAX")))
            .unionByName(df.filter("is_fedex_lax").withColumn("slice", F.lit("FedEx-LAX")))
            .unionByName(df.filter("is_continuing").withColumn("slice", F.lit("continuing routes"))))

def score_long(df, group_cols):
    """RMSE, MAE, R2, WAPE. Same formulas as score() in notebook 02, for a table with one 'pred' column."""
    y, e = F.col("label"), F.col("pred") - F.col("label")
    return (df.groupBy(*group_cols)
            .agg(F.count("*").alias("rows"), F.var_pop(y).alias("_var"), F.sum(F.abs(y)).alias("_sum_y"),
                 F.sum(e * e).alias("_sse"), F.sum(F.abs(e)).alias("_sae"))
            .select(*group_cols, "rows",
                    F.round(F.sqrt(F.col("_sse") / F.col("rows")) / 1e3, 1).alias("RMSE_k_lbs"),
                    F.round(F.col("_sae") / F.col("rows") / 1e3, 1).alias("MAE_k_lbs"),
                    F.round(1 - F.col("_sse") / (F.col("_var") * F.col("rows")), 3).alias("R2"),
                    F.round(F.col("_sae") / F.col("_sum_y"), 3).alias("WAPE"),
                    # unrounded copies: gains, winners and comparisons use these; the rounded ones are for display
                    (F.col("_sae") / F.col("_sum_y")).alias("WAPE_exact"),
                    (F.sqrt(F.col("_sse") / F.col("rows"))).alias("RMSE_exact_lbs"),
                    (F.col("_sae") / F.col("rows")).alias("MAE_exact_lbs")))

def with_gain(scores):
    """Add 'vs_last_month': + means the model's WAPE is that much lower (better) than the last-month guess.
    Computed from unrounded WAPE (Oct 18 fix). On the same rows this equals the drop in MAE."""
    lm = scores.filter(F.col("model") == "last_month").select("split", "slice", F.col("WAPE_exact").alias("_lm"))
    return (scores.join(lm, ["split", "slice"], "left")
            .withColumn("vs_last_month", F.round((F.col("_lm") - F.col("WAPE_exact")) / F.col("_lm"), 4))
            .drop("_lm"))

scores = with_gain(score_long(add_slices(spark.table("t100_predictions")), ["split", "slice", "model"]))
scores.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_model_scores")
ms = spark.table("t100_model_scores")

# Self-check: the baselines scored here must match notebook 02's table exactly. Must print 0.
bs = spark.table("t100_baseline_scores").select(
    "split", "slice", "model", F.col("rows").alias("nb2_rows"),
    F.col("RMSE_k_lbs").alias("nb2_rmse"), F.col("WAPE").alias("nb2_wape"))
matched = ms.join(bs, ["split", "slice", "model"], "inner")
mismatch = matched.filter((F.col("WAPE") != F.col("nb2_wape")) | (F.col("RMSE_k_lbs") != F.col("nb2_rmse"))
                          | (F.col("rows") != F.col("nb2_rows"))).count()
print("baseline rows compared:", matched.count(), "| differ from notebook 02 (must be 0):", mismatch)

# COMMAND ----------

# MAGIC %md
# MAGIC ### The results
# MAGIC Read the **test** rows first. `vs_last_month` = how much lower the model's WAPE is than the "last month" guess.
# MAGIC `0.10` = 10% less error. A **negative** number means the model did **worse** than just copying last month.
# MAGIC
# MAGIC **Read RMSE too, not only WAPE.** A model can tie last month on WAPE and still make a few much bigger misses
# MAGIC (Oct 17 run: Random Forest on FedEx-LAX, WAPE about equal, RMSE 406k vs 349k). And "best" depends on the
# MAGIC metric and slice. The model family is chosen by one rule set ahead of time: lowest 2024 WAPE, all routes.

# COMMAND ----------

order = F.when(F.col("model") == "last_month", 0).when(F.col("model").isin(list(BASELINES)), 1).otherwise(2)
for sl in ["all routes", "UPS-LAX", "FedEx-LAX", "continuing routes"]:
    print(f"\n=== TEST 2025 | {sl} ===")
    (ms.filter((F.col("split") == "test") & (F.col("slice") == sl)).orderBy(order, "WAPE_exact")
       .drop("split", "slice", "RMSE_exact_lbs", "MAE_exact_lbs")
       .withColumn("WAPE_exact", F.round("WAPE_exact", 5)).show(truncate=False))

# COMMAND ----------

print("=== VALIDATE 2024 and DEMO 2026, all routes + UPS-LAX ===")
(ms.filter(F.col("split").isin("validate", "demo_2026") & F.col("slice").isin("all routes", "UPS-LAX"))
 .orderBy("split", "slice", order, "WAPE_exact").drop("RMSE_exact_lbs", "MAE_exact_lbs")
 .withColumn("WAPE_exact", F.round("WAPE_exact", 5)).show(60, truncate=False))

# Training time per model (full 2003-2023 data)
spark.createDataFrame(list(fit_secs.items()), "model string, train_seconds double").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Range check: did UPS-LAX in 2025 look like anything the models saw in training?
# MAGIC A model can only learn from values it has seen. If a clue for UPS-LAX in 2025 is bigger (or smaller) than
# MAGIC **every** training row, the model is guessing past the edge of its experience. Straight-line models are hit
# MAGIC hardest: they extend the line, which can shoot far too high or too low (the 0-lbs / 2x-max safety rails catch
# MAGIC the worst cases). Tree models just repeat the edge value.
# MAGIC Clues listed below are outside the training range; an empty table means each UPS-LAX 2025 clue, taken one at a
# MAGIC time, was inside the range of all training rows. It does not test combinations (UPS can have a mail share /
# MAGIC weight mix no training route had), so it is not proof of "no shift".
# MAGIC `route_age_months` will often show up: a route that has flown since 2001 is simply older in 2025 than in any
# MAGIC training month. That one is expected and harmless.

# COMMAND ----------

_tr = train.agg(*[F.min(c).alias("min_" + c) for c in MAIN_CLUES], *[F.max(c).alias("max_" + c) for c in MAIN_CLUES]).first()
_te = (data.filter((F.col("split") == "test") & F.col("is_ups_lax"))
       .agg(*[F.min(c).alias("min_" + c) for c in MAIN_CLUES], *[F.max(c).alias("max_" + c) for c in MAIN_CLUES]).first())
out_of_range = [(c, float(_tr["min_" + c]), float(_tr["max_" + c]), float(_te["min_" + c]), float(_te["max_" + c]))
                for c in MAIN_CLUES if _te["max_" + c] > _tr["max_" + c] or _te["min_" + c] < _tr["min_" + c]]
spark.createDataFrame(out_of_range, "clue string, train_min double, train_max double, ups_lax_2025_min double, ups_lax_2025_max double") \
     .show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 - What the trees paid attention to (feature importance)
# MAGIC
# MAGIC Each tree model reports how much each clue helped cut its error. The numbers add up to 1.
# MAGIC Expect `wt_lag1` / history clues near the top. Interesting to check: where do `mail_share_lag1`,
# MAGIC `mail_lag1` and `carrier_yoy_growth` land? (`postal_contract` is not in the main models, see the top cell.)

# COMMAND ----------

imp_rows = []
for name in ["Decision Tree", "Random Forest", "Gradient-Boosted Trees"]:
    if name in fitted:
        m, kind, feat_names = fitted[name]
        vals = m.stages[-1].featureImportances.toArray()
        imp_rows += [(name, f, float(v)) for f, v in zip(feat_names, vals)]
if imp_rows:
    spark.createDataFrame(imp_rows, "model string, clue string, importance double") \
         .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_feature_importance")
    fi = spark.table("t100_feature_importance")
    for name in ["Decision Tree", "Random Forest", "Gradient-Boosted Trees"]:
        print(f"\n=== {name}: top 15 clues ===")
        fi.filter(F.col("model") == name).orderBy(F.desc("importance")) \
          .select("clue", F.round("importance", 3).alias("importance")).show(15, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 - Extra experiments (on the best model only)
# MAGIC
# MAGIC The best model = lowest 2024 WAPE on all routes. Then four extra runs, each changing **one** thing:
# MAGIC
# MAGIC | Run | Trained on | What changes | Question it answers |
# MAGIC |---|---|---|---|
# MAGIC | `no market clues` | 2003-2023 | drop `mkt_wt_lag1`, `mkt_wt_avg3`, `has_market` | Does the market table add anything? (handoff rule) |
# MAGIC | `+2024 in training` | 2003-2024 | nothing else | Does seeing the start of the postal shift fix 2025? |
# MAGIC | `+2024 in training + postal flag` | 2003-2024 | add `postal_contract` | Once UPS's first contract months (Oct-Dec 2024) are in training, does the flag help? Compare to the row above. |
# MAGIC | `random 70/30` | random 70% of 2003-2025 | shuffled split | Non-time-based diagnostic, not a valid forecast score. It scores different years and rows than the test, so the gap does NOT measure how much "peeking" helps. Shown next to last-month on the same 30%. |
# MAGIC
# MAGIC The postal flag is only tested with 2024 in training. Before that, flag = 1 only ever means "FedEx" (see the note at the top).
# MAGIC
# MAGIC Scores land in the same table with the model name tagged, e.g. `Gradient-Boosted Trees | no market clues`.
# MAGIC
# MAGIC **How to read small gaps:** compare them with the seed range from Step 6b. A gap smaller than that range is
# MAGIC "inconclusive in the runs tried", not "no effect".

# COMMAND ----------

best_name = (ms.filter((F.col("split") == "validate") & (F.col("slice") == "all routes")
                       & F.col("model").isin(list(fitted)))
             .orderBy("WAPE_exact").first()["model"])
best_kind, best_params = MODELS[best_name][0], best[best_name][0]
best_variant = best_params.get("variant")
print("Best model on 2024:", best_name, best_params)

if RUN_EXTRAS:
    extra = []
    pipe, _ = build(best_kind, best_params, [c for c in MAIN_CLUES if c not in MARKET_CLUES])
    m = pipe.fit(train)
    extra.append(predict(m, scored_splits, best_kind, f"{best_name} | no market clues", variant=best_variant))
    print("done: no market clues")

    train_2024 = data.filter(F.col("split").isin("train", "validate"))
    later = data.filter(F.col("split").isin("test", "demo_2026"))
    for tag, clues in [("+2024 in training", MAIN_CLUES),
                       ("+2024 in training + postal flag", MAIN_CLUES + ["postal_contract"])]:
        pipe, _ = build(best_kind, best_params, clues)
        m = pipe.fit(train_2024)
        extra.append(predict(m, later, best_kind, f"{best_name} | {tag}", variant=best_variant))
        print("done:", tag)

    pipe, _ = build(best_kind, best_params, MAIN_CLUES)
    upto_test = data.filter(F.col("label_month") <= F.to_date(F.lit(TEST_END)))
    r70, r30 = upto_test.randomSplit([0.7, 0.3], seed=SEED)
    m = pipe.fit(r70)
    extra.append(predict(m, r30, best_kind, f"{best_name} | random 70/30", split_override="random_30pct",
                         variant=best_variant))
    lm30 = r30.select(*[F.lit("random_30pct").alias("split") if c == "split" else F.col(c) for c in KEEP],
                      F.lit("last_month").alias("model"), F.col("wt_lag1").cast("double").alias("pred"))
    extra.append(lm30)
    print("done: random 70/30")

    ex = extra[0]
    for e in extra[1:]:
        ex = ex.unionByName(e)
    ex.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_predictions_extras")

    base_rows = spark.table("t100_predictions").filter(F.col("model").isin(best_name, "last_month"))
    ex_scores = with_gain(score_long(add_slices(spark.table("t100_predictions_extras").unionByName(base_rows)),
                                     ["split", "slice", "model"]))
    ex_scores.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_extra_scores")
    (spark.table("t100_extra_scores")
     .filter(F.col("slice").isin("all routes", "UPS-LAX", "FedEx-LAX"))
     .drop("RMSE_exact_lbs", "MAE_exact_lbs")
     .orderBy("split", "slice", "model").show(80, truncate=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6b - Seed check: how much does the best model move from seed to seed?
# MAGIC
# MAGIC Two runs on Oct 17 gave slightly different tree scores. Two runs can't tell noise from a real effect, so here the
# MAGIC best model is refit 5 times on the same training data with seeds 1-5 and scored on 2025. The min-max range is
# MAGIC the yardstick for Step 6. (This measures seed variation only. Spark can also shuffle data differently between
# MAGIC cluster runs, which this does not capture.) About 5 x the full-fit time (RF: ~7 min). Linear models skip it.
# MAGIC A Decision Tree has no random part, so its range will be 0.

# COMMAND ----------

RUN_SEEDS = True
if RUN_SEEDS and best_kind in ("dt", "rf", "gbt"):
    test_rows = data.filter(F.col("split") == "test")
    seed_preds = None
    for sd in [1, 2, 3, 4, 5]:
        pipe, _ = build(best_kind, best_params, MAIN_CLUES, seed=sd)
        pr = predict(pipe.fit(train), test_rows, best_kind, f"seed {sd}", variant=best_variant)
        seed_preds = pr if seed_preds is None else seed_preds.unionByName(pr)
        print("done: seed", sd)
    seed_preds.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_seed_predictions")
    ss = score_long(add_slices(spark.table("t100_seed_predictions")), ["slice", "model"])
    ss.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_seed_scores")
    (spark.table("t100_seed_scores").filter(F.col("slice").isin("all routes", "UPS-LAX", "FedEx-LAX"))
     .groupBy("slice")
     .agg(F.round(F.min("WAPE_exact"), 4).alias("wape_min"), F.round(F.max("WAPE_exact"), 4).alias("wape_max"),
          F.round(F.max("WAPE_exact") - F.min("WAPE_exact"), 4).alias("wape_range"),
          F.round(F.min("RMSE_exact_lbs") / 1e3, 1).alias("rmse_k_min"), F.round(F.max("RMSE_exact_lbs") / 1e3, 1).alias("rmse_k_max"))
     .orderBy("slice").show(truncate=False))
else:
    print("seed check skipped (best model is not a tree model, or RUN_SEEDS = False)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7 - The real forecast: July 2026
# MAGIC
# MAGIC Our data is frozen at June 2026, so July is outside it. We retrain the best model on **every** labeled month
# MAGIC (Oct 2003 - Jun 2026) and forecast each route that flew in June 2026. This is a forecast from a frozen dataset,
# MAGIC not a live advance forecast: by now BTS has published July (notebook 03b scores the **Oct 17 frozen copy**
# MAGIC against it, with no retuning).
# MAGIC
# MAGIC Notebook 04 turns these pounds into planning equivalents (a sensitivity range: lbs / 2,000, 2,500, 3,000).
# MAGIC They are not physical can counts.

# COMMAND ----------

pipe, _ = build(best_kind, best_params, MAIN_CLUES)
final_model = pipe.fit(data)
fc = prep(spark.table("t100_forecast_rows"))
(final_model.transform(fc)
 .select("carrier", "origin", "dest", "route", "feature_month", "label_month", "is_ups_lax", "is_fedex_lax",
         F.col("wt_lag1").alias("june_2026_lbs"),
         F.least(F.greatest(to_lbs(best_variant), F.lit(0.0)), F.lit(CAP)).alias("july_2026_forecast_lbs"),
         F.lit(best_name).alias("model"))
 .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_forecast_jul2026"))

(spark.table("t100_forecast_jul2026").filter("is_ups_lax OR is_fedex_lax")
 .select("carrier", "route",
         F.round(F.col("june_2026_lbs") / 1e6, 2).alias("june_M_lbs"),
         F.round(F.col("july_2026_forecast_lbs") / 1e6, 2).alias("july_forecast_M_lbs"))
 .orderBy("carrier", F.desc("july_forecast_M_lbs")).show(50, truncate=False))
