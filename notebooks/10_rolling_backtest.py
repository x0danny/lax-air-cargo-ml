# Databricks notebook source
# MAGIC %md
# MAGIC # 10 - Year-by-year backtest, 2010-2023 (UPS + FedEx LAX, the 5 models from 03e)
# MAGIC
# MAGIC **Question:** does Random Forest beat the simple baselines across many years, or only in 2025?
# MAGIC
# MAGIC **Input:** `t100_lax_rows` (saved by notebook 03e) and `t100_model_prepped` (notebook 03, only for the code check).
# MAGIC Nothing from earlier notebooks is changed.
# MAGIC
# MAGIC **For each evaluation year Y (2010 ... 2023), using only earlier data:**
# MAGIC
# MAGIC | Step | Example: evaluating 2010 |
# MAGIC |---|---|
# MAGIC | 1. Fit every candidate setting | label months Oct 2003 - Dec 2008 |
# MAGIC | 2. Choose each model's setting (lowest WAPE) | 2009 |
# MAGIC | 3. Refit the chosen settings | Oct 2003 - Dec 2009 |
# MAGIC | 4. Score one-month-ahead forecasts | every month of 2010 |
# MAGIC
# MAGIC Then everything moves forward one year.
# MAGIC
# MAGIC - **Learned preprocessing follows the same boundaries.** The "top-K airports / aircraft, rest = Other" lists, the
# MAGIC   prediction cap (2x the biggest training month) and the no-variation clue list are rebuilt from the step-1 rows,
# MAGIC   then again from the step-3 rows. The lists stored in `t100_lax_rows` (picked from 2003-2023) are NOT used.
# MAGIC - Same clues, same 5 models and setting grids as 03e, same 3 baselines. RF and GBT: 3 seeds, each scored on its
# MAGIC   own, then averaged.
# MAGIC - Each row's clues come from its feature month and earlier (notebook 02), so a 2010 row holds nothing from later.
# MAGIC - Like the main results, this assumes last month's numbers were available in time (BTS publishes later), so it is an
# MAGIC   **exploratory backtest**, not a live forecast.
# MAGIC
# MAGIC **How to run:** run the cells top to bottom. Each year is saved to `t100_rolling_predictions` as soon as it finishes.
# MAGIC If the notebook stops (timeout, disconnect), just run it again: years already saved are skipped.
# MAGIC Rough time: 2-5 minutes per year on Free Edition Serverless (30-70 minutes total). Set `YEARS` smaller to do it
# MAGIC in chunks.
# MAGIC
# MAGIC **Output tables:** `t100_rolling_check` (code check), `t100_rolling_predictions`, `t100_rolling_tuning`,
# MAGIC `t100_rolling_chosen`, `t100_rolling_by_year`, `t100_rolling_pooled`. Chart saved to the figures volume.

# COMMAND ----------

import time
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import (LinearRegression, GeneralizedLinearRegression,
                                   DecisionTreeRegressor, RandomForestRegressor, GBTRegressor)

YEARS = list(range(2010, 2024))   # evaluation years. e.g. [2010, 2011] to test, or range(2010, 2017) for a chunk
RUN_CODE_CHECK = True             # Step 2: re-run 03e's original setup first; must reproduce 03e
FIG_DIR = "/Volumes/workspace/default/t100_raw/figures/"
dbutils.fs.mkdirs(FIG_DIR)   # creates the folder if it is missing (does nothing if it exists)

SEED = 42
SEEDS = [42, 1, 2]
MAX_BINS = 64
FIRST_LABEL = "2003-10-01"

# Same clue lists as notebook 03e.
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
CAT_RAW = ["carrier", "origin", "dest", "main_aircraft_type"]
TOP_K = {"carrier": 40, "origin": 60, "dest": 60, "main_aircraft_type": 40}   # same K as notebook 03
CAT_G = [c + "_g" for c in CAT_RAW]
LINEAR_DROP = {"freight_lag1", "wt_avg3", "is_peak_season", "label_month_of_year"}
LOG_COLS = ["wt_lag1", "wt_lag2", "wt_lag3", "wt_lag12", "wt_avg3", "wt_avg12",
            "freight_lag1", "mail_lag1", "mail_avg12", "dep_lag1", "dep_avg12",
            "route_age_months", "payload_per_departure", "block_min_per_departure", "distance",
            "carrier_wt_lag1", "carrier_yoy_growth", "origin_out_wt_lag1", "dest_in_wt_lag1",
            "mkt_wt_lag1", "mkt_wt_avg3"]
KEY = ["carrier", "origin", "dest", "label_month"]
KEEP = ["carrier", "origin", "dest", "label_month", "is_ups_lax", "is_fedex_lax", "label", "wt_lag1"]
BASELINES = {"last_month": "wt_lag1", "same_month_last_year": "wt_lag12", "avg_12_months": "wt_avg12"}
MODEL_NAMES = ["Linear Regression", "Generalized Linear Regression", "Decision Tree",
               "Random Forest", "Gradient-Boosted Trees"]
ALL_METHODS = MODEL_NAMES + list(BASELINES)

GRID = {   # 03e's grid
    "Linear Regression": ("lr", [{"regParam": 0.0}, {"regParam": 0.01}, {"regParam": 0.1}]),
    "Generalized Linear Regression": ("glr", [{"variant": "poisson", "regParam": 0.01},
                                              {"variant": "tweedie", "regParam": 0.01},
                                              {"variant": "gaussian_log", "regParam": 0.01}]),
    "Decision Tree": ("dt", [{"maxDepth": d, "minInstancesPerNode": m} for d in [4, 6, 8] for m in [10, 50]]),
    "Random Forest": ("rf", [{"maxDepth": d, "minInstancesPerNode": m} for d in [6, 8, 10] for m in [10, 50]]),
    "Gradient-Boosted Trees": ("gbt", [{"maxDepth": d, "minInstancesPerNode": 10} for d in [3, 4, 6]]),
}
WINNERS_03E = {   # used only by the code check
    "Linear Regression": ("lr", {"regParam": 0.0}),
    "Generalized Linear Regression": ("glr", {"variant": "poisson", "regParam": 0.01}),
    "Decision Tree": ("dt", {"maxDepth": 8, "minInstancesPerNode": 10}),
    "Random Forest": ("rf", {"maxDepth": 8, "minInstancesPerNode": 10}),
    "Gradient-Boosted Trees": ("gbt", {"maxDepth": 6, "minInstancesPerNode": 10}),
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Load the LAX rows and check them

# COMMAND ----------

for t in ["t100_lax_rows", "t100_model_prepped"]:
    assert spark.catalog.tableExists(t), f"missing table {t} - run notebooks 03 and 03e first"

df = spark.table("t100_lax_rows")
n = df.count()
print("rows:", n, "| label months", df.agg(F.min("label_month")).first()[0], "..", df.agg(F.max("label_month")).first()[0])
df.groupBy("split").count().orderBy("split").show()
assert n == 7268, "expected 7,268 rows (same as notebook 09's export) - stop and look"
assert df.filter(~F.col("carrier").isin("5X", "FX")).count() == 0, "non UPS/FedEx rows - stop and look"
assert df.groupBy(*KEY).count().filter("count > 1").count() == 0, "duplicate route-months - stop and look"
for c in CAT_RAW:
    assert c in df.columns, f"raw column {c} missing - needed to rebuild the category lists each year"
print("STEP 1 CHECKS PASSED")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Helper functions (same model setup as 03e)

# COMMAND ----------

def build(kind, params, zero_var, seed=SEED):
    linear = kind in ("lr", "glr")
    cats = CAT_G + (["month_g"] if linear else [])
    stages = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cats]
    if linear:
        stages.append(OneHotEncoder(inputCols=[c + "_idx" for c in cats],
                                    outputCols=[c + "_vec" for c in cats], handleInvalid="keep"))
        cat_feats = [c + "_vec" for c in cats]
        num = [c for c in MAIN_CLUES if c not in LINEAR_DROP]
        if kind == "glr":
            num = [("log_" + c if c in LOG_COLS else c) for c in num]
        num = [c for c in num if c not in zero_var]
    else:
        cat_feats = [c + "_idx" for c in cats]
        num = list(MAIN_CLUES)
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
        est = GeneralizedLinearRegression(family="tweedie", variancePower=1.5, linkPower=0.0, maxIter=50, **common, **params)
    elif kind == "glr" and variant == "poisson":
        est = GeneralizedLinearRegression(family="poisson", link="log", maxIter=50, **common, **params)
    elif kind == "glr" and variant == "gaussian_log":
        est = GeneralizedLinearRegression(family="gaussian", link="identity", maxIter=50, **common, **params)
    elif kind == "dt":
        est = DecisionTreeRegressor(**common, **params)
    elif kind == "rf":
        est = RandomForestRegressor(numTrees=30, subsamplingRate=0.7, featureSubsetStrategy="onethird", **common, **params)
    elif kind == "gbt":
        est = GBTRegressor(maxIter=50, stepSize=0.1, subsamplingRate=0.8, **common, **params)
    else:
        raise ValueError(f"unknown model {kind} {variant}")
    return Pipeline(stages=stages + [est])


def to_lbs(variant):
    p = F.col("prediction")
    if variant in ("tweedie", "poisson"):
        return p * 1e6
    if variant == "gaussian_log":
        return F.expm1(p)
    return F.col("wt_lag1") + p


class Prep:
    """Preprocessing learned from ONE set of training rows: top-K lists, cap, no-variation clues."""

    def __init__(self, train_df, stored_cap=None):
        if stored_cap is not None:     # code check only: use 03e's stored lists and national cap
            self.top, self.cap = None, stored_cap
        else:
            self.top = {}
            for c, k in TOP_K.items():
                rows = (train_df.groupBy(c).agg(F.sum("label").alias("w"))
                        .orderBy(F.desc("w"), F.asc(c)).limit(k).collect())
                self.top[c] = [r[c] for r in rows]
            self.cap = 2.0 * train_df.agg(F.max("label")).first()[0]
        self.train_max_month = train_df.agg(F.max("label_month")).first()[0]
        g = self.apply(train_df)
        cands = MAIN_CLUES + ["log_" + c for c in LOG_COLS]
        sd = g.agg(*[F.stddev(c).alias(c) for c in cands]).first()
        self.zero_var = {c for c in cands if not sd[c]}

    def apply(self, d):
        if self.top is None:
            return d
        for c in CAT_RAW:
            d = d.withColumn(c + "_g", F.when(F.col(c).isin(self.top[c]), F.col(c)).otherwise(F.lit("Other")))
        return d

    def describe(self):
        sizes = "stored 03e lists" if self.top is None else ", ".join(f"{c} {len(v)}" for c, v in self.top.items())
        return (f"learned from rows up to {self.train_max_month} | groups: {sizes} | cap {self.cap:,.0f} lbs | "
                f"no-variation clues: {sorted(self.zero_var) or 'none'}")


def predict(model, d, name, variant, seed, cap, year):
    p = F.least(F.greatest(to_lbs(variant), F.lit(0.0)), F.lit(cap))
    return model.transform(d).select(*KEEP, F.lit(year).alias("eval_year"), F.lit(name).alias("model"),
                                     F.lit(seed).alias("seed"), p.alias("pred"))


def wape(pred_df):
    r = pred_df.agg(F.sum(F.abs(F.col("pred") - F.col("label"))).alias("e"), F.sum(F.abs("label")).alias("y")).first()
    return r["e"] / r["y"] if r["y"] else None


def span(d):
    r = d.agg(F.count("*").alias("n"), F.min("label_month").alias("lo"), F.max("label_month").alias("hi")).first()
    return f"{r['n']:5d} rows  {r['lo']} .. {r['hi']}"


def run_year(year, check=False):
    """One evaluation year: tune -> choose -> refit -> score. Returns the predictions DataFrame (not yet saved)."""
    lm = F.col("label_month")
    if check:   # 03e's original setup: train <= 2023, 03e settings, score 2025 + 2026
        tune_train = df.filter("split = 'train'")
        val = df.filter("split = 'validate'")
        final_train = tune_train
        evals = df.filter(F.col("split").isin("test", "demo_2026"))
    else:
        tune_train = df.filter((lm >= F.to_date(F.lit(FIRST_LABEL))) & (lm <= F.to_date(F.lit(f"{year-2}-12-01"))))
        val = df.filter(F.year(lm) == year - 1)
        final_train = df.filter((lm >= F.to_date(F.lit(FIRST_LABEL))) & (lm <= F.to_date(F.lit(f"{year-1}-12-01"))))
        evals = df.filter(F.year(lm) == year)

    print(f"\n{'=' * 90}\nEVALUATION {'code check (03e setup)' if check else year}\n{'=' * 90}")
    print("tune-train :", span(tune_train))
    print("validate   :", span(val))
    print("refit-train:", span(final_train))
    print("evaluate   :", span(evals))
    tmax = tune_train.agg(F.max("label_month")).first()[0]
    vmin, vmax = val.agg(F.min("label_month"), F.max("label_month")).first()
    fmax = final_train.agg(F.max("label_month")).first()[0]
    emin = evals.agg(F.min("label_month")).first()[0]
    assert tmax < vmin, "tuning rows overlap the validation year - stop and look"
    assert fmax < emin, "refit rows overlap the evaluation year - stop and look"
    if not check:
        assert fmax == vmax, "refit should end with the validation year - stop and look"
    print(f"boundary checks passed: tune-train ends {tmax} < validate starts {vmin}; "
          f"refit ends {fmax} < evaluate starts {emin}")

    t0 = time.time()
    tune_log = []
    if check:
        national_cap = 2.0 * spark.table("t100_model_prepped").filter("split = 'train'").agg(F.max("label")).first()[0]
        settings = WINNERS_03E
        prep_final = Prep(final_train, stored_cap=national_cap)
    else:
        prep_tune = Prep(tune_train)
        print("tuning prep :", prep_tune.describe())
        tt, vv = prep_tune.apply(tune_train), prep_tune.apply(val)
        best = {}
        for name, (kind, grid) in GRID.items():
            for params in grid:
                try:
                    m = build(kind, params, prep_tune.zero_var).fit(tt)
                    s = wape(predict(m, vv, name, params.get("variant"), 0, prep_tune.cap, year))
                except Exception as ex:          # e.g. Tweedie "Failed to find a default value for link" on Databricks
                    print(f"  {name} {params} FAILED: {str(ex).splitlines()[0][:120]}")
                    s = None
                tune_log.append((year, name, str(params), s))
                if s is not None and (name not in best or s < best[name][1]):
                    best[name] = (params, s)
        missing = [m for m in MODEL_NAMES if m not in best]
        assert not missing, f"every setting failed for {missing} - stop and look"
        settings = {m: (GRID[m][0], best[m][0]) for m in MODEL_NAMES}
        for m in MODEL_NAMES:
            print(f"  chosen  {m:30s} {str(best[m][0]):46s} validate WAPE {best[m][1]:.4f}")
        prep_final = Prep(final_train)
    print("refit prep  :", prep_final.describe())

    ft, ev = prep_final.apply(final_train), prep_final.apply(evals)
    preds = []
    for name, (kind, params) in settings.items():
        for s in (SEEDS if kind in ("rf", "gbt") else [SEED]):
            m = build(kind, params, prep_final.zero_var, seed=s).fit(ft)
            preds.append(predict(m, ev, name, params.get("variant"), s if kind in ("rf", "gbt") else 0,
                                 prep_final.cap, year))
    for bname, col in BASELINES.items():
        preds.append(ev.select(*KEEP, F.lit(year).alias("eval_year"), F.lit(bname).alias("model"),
                               F.lit(0).alias("seed"), F.col(col).cast("double").alias("pred")))
    allp = preds[0]
    for p in preds[1:]:
        allp = allp.unionByName(p)
    chosen = [(year, m, str(p)) for m, (k, p) in settings.items()]
    return allp, tune_log, chosen, time.time() - t0

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Code check: re-run 03e's original setup (train to 2023, 03e's settings, lists and cap)
# MAGIC Must reproduce notebook 03e (UPS + FedEx LAX, 2025 / 2026 H1):
# MAGIC Decision Tree **0.1288 / 0.1288**, Linear Regression **0.1416 / 0.1020**, last month **0.1128 / 0.1059**,
# MAGIC Random Forest about **0.1038 / 0.0832**. If DT, LR or last month don't match, stop: something differs from 03e.

# COMMAND ----------

if RUN_CODE_CHECK:
    cp, _, _, secs = run_year(2025, check=True)
    cp = cp.withColumn("period", F.when(F.year("label_month") == 2025, "2025").otherwise("2026 H1"))
    cp.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_rolling_check")
    cp = spark.table("t100_rolling_check")
    (cp.groupBy("period", "model", "seed")
       .agg((F.sum(F.abs(F.col("pred") - F.col("label"))) / F.sum("label")).alias("w"))
       .groupBy("period", "model").agg(F.round(F.avg("w"), 4).alias("WAPE"))
       .groupBy("model").pivot("period", ["2025", "2026 H1"]).agg(F.first("WAPE"))
       .orderBy("2025").show(truncate=False))
    print(f"code check done in {secs/60:.1f} min")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Run every year (saved one year at a time; re-running skips saved years)

# COMMAND ----------

done = set()
if spark.catalog.tableExists("t100_rolling_predictions"):
    done = {r["eval_year"] for r in spark.table("t100_rolling_predictions").select("eval_year").distinct().collect()}
print("years already saved:", sorted(done))

for y in YEARS:
    if y in done:
        print(f"{y}: already saved - skipped")
        continue
    preds, tune_log, chosen, secs = run_year(y)
    preds.write.mode("append").saveAsTable("t100_rolling_predictions")
    if tune_log:
        spark.createDataFrame(tune_log, "eval_year int, model string, params string, val_wape double") \
             .write.mode("append").saveAsTable("t100_rolling_tuning")
    spark.createDataFrame(chosen, "eval_year int, model string, params string") \
         .write.mode("append").saveAsTable("t100_rolling_chosen")
    saved = spark.table("t100_rolling_predictions").filter(F.col("eval_year") == y)
    bad = saved.filter(F.col("pred").isNull() | F.isnan("pred")).count()
    per = sorted({r["n"] for r in saved.groupBy("model", "seed").agg(F.count("*").alias("n")).collect()})
    assert bad == 0 and len(per) == 1, f"{y}: blank/NaN predictions or unequal rows per model - stop and look"
    quick = (saved.groupBy("model", "seed").agg((F.sum(F.abs(F.col("pred") - F.col("label"))) / F.sum("label")).alias("w"))
             .groupBy("model").agg(F.avg("w").alias("wape")).orderBy("wape").collect())
    print(f"{y} WAPE:", " | ".join(f"{r['model']} {r['wape']:.4f}" for r in quick))
    print(f"{y} done in {secs/60:.1f} min")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Results tables
# MAGIC WAPE = total absolute forecast error / total actual pounds (lower is better). RF and GBT: each seed scored on its
# MAGIC own, then the scores averaged. "Pooled" = all evaluated years together.

# COMMAND ----------

P = spark.table("t100_rolling_predictions").filter(F.col("eval_year").isin(YEARS))
print("years in the table:", sorted(r["eval_year"] for r in P.select("eval_year").distinct().collect()))


def score(pdf, group):
    sl = (pdf.withColumn("slice", F.lit("UPS+FedEx LAX"))
          .unionByName(pdf.filter("is_ups_lax").withColumn("slice", F.lit("UPS-LAX")))
          .unionByName(pdf.filter("is_fedex_lax").withColumn("slice", F.lit("FedEx-LAX"))))
    e = F.col("pred") - F.col("label")
    per_seed = (sl.groupBy(*group, "slice", "model", "seed")
                .agg(F.count("*").alias("rows"), F.sum(F.abs(e)).alias("sae"), F.sum(F.abs("label")).alias("sy"),
                     F.sum(e * e).alias("sse"))
                .withColumn("wape", F.col("sae") / F.col("sy"))
                .withColumn("rmse_k", F.sqrt(F.col("sse") / F.col("rows")) / 1e3))
    out = (per_seed.groupBy(*group, "slice", "model")
           .agg(F.first("rows").alias("rows"), F.count("*").alias("seeds"), F.avg("wape").alias("wape"),
                F.min("wape").alias("wape_best"), F.max("wape").alias("wape_worst"), F.avg("rmse_k").alias("rmse_k")))
    lm = out.filter(F.col("model") == "last_month").select(*group, "slice", F.col("wape").alias("_lm"))
    return (out.join(lm, group + ["slice"], "left")
            .withColumn("vs_last_month_pct", (1 - F.col("wape") / F.col("_lm")) * 100).drop("_lm"))


by_year = score(P, ["eval_year"])
by_year.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_rolling_by_year")
pooled = score(P.withColumn("eval_year", F.lit(0)), ["eval_year"]).drop("eval_year")
pooled.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_rolling_pooled")
by_year, pooled = spark.table("t100_rolling_by_year"), spark.table("t100_rolling_pooled")

print("WAPE by year, UPS + FedEx LAX:")
(by_year.filter(F.col("slice") == "UPS+FedEx LAX").groupBy("eval_year").pivot("model", ALL_METHODS)
 .agg(F.round(F.first("wape"), 4)).orderBy("eval_year").show(30, truncate=False))

for sl in ["UPS+FedEx LAX", "UPS-LAX", "FedEx-LAX"]:
    print(f"Pooled over all years, {sl}:")
    (pooled.filter(F.col("slice") == sl).orderBy("wape")
     .select("model", "rows", F.round("wape", 4).alias("WAPE"), F.round("rmse_k", 1).alias("RMSE_k_lbs"),
             F.round("vs_last_month_pct", 1).alias("vs_last_month_pct")).show(truncate=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ### How many years each method beat each baseline, and how often it was the lowest of all 8
# MAGIC "Lowest of all 8" counts every method, including the baselines, so the column adds up to the number of years.

# COMMAND ----------

for sl in ["UPS+FedEx LAX", "UPS-LAX", "FedEx-LAX"]:
    rows = by_year.filter(F.col("slice") == sl).select("eval_year", "model", "wape", "wape_worst").collect()
    w, worst = {}, {}
    for r in rows:
        w.setdefault(r["eval_year"], {})[r["model"]] = r["wape"]
        worst.setdefault(r["eval_year"], {})[r["model"]] = r["wape_worst"]
    yrs = sorted(w)
    lowest = {m: 0 for m in ALL_METHODS}
    for y in yrs:
        lowest[min(w[y], key=w[y].get)] += 1
    table = []
    for m in ALL_METHODS:
        gains = sorted((1 - w[y][m] / w[y]["last_month"]) * 100 for y in yrs)
        mid = (gains[len(gains) // 2] + gains[(len(gains) - 1) // 2]) / 2
        table.append((m,
                      sum(w[y][m] < w[y]["last_month"] for y in yrs),
                      sum(worst[y][m] < w[y]["last_month"] for y in yrs),
                      sum(w[y][m] < w[y]["avg_12_months"] for y in yrs),
                      sum(w[y][m] < w[y]["same_month_last_year"] for y in yrs),
                      lowest[m], round(mid, 1)))
    print(f"\n{sl} ({len(yrs)} years)")
    spark.createDataFrame(table, "method string, beats_last_month int, beats_last_month_every_seed int, "
                                 "beats_12mo_avg int, beats_same_month_last_year int, lowest_of_all_8 int, "
                                 "median_yearly_pct_vs_last_month double").show(truncate=False)
    print("check: lowest_of_all_8 adds up to", sum(lowest.values()), "=", len(yrs), "years")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 - Chart for the slides

# COMMAND ----------

import matplotlib.pyplot as plt

rows = by_year.filter(F.col("slice") == "UPS+FedEx LAX").select("eval_year", "model", "wape").collect()
series = {}
for r in rows:
    series.setdefault(r["model"], {})[r["eval_year"]] = r["wape"]
yrs = sorted({r["eval_year"] for r in rows})
style = {"Random Forest": dict(color="#2E8B57", lw=3, marker="s", label="RF"),
         "Linear Regression": dict(color="#1f77b4", lw=1.5, marker="o", label="LR"),
         "Decision Tree": dict(color="#9467bd", lw=1.2, marker=".", alpha=0.7, label="DT"),
         "Gradient-Boosted Trees": dict(color="#8c564b", lw=1.2, marker=".", alpha=0.7, label="GBT"),
         "Generalized Linear Regression": dict(color="#bcbd22", lw=1.2, marker=".", alpha=0.7, label="GLR"),
         "last_month": dict(color="black", lw=2.5, ls="--", marker="^", label="baseline: last month"),
         "avg_12_months": dict(color="gray", lw=1.5, ls=":", label="baseline: 12-month avg")}
fig, ax = plt.subplots(figsize=(12, 5.5))
for m, st in style.items():
    ax.plot(yrs, [series[m][y] for y in yrs], **st)
ax.set_xticks(yrs)
ax.set_ylabel("WAPE (lower = better)")
ax.set_title("UPS + FedEx LAX: year-by-year backtest, each year trained only on earlier years")
ax.grid(alpha=0.3)
ax.legend(ncol=2, fontsize=10)
fig.tight_layout()
fig.savefig(FIG_DIR + "rolling_backtest_wape_by_year.png", dpi=150)
plt.show()
print("saved:", FIG_DIR + "rolling_backtest_wape_by_year.png")
print("\nPaste everything this notebook printed back into the chat.")
