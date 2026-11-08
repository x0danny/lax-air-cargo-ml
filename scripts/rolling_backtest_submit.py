"""
rolling_backtest_submit.py - year-by-year (expanding-window) backtest of the 5 LAX models, 2010-2023.

Question: does Random Forest beat the simple baselines across many years, or was 2025 an especially good year?

For each evaluation year Y (default 2010..2023), using ONLY earlier data:
  1. Tune:     fit every candidate setting on label months Oct 2003 .. Dec (Y-2)
  2. Choose:   pick each model's setting by WAPE on label months in year Y-1
  3. Refit:    refit the chosen settings on Oct 2003 .. Dec (Y-1)
  4. Evaluate: score one-month-ahead forecasts for every label month in year Y
Learned preprocessing follows the same boundaries: the "top-K, rest = Other" category lists, the prediction cap
(2x the biggest training month) and the zero-variance clue list are rebuilt from the tuning rows in step 1 and
again from the refit rows in step 3. The 2003-2023 lists and cap stored in lax_rows.parquet are NOT used.

Same as notebook 03e: UPS + FedEx LAX rows, same clues, same 5 models and grids, same 3 baselines, RF and GBT fit
with seeds 42, 1, 2 and scored per seed. One difference: the cap here comes from the LAX training rows of each fold
(03e used 2x the biggest month in the NATIONAL training data, which the LAX file can't recompute per year).

Each row's clues come from its feature month and earlier (built in notebook 02), so a 2010 row holds nothing from
later years. Like the main results, this assumes last month's numbers were available in time (BTS publishes later).

Run:
  spark-submit --master yarn rolling_backtest_submit.py --input t100/lax_rows.parquet --output t100/rolling
  spark-submit --master local[2] rolling_backtest_submit.py --input data/lax_rows.parquet --output out/rolling
  Add --replicate-03e to first re-run the original 03e protocol (train <= 2023, tune on 2024, score 2025 and 2026,
  original lists and cap) as a code check: Decision Tree and Linear Regression should match 03e to 4 decimals.
Years already saved in --output are skipped, so the job can be stopped and restarted.
"""
import argparse
import platform
import sys
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import (LinearRegression, GeneralizedLinearRegression,
                                   DecisionTreeRegressor, RandomForestRegressor, GBTRegressor)

SEED = 42
SEEDS = [42, 1, 2]
MAX_BINS = 64
FIRST_LABEL = "2003-10-01"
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
GRID = {   # 03e's grid
    "Linear Regression": ("lr", [{"regParam": 0.0}, {"regParam": 0.01}, {"regParam": 0.1}]),
    "Generalized Linear Regression": ("glr", [{"variant": "poisson", "regParam": 0.01},
                                              {"variant": "tweedie", "regParam": 0.01},
                                              {"variant": "gaussian_log", "regParam": 0.01}]),
    "Decision Tree": ("dt", [{"maxDepth": d, "minInstancesPerNode": m} for d in [4, 6, 8] for m in [10, 50]]),
    "Random Forest": ("rf", [{"maxDepth": d, "minInstancesPerNode": m} for d in [6, 8, 10] for m in [10, 50]]),
    "Gradient-Boosted Trees": ("gbt", [{"maxDepth": d, "minInstancesPerNode": 10} for d in [3, 4, 6]]),
}
WINNERS_03E = {   # used only by --replicate-03e
    "Linear Regression": ("lr", {"regParam": 0.0}),
    "Generalized Linear Regression": ("glr", {"variant": "poisson", "regParam": 0.01}),
    "Decision Tree": ("dt", {"maxDepth": 8, "minInstancesPerNode": 10}),
    "Random Forest": ("rf", {"maxDepth": 8, "minInstancesPerNode": 10}),
    "Gradient-Boosted Trees": ("gbt", {"maxDepth": 6, "minInstancesPerNode": 10}),
}
NUMERIC = (set(MAIN_CLUES) | {"log_" + c for c in LOG_COLS} |
           {"label", "wt_lag1", "wt_lag12", "wt_avg12", "change", "label_m", "log_label", "cap_lbs"})


def banner(txt):
    print("\n" + "=" * 100 + "\n" + txt + "\n" + "=" * 100, flush=True)


def one_hot(in_cols, out_cols):
    try:
        from pyspark.ml.feature import OneHotEncoder
        return OneHotEncoder(inputCols=in_cols, outputCols=out_cols, handleInvalid="keep")
    except TypeError:
        from pyspark.ml.feature import OneHotEncoderEstimator
        return OneHotEncoderEstimator(inputCols=in_cols, outputCols=out_cols, handleInvalid="keep")


def build(kind, params, zero_var, seed=SEED):
    """Same pipeline as notebook 03e / lax_models_submit.py."""
    linear = kind in ("lr", "glr")
    cats = CAT_G + (["month_g"] if linear else [])
    stages = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cats]
    if linear:
        stages.append(one_hot([c + "_idx" for c in cats], [c + "_vec" for c in cats]))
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
        merged = dict(maxBins=MAX_BINS, minInstancesPerNode=50, seed=seed)
        merged.update(params)
        params = merged
    if kind == "lr":
        est = LinearRegression(maxIter=100, elasticNetParam=0.0, **dict(common, **params))
    elif kind == "glr" and variant == "tweedie":
        est = GeneralizedLinearRegression(family="tweedie", variancePower=1.5, linkPower=0.0, maxIter=50,
                                          **dict(common, **params))
    elif kind == "glr" and variant == "poisson":
        est = GeneralizedLinearRegression(family="poisson", link="log", maxIter=50, **dict(common, **params))
    elif kind == "glr" and variant == "gaussian_log":
        est = GeneralizedLinearRegression(family="gaussian", link="identity", maxIter=50, **dict(common, **params))
    elif kind == "dt":
        est = DecisionTreeRegressor(**dict(common, **params))
    elif kind == "rf":
        est = RandomForestRegressor(numTrees=30, subsamplingRate=0.7, featureSubsetStrategy="onethird",
                                    **dict(common, **params))
    elif kind == "gbt":
        est = GBTRegressor(maxIter=50, stepSize=0.1, subsamplingRate=0.8, **dict(common, **params))
    else:
        raise ValueError("unknown model %s %s" % (kind, variant))
    return Pipeline(stages=stages + [est])


def to_lbs(variant):
    p = F.col("prediction")
    if variant in ("tweedie", "poisson"):
        return p * 1e6
    if variant == "gaussian_log":
        return F.expm1(p)
    return F.col("wt_lag1") + p


class Prep(object):
    """Preprocessing learned from ONE set of training rows: top-K lists, cap, zero-variance clues."""

    def __init__(self, train_df, use_stored=False):
        if use_stored:                 # --replicate-03e: the lists / cap stored in the parquet (03e's)
            self.top = None
            self.cap = train_df.agg(F.max("cap_lbs")).first()[0]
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

    def apply(self, df):
        if self.top is None:
            return df
        for c in CAT_RAW:
            df = df.withColumn(c + "_g", F.when(F.col(c).isin(self.top[c]), F.col(c)).otherwise(F.lit("Other")))
        return df

    def describe(self):
        sizes = "stored 03e lists" if self.top is None else ", ".join(
            "%s %d" % (c, len(v)) for c, v in self.top.items())
        return "learned from rows up to %s | groups: %s | cap %s lbs | zero-var: %s" % (
            self.train_max_month, sizes, "{:,.0f}".format(self.cap), sorted(self.zero_var) or "none")


def predict(model, df, name, variant, seed, cap, year):
    p = F.least(F.greatest(to_lbs(variant), F.lit(0.0)), F.lit(cap))
    return model.transform(df).select(*KEEP, F.lit(year).alias("eval_year"), F.lit(name).alias("model"),
                                      F.lit(seed).alias("seed"), p.alias("pred"))


def wape(pred_df):
    r = pred_df.agg(F.sum(F.abs(F.col("pred") - F.col("label"))).alias("e"), F.sum(F.abs("label")).alias("y")).first()
    return r["e"] / r["y"] if r["y"] else None


def months(df):
    r = df.agg(F.count("*").alias("n"), F.min("label_month").alias("lo"), F.max("label_month").alias("hi")).first()
    return "%5d rows  %s .. %s" % (r["n"], r["lo"], r["hi"])


def run_fold(spark, df, year, out_dir, replicate=False):
    """One evaluation year. Returns the predictions DataFrame (also saved)."""
    if replicate:
        tune_train = df.filter("split = 'train'")
        val = df.filter("split = 'validate'")
        final_train = tune_train                               # 03e did not refit with 2024
        evals = df.filter(F.col("split").isin("test", "demo_2026"))
        tag = "replicate_03e"
    else:
        tune_end = "%d-12-01" % (year - 2)
        val_lo, val_hi = "%d-01-01" % (year - 1), "%d-12-01" % (year - 1)
        final_end = "%d-12-01" % (year - 1)
        ev_lo, ev_hi = "%d-01-01" % year, "%d-12-01" % year
        lm = F.col("label_month")
        tune_train = df.filter((lm >= F.to_date(F.lit(FIRST_LABEL))) & (lm <= F.to_date(F.lit(tune_end))))
        val = df.filter((lm >= F.to_date(F.lit(val_lo))) & (lm <= F.to_date(F.lit(val_hi))))
        final_train = df.filter((lm >= F.to_date(F.lit(FIRST_LABEL))) & (lm <= F.to_date(F.lit(final_end))))
        evals = df.filter((lm >= F.to_date(F.lit(ev_lo))) & (lm <= F.to_date(F.lit(ev_hi))))
        tag = "year_%d" % year

    banner("EVALUATION %s" % tag)
    print("tune-train :", months(tune_train))
    print("validate   :", months(val))
    print("refit-train:", months(final_train))
    print("evaluate   :", months(evals))
    # boundary checks: nothing used for choosing or fitting may be on/after the months it is judged on
    tmax = tune_train.agg(F.max("label_month")).first()[0]
    vmin, vmax = val.agg(F.min("label_month"), F.max("label_month")).first()
    fmax = final_train.agg(F.max("label_month")).first()[0]
    emin = evals.agg(F.min("label_month")).first()[0]
    assert tmax < vmin, "tuning rows overlap the validation year"
    assert fmax < emin, "refit rows overlap the evaluation year"
    if not replicate:
        assert fmax == vmax, "refit should end with the validation year"
    print("boundary checks passed: tune-train ends %s < validate starts %s; refit ends %s < evaluate starts %s"
          % (tmax, vmin, fmax, emin), flush=True)

    # ---- Step 1-2: tune on tune_train, choose on val (preprocessing learned from tune_train only)
    t0 = time.time()
    if replicate:
        settings = WINNERS_03E
        tune_log = []
        prep_final = Prep(final_train, use_stored=True)
        print("using 03e's winning settings and stored lists / cap")
    else:
        prep_tune = Prep(tune_train)
        print("tuning prep :", prep_tune.describe())
        tt, vv = prep_tune.apply(tune_train).cache(), prep_tune.apply(val).cache()
        best, tune_log = {}, []
        for name, (kind, grid) in GRID.items():
            for params in grid:
                try:
                    m = build(kind, params, prep_tune.zero_var).fit(tt)
                    s = wape(predict(m, vv, name, params.get("variant"), 0, prep_tune.cap, year))
                except Exception as ex:          # e.g. Tweedie "Failed to find a default value for link"
                    print("  %s %s FAILED: %s" % (name, params, str(ex).splitlines()[0][:120]))
                    s = None
                tune_log.append((year, name, str(params), s))
                if s is not None and (name not in best or s < best[name][1]):
                    best[name] = (params, s)
        tt.unpersist()
        vv.unpersist()
        missing = [n for n in MODEL_NAMES if n not in best]
        assert not missing, "every setting failed for %s" % missing
        settings = {n: (GRID[n][0], best[n][0]) for n in MODEL_NAMES}
        for n in MODEL_NAMES:
            print("  chosen  %-30s %-46s val WAPE %.4f" % (n, best[n][0], best[n][1]))
        prep_final = Prep(final_train)
    print("refit prep  :", prep_final.describe())

    # ---- Step 3-4: refit on final_train with refit-time preprocessing, score the evaluation months
    ft, ev = prep_final.apply(final_train).cache(), prep_final.apply(evals).cache()
    preds = []
    for name, (kind, params) in settings.items():
        for s in (SEEDS if kind in ("rf", "gbt") else [SEED]):
            m = build(kind, params, prep_final.zero_var, seed=s).fit(ft)
            preds.append(predict(m, ev, name, params.get("variant"), s if kind in ("rf", "gbt") else 0,
                                 prep_final.cap, year))
    for bname, col in BASELINES.items():
        preds.append(ev.select(*KEEP, F.lit(year).alias("eval_year"), F.lit(bname).alias("model"),
                               F.lit(0).alias("seed"), F.col(col).alias("pred")))
    allp = preds[0]
    for p in preds[1:]:
        allp = allp.unionByName(p)
    path = "%s/predictions/%s" % (out_dir, tag)
    allp.coalesce(1).write.mode("overwrite").option("header", "true").csv(path)
    allp = spark.read.option("header", "true").option("inferSchema", "true").csv(path)
    bad = allp.filter(F.col("pred").isNull() | F.isnan("pred")).count()
    per = sorted({r["n"] for r in allp.groupBy("model", "seed").agg(F.count("*").alias("n")).collect()})
    assert bad == 0 and len(per) == 1, "prediction check failed (blank/NaN or unequal rows) - stop and look"
    ft.unpersist()
    ev.unpersist()

    if tune_log:
        spark.createDataFrame(tune_log, "eval_year int, model string, params string, val_wape double") \
             .coalesce(1).write.mode("overwrite").option("header", "true").csv("%s/tuning/%s" % (out_dir, tag))
    chosen = [(year, n, str(p)) for n, (k, p) in settings.items()]
    spark.createDataFrame(chosen, "eval_year int, model string, params string") \
         .coalesce(1).write.mode("overwrite").option("header", "true").csv("%s/chosen/%s" % (out_dir, tag))
    quick = (allp.groupBy("model", "seed").agg((F.sum(F.abs(F.col("pred") - F.col("label"))) / F.sum("label")).alias("w"))
             .groupBy("model").agg(F.avg("w").alias("wape")).orderBy("wape").collect())
    print("WAPE (UPS+FedEx LAX, seeds averaged):", " | ".join("%s %.4f" % (r["model"], r["wape"]) for r in quick))
    print("%s done in %.1f min" % (tag, (time.time() - t0) / 60), flush=True)
    return allp


def score_table(allp, group):
    """Per seed first, then average across seeds (same rule as 03e)."""
    sl = (allp.withColumn("slice", F.lit("UPS+FedEx LAX"))
          .unionByName(allp.filter("is_ups_lax").withColumn("slice", F.lit("UPS-LAX")))
          .unionByName(allp.filter("is_fedex_lax").withColumn("slice", F.lit("FedEx-LAX"))))
    e = F.col("pred") - F.col("label")
    per_seed = (sl.groupBy(*(group + ["slice", "model", "seed"]))
                .agg(F.count("*").alias("rows"), F.sum(F.abs(e)).alias("sae"), F.sum(F.abs("label")).alias("sy"),
                     F.sum(e * e).alias("sse"))
                .withColumn("wape", F.col("sae") / F.col("sy"))
                .withColumn("rmse_k", F.sqrt(F.col("sse") / F.col("rows")) / 1e3))
    out = (per_seed.groupBy(*(group + ["slice", "model"]))
           .agg(F.first("rows").alias("rows"), F.count("*").alias("seeds"), F.avg("wape").alias("wape"),
                F.min("wape").alias("wape_best"), F.max("wape").alias("wape_worst"), F.avg("rmse_k").alias("rmse_k")))
    lm = out.filter(F.col("model") == "last_month").select(*(group + ["slice"]), F.col("wape").alias("_lm"))
    return (out.join(lm, group + ["slice"], "left")
            .withColumn("vs_last_month_pct", (1 - F.col("wape") / F.col("_lm")) * 100).drop("_lm"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--first-year", type=int, default=2010)
    ap.add_argument("--last-year", type=int, default=2023)
    ap.add_argument("--replicate-03e", action="store_true", help="run the original 03e protocol first (code check)")
    ap.add_argument("--only-replicate", action="store_true", help="run only the 03e code check")
    args = ap.parse_args()

    t_start = time.time()
    spark = SparkSession.builder.appName("CIS5560_Team2_LAX_rolling_backtest").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    banner("SETUP")
    print("Spark", spark.version, "| Python", platform.python_version(), "| master", spark.sparkContext.master)
    out = args.output.rstrip("/")

    df = spark.read.parquet(args.input)
    for c in NUMERIC:
        df = df.withColumn(c, F.col(c).cast("double"))
    for c in CAT_RAW + CAT_G + ["month_g", "split", "route"]:
        df = df.withColumn(c, F.col(c).cast("string"))
    for c in ["is_ups_lax", "is_fedex_lax"]:
        df = df.withColumn(c, F.col(c).cast("boolean"))
    df = df.withColumn("label_month", F.to_date(F.col("label_month"))).cache()
    print("rows:", df.count(), "| label months", df.agg(F.min("label_month")).first()[0], "..",
          df.agg(F.max("label_month")).first()[0])
    assert df.filter(~F.col("carrier").isin("5X", "FX")).count() == 0
    assert df.groupBy(*KEY).count().filter("count > 1").count() == 0, "duplicate route-months"

    fs = spark._jvm.org.apache.hadoop.fs.FileSystem.get(spark._jsc.hadoopConfiguration())

    def done(tag):
        return fs.exists(spark._jvm.org.apache.hadoop.fs.Path("%s/predictions/%s/_SUCCESS" % (out, tag)))

    if args.replicate_03e or args.only_replicate:
        rp = run_fold(spark, df, 2025, out, replicate=True)
        t = score_table(rp.withColumn("split", F.when(F.year("label_month") == 2025, "2025").otherwise("2026 H1")),
                        ["split"])
        banner("CODE CHECK vs 03e (Databricks): DT 0.1288 / 0.1288, LR 0.1416 / 0.1020, last month 0.1128 / 0.1059")
        t.filter(F.col("slice") == "UPS+FedEx LAX").orderBy("split", "wape") \
         .select("split", "model", "rows", F.round("wape", 4).alias("wape")).show(30, truncate=False)
        if args.only_replicate:
            spark.stop()
            return

    for y in range(args.first_year, args.last_year + 1):
        if done("year_%d" % y):
            print("year %d already saved - skipped" % y)
            continue
        run_fold(spark, df, y, out)

    banner("SUMMARY %d-%d" % (args.first_year, args.last_year))
    allp = spark.read.option("header", "true").option("inferSchema", "true").csv(
        ["%s/predictions/year_%d" % (out, y) for y in range(args.first_year, args.last_year + 1)])
    by_year = score_table(allp, ["eval_year"])
    pooled = score_table(allp.withColumn("eval_year", F.lit("pooled")), ["eval_year"])
    by_year.coalesce(1).write.mode("overwrite").option("header", "true").csv(out + "/summary_by_year")
    pooled.coalesce(1).write.mode("overwrite").option("header", "true").csv(out + "/summary_pooled")
    by_year.filter(F.col("slice") == "UPS+FedEx LAX").groupBy("eval_year").pivot("model") \
           .agg(F.round(F.first("wape"), 4)).orderBy("eval_year").show(30, truncate=False)
    pooled.filter(F.col("slice") == "UPS+FedEx LAX").orderBy("wape") \
          .select("model", "rows", F.round("wape", 4).alias("pooled_wape"),
                  F.round("vs_last_month_pct", 1).alias("vs_last_month_pct")).show(truncate=False)
    print("Total time: %.1f min" % ((time.time() - t_start) / 60))
    spark.stop()


if __name__ == "__main__":
    sys.exit(main())
