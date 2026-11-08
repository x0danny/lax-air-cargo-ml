"""
lax_models_submit.py - the 5 LAX-only models from notebook 03e, as a spark-submit job (CIS 5560 lab cluster).

What it does (same rules as notebook 03e):
  - Reads the model-ready UPS + FedEx LAX rows (exported from Databricks by notebook 09) from HDFS.
  - Trains 5 Spark ML models on Oct 2003 - Dec 2023: Linear Regression, Generalized Linear Regression (Poisson),
    Decision Tree, Random Forest, Gradient-Boosted Trees. RF and GBT are fit with 3 seeds (42, 1, 2).
  - Scores 2024 (picks settings), 2025 (test), Jan-Jun 2026 against 3 simple baselines.
  - Scores per seed, then averages (same as 03e). Prints the tables and saves CSVs to HDFS.

Settings: by default uses the winners 03e picked on 2024 WAPE. Add --tune to re-run 03e's whole grid search here.

Run (on the cluster):
  spark-submit --master yarn lax_models_submit.py --input t100/lax_rows.parquet --output t100/out
  (use --master local[*] if the lab says to run locally)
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

# ---------------------------------------------------------------- settings (copied from notebook 03e)
SEED = 42
SEEDS = [42, 1, 2]
MAX_BINS = 64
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
LINEAR_DROP = {"freight_lag1", "wt_avg3", "is_peak_season", "label_month_of_year"}
LOG_COLS = ["wt_lag1", "wt_lag2", "wt_lag3", "wt_lag12", "wt_avg3", "wt_avg12",
            "freight_lag1", "mail_lag1", "mail_avg12", "dep_lag1", "dep_avg12",
            "route_age_months", "payload_per_departure", "block_min_per_departure", "distance",
            "carrier_wt_lag1", "carrier_yoy_growth", "origin_out_wt_lag1", "dest_in_wt_lag1",
            "mkt_wt_lag1", "mkt_wt_avg3"]
KEY = ["carrier", "origin", "dest", "label_month"]
KEEP = ["carrier", "origin", "dest", "label_month", "split", "is_ups_lax", "is_fedex_lax", "label", "wt_lag1"]
BASELINES = {"last_month": "wt_lag1", "same_month_last_year": "wt_lag12", "avg_12_months": "wt_avg12"}
PERIOD = {"validate": "2024 (picks settings)", "test": "2025 (test)", "demo_2026": "2026 Jan-Jun"}

# Winners notebook 03e picked by 2024 WAPE (RESULTS_03e.md)
WINNERS = {
    "Linear Regression": ("lr", {"regParam": 0.0}),
    "Generalized Linear Regression": ("glr", {"variant": "poisson", "regParam": 0.01}),
    "Decision Tree": ("dt", {"maxDepth": 8, "minInstancesPerNode": 10}),
    "Random Forest": ("rf", {"maxDepth": 8, "minInstancesPerNode": 10}),
    "Gradient-Boosted Trees": ("gbt", {"maxDepth": 6, "minInstancesPerNode": 10}),
}
# 03e's full grid (used only with --tune)
GRID = {
    "Linear Regression": ("lr", [{"regParam": 0.0}, {"regParam": 0.01}, {"regParam": 0.1}]),
    "Generalized Linear Regression": ("glr", [{"variant": "poisson", "regParam": 0.01},
                                              {"variant": "tweedie", "regParam": 0.01},
                                              {"variant": "gaussian_log", "regParam": 0.01}]),
    "Decision Tree": ("dt", [{"maxDepth": d, "minInstancesPerNode": m} for d in [4, 6, 8] for m in [10, 50]]),
    "Random Forest": ("rf", [{"maxDepth": d, "minInstancesPerNode": m} for d in [6, 8, 10] for m in [10, 50]]),
    "Gradient-Boosted Trees": ("gbt", [{"maxDepth": d, "minInstancesPerNode": 10} for d in [3, 4, 6]]),
}
# Databricks 03e results (WAPE, UPS+FedEx LAX), to compare against
REF_03E = {("test", "last_month"): 0.1128, ("test", "Random Forest"): 0.1038,
           ("demo_2026", "last_month"): 0.1059, ("demo_2026", "Random Forest"): 0.0832}

NUMERIC = (set(MAIN_CLUES) | {"log_" + c for c in LOG_COLS} |
           {"label", "wt_lag1", "wt_lag12", "wt_avg12", "change", "label_m", "log_label", "cap_lbs"})


def banner(txt):
    print("\n" + "=" * 100 + "\n" + txt + "\n" + "=" * 100, flush=True)


def one_hot(in_cols, out_cols):
    """OneHotEncoder that works on Spark 3.x and on older Spark 2.3/2.4 clusters."""
    try:
        from pyspark.ml.feature import OneHotEncoder
        return OneHotEncoder(inputCols=in_cols, outputCols=out_cols, handleInvalid="keep")
    except TypeError:
        from pyspark.ml.feature import OneHotEncoderEstimator
        return OneHotEncoderEstimator(inputCols=in_cols, outputCols=out_cols, handleInvalid="keep")


def build(kind, params, zero_var, seed=SEED):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="HDFS path to lax_rows.parquet")
    ap.add_argument("--output", required=True, help="HDFS folder for result CSVs")
    ap.add_argument("--tune", action="store_true", help="re-run 03e's grid search on 2024 (slower)")
    ap.add_argument("--no-ref-check", action="store_true", help="skip the 'matches Databricks' data check")
    args = ap.parse_args()

    t_start = time.time()
    spark = SparkSession.builder.appName("CIS5560_Team2_LAX_models").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    sc = spark.sparkContext

    banner("CLUSTER / SOFTWARE (for the specs slide)")
    print("Spark version:", spark.version)
    print("Python version:", platform.python_version())
    print("Master:", sc.master, "| default parallelism:", sc.defaultParallelism)
    for k in ["spark.executor.instances", "spark.executor.memory", "spark.executor.cores", "spark.driver.memory"]:
        print(k + ":", sc.getConf().get(k, "not set (cluster default)"))
    print("Input:", args.input, "| Output:", args.output, "| tune:", args.tune)

    # ------------------------------------------------------------ Step 1: load + checks
    banner("STEP 1 - Load the UPS + FedEx LAX rows from HDFS and check them")
    raw = spark.read.parquet(args.input)
    df = raw
    for c in NUMERIC:
        df = df.withColumn(c, F.col(c).cast("double"))
    for c in CAT_G + ["month_g", "carrier", "origin", "dest", "split"]:
        df = df.withColumn(c, F.col(c).cast("string"))
    for c in ["is_ups_lax", "is_fedex_lax"]:
        df = df.withColumn(c, F.col(c).cast("boolean"))
    df = df.withColumn("label_month", F.to_date(F.col("label_month")))

    out_dir = args.output.rstrip("/")
    df.write.mode("overwrite").parquet(out_dir + "/_rows_typed")   # save typed copy (no .cache needed)
    df = spark.read.parquet(out_dir + "/_rows_typed")

    CAP = df.agg(F.max("cap_lbs")).first()[0]
    train = df.filter("split = 'train'")
    validate = df.filter("split = 'validate'")
    test = df.filter("split = 'test'")
    scored = df.filter(F.col("split").isin(*PERIOD.keys()))

    (df.groupBy("split").agg(F.count("*").alias("rows"),
                             F.sum(F.col("is_ups_lax").cast("int")).alias("UPS_rows"),
                             F.sum(F.col("is_fedex_lax").cast("int")).alias("FedEx_rows"),
                             F.countDistinct("carrier", "origin", "dest").alias("routes"),
                             F.min("label_month").alias("from"), F.max("label_month").alias("to"))
     .orderBy("from").show(truncate=False))
    n_train = train.count()
    print("prediction cap (lbs): {:,.0f}".format(CAP))
    print("training rows: {:,} (03e: 6,441)".format(n_train))

    bad_carrier = df.filter(~F.col("carrier").isin("5X", "FX")).count()
    bad_airport = df.filter((F.col("origin") != "LAX") & (F.col("dest") != "LAX")).count()
    dupes = df.groupBy(*KEY).count().filter("count > 1").count()
    late_train = train.filter(F.col("label_month") > F.to_date(F.lit("2023-12-01"))).count()
    blanks = sum(df.filter(F.col(c).isNull()).count() for c in ["label", "wt_lag1", "wt_lag12", "wt_avg12"])
    e = test.agg(F.sum(F.abs(F.col("wt_lag1") - F.col("label"))).alias("e"), F.sum(F.abs("label")).alias("y")).first()
    lm_2025 = e["e"] / e["y"]
    print("rows not UPS/FedEx (must be 0):", bad_carrier)
    print("rows not touching LAX (must be 0):", bad_airport)
    print("duplicate route-months (must be 0):", dupes)
    print("training rows after Dec 2023 (must be 0):", late_train)
    print("blank answer/baseline values (must be 0):", blanks)
    print("2025 'same as last month' WAPE = {:.4f} (Databricks 03e: 0.1128)".format(lm_2025))
    assert bad_carrier == 0 and bad_airport == 0 and dupes == 0 and late_train == 0 and blanks == 0, \
        "data check failed - stop and look"
    if not args.no_ref_check:
        assert abs(lm_2025 - 0.1128) < 0.0005, "baseline does not match Databricks - wrong file? stop and look"
    print("ALL DATA CHECKS PASSED")

    cands = MAIN_CLUES + ["log_" + c for c in LOG_COLS]
    sd = train.agg(*[F.stddev(c).alias(c) for c in cands]).first()
    zero_var = {c for c in cands if not sd[c]}
    print("clues with no variation in training (left out of LR/GLR):", sorted(zero_var))

    def predict(model, data, name, variant, seed):
        p = F.least(F.greatest(to_lbs(variant), F.lit(0.0)), F.lit(CAP))
        return model.transform(data).select(*KEEP, F.lit(name).alias("model"), F.lit(seed).alias("seed"),
                                            p.alias("pred"))

    def wape(pred_df):
        r = pred_df.agg(F.sum(F.abs(F.col("pred") - F.col("label"))).alias("e"),
                        F.sum(F.abs("label")).alias("y")).first()
        return r["e"] / r["y"] if r["y"] else None

    # ------------------------------------------------------------ Step 2: settings
    if args.tune:
        banner("STEP 2 - Grid search on 2024 (same grid as 03e)")
        best = {}
        for name, (kind, grid) in GRID.items():
            for params in grid:
                t0 = time.time()
                try:
                    m = build(kind, params, zero_var).fit(train)
                    s = wape(predict(m, validate, name, params.get("variant"), 0))
                except Exception as ex:
                    print("{} {} FAILED: {}".format(name, params, str(ex)[:150]))
                    s = None
                print("{:30s} {:48s} 2024 WAPE {}  ({:.1f}s)".format(
                    name, str(params), "failed" if s is None else "{:.4f}".format(s), time.time() - t0), flush=True)
                if s is not None and (name not in best or s < best[name][1]):
                    best[name] = (params, s)
        settings = {n: (GRID[n][0], best[n][0]) for n in GRID if n in best}
        missing = [n for n in GRID if n not in best]
        assert not missing, "every setting failed for: %s" % missing
        print("\nWinning settings here vs Databricks 03e:")
        for n, (k, p) in settings.items():
            print("  {:30s} here {}  | 03e {}".format(n, p, WINNERS[n][1]))
    else:
        banner("STEP 2 - Using the settings 03e picked on 2024 (add --tune to redo the grid)")
        settings = WINNERS
        for n, (k, p) in settings.items():
            print("  {:30s} {}".format(n, p))

    # ------------------------------------------------------------ Step 3: final fit + score
    banner("STEP 3 - Train on Oct 2003 - Dec 2023, score 2024 / 2025 / 2026")
    preds, fit_secs = [], {}
    for name, (kind, params) in settings.items():
        for s in (SEEDS if kind in ("rf", "gbt") else [SEED]):
            t0 = time.time()
            m = build(kind, params, zero_var, seed=s).fit(train)
            secs = time.time() - t0
            fit_secs.setdefault(name, []).append(secs)
            preds.append(predict(m, scored, name, params.get("variant"), s if kind in ("rf", "gbt") else 0))
            print("{:30s} seed {:2d}: trained on {:,} rows in {:.1f}s".format(name, s, n_train, secs), flush=True)
    for bname, col in BASELINES.items():
        preds.append(scored.select(*KEEP, F.lit(bname).alias("model"), F.lit(0).alias("seed"),
                                   F.col(col).alias("pred")))
    allp = preds[0]
    for p in preds[1:]:
        allp = allp.unionByName(p)
    allp.write.mode("overwrite").parquet(out_dir + "/_predictions")
    allp = spark.read.parquet(out_dir + "/_predictions")

    bad = allp.filter(F.col("pred").isNull() | F.isnan("pred")).count()
    per = sorted({r["n"] for r in allp.groupBy("model", "seed").agg(F.count("*").alias("n")).collect()})
    print("blank/NaN predictions:", bad, "| rows per model+seed:", per)
    assert bad == 0 and len(per) == 1, "prediction check failed - stop and look"

    sliced = (allp.withColumn("slice", F.lit("UPS+FedEx LAX"))
              .unionByName(allp.filter("is_ups_lax").withColumn("slice", F.lit("UPS-LAX")))
              .unionByName(allp.filter("is_fedex_lax").withColumn("slice", F.lit("FedEx-LAX"))))
    y, err = F.col("label"), F.col("pred") - F.col("label")
    per_seed = (sliced.groupBy("split", "slice", "model", "seed")
                .agg(F.count("*").alias("rows"), F.var_pop(y).alias("_var"), F.sum(F.abs(y)).alias("_sy"),
                     F.sum(err * err).alias("_sse"), F.sum(F.abs(err)).alias("_sae"))
                .select("split", "slice", "model", "seed", "rows",
                        (F.sqrt(F.col("_sse") / F.col("rows")) / 1e3).alias("rmse_k"),
                        (F.col("_sae") / F.col("rows") / 1e3).alias("mae_k"),
                        (1 - F.col("_sse") / (F.col("_var") * F.col("rows"))).alias("r2"),
                        (F.col("_sae") / F.col("_sy")).alias("wape")))
    summ = (per_seed.groupBy("split", "slice", "model")
            .agg(F.first("rows").alias("rows"), F.count("*").alias("seeds"), F.avg("wape").alias("wape"),
                 F.min("wape").alias("wape_best"), F.max("wape").alias("wape_worst"),
                 F.avg("rmse_k").alias("rmse_k"), F.avg("mae_k").alias("mae_k"), F.avg("r2").alias("r2")))
    lm = summ.filter(F.col("model") == "last_month").select("split", "slice", F.col("wape").alias("_lm"))
    summ = (summ.join(lm, ["split", "slice"], "left")
            .withColumn("vs_last_month_pct", (1 - F.col("wape") / F.col("_lm")) * 100).drop("_lm"))
    summ.coalesce(1).write.mode("overwrite").option("header", "true").csv(out_dir + "/model_scores_csv")
    summ = spark.read.option("header", "true").option("inferSchema", "true").csv(out_dir + "/model_scores_csv")

    order = (F.when(F.col("model") == "last_month", 0)
             .when(F.col("model").isin(list(BASELINES)), 1).otherwise(2))
    for split in ["test", "demo_2026", "validate"]:
        for sl in ["UPS+FedEx LAX", "UPS-LAX", "FedEx-LAX"]:
            print("\n=== {} | {} ===".format(PERIOD[split], sl))
            (summ.filter((F.col("split") == split) & (F.col("slice") == sl)).orderBy(order, "wape")
             .select("model", "rows", "seeds", F.round("wape", 4).alias("WAPE"),
                     F.round("wape_best", 4).alias("best_seed"), F.round("wape_worst", 4).alias("worst_seed"),
                     F.round("rmse_k", 1).alias("RMSE_k_lbs"), F.round("mae_k", 1).alias("MAE_k_lbs"),
                     F.round("r2", 3).alias("R2"), F.round("vs_last_month_pct", 1).alias("vs_last_month_pct"))
             .show(truncate=False))

    # ------------------------------------------------------------ Step 4: compare with Databricks + timing
    banner("STEP 4 - Same answer as Databricks? + training time")
    print("Trees can move slightly between Spark versions/clusters even with the same seed. Close = OK.")
    for (split, model), ref in REF_03E.items():
        r = summ.filter((F.col("split") == split) & (F.col("slice") == "UPS+FedEx LAX")
                        & (F.col("model") == model)).first()
        if r:
            print("  {:10s} {:14s} cluster WAPE {:.4f} | Databricks 03e {:.4f} | diff {:+.4f}".format(
                split, model, r["wape"], ref, r["wape"] - ref))
    print("\nTraining seconds per fit ({:,} rows):".format(n_train))
    for n, v in fit_secs.items():
        print("  {:30s} {}".format(n, ", ".join("{:.1f}".format(x) for x in v)))

    allp.coalesce(1).write.mode("overwrite").option("header", "true").csv(out_dir + "/predictions_csv")
    print("\nSaved to HDFS:", out_dir + "/model_scores_csv", "and", out_dir + "/predictions_csv")
    print("Total job time: {:.1f} minutes".format((time.time() - t_start) / 60))
    print("DONE - paste everything above back into the chat.")
    spark.stop()


if __name__ == "__main__":
    sys.exit(main())
