# Databricks notebook source
# MAGIC %md
# MAGIC # 03d - Does learning from other routes help the LAX forecast?
# MAGIC
# MAGIC **The question (Daniel's):** we train on every U.S. cargo route. Does that actually make UPS and FedEx LAX
# MAGIC forecasts better than training only on LAX? Or is the national data just there for size?
# MAGIC
# MAGIC **Input:** `t100_model_prepped` (from notebook 03). Nothing from earlier notebooks is changed.
# MAGIC
# MAGIC **Same everything except the training rows.** One model type (Random Forest, same setup as notebook 03), same
# MAGIC clues, same target (next month's weight), same scoring rows: UPS and FedEx routes touching LAX.
# MAGIC
# MAGIC | # | Training pool | What it tests |
# MAGIC |---|---|---|
# MAGIC | 1 | National: all carriers, all airports (what notebook 03 uses) | The current design |
# MAGIC | 2 | UPS + FedEx, all airports | Does it help to learn from the same two airlines elsewhere? |
# MAGIC | 3 | All carriers at LAX | Does it help to learn from other airlines at the same airport? |
# MAGIC | 4 | UPS + FedEx at LAX only | The focused model |
# MAGIC | 5 | Same as 4, but only the route's own clues | Fully local: drops clues built from carrier-wide or airport-wide totals |
# MAGIC
# MAGIC Pools 2-4 still use a few clues built from wider totals (`carrier_wt_lag1`, `carrier_yoy_growth`,
# MAGIC `origin_out_wt_lag1`, `dest_in_wt_lag1`). Pool 5 removes them, so it is the truly "LAX only" version.
# MAGIC
# MAGIC **Fair tuning:** every pool tries the same 6 settings (depth 6/8/10 x min rows per leaf 10/50) and picks the one
# MAGIC with the lowest **2024** WAPE on the UPS+FedEx LAX rows. The pool never sees 2025 while picking.
# MAGIC National tuning uses a 30% sample of its training rows (too slow otherwise); the final fit uses 100%.
# MAGIC
# MAGIC **Seeds:** each pool's final model is fit with 3 seeds (42, 1, 2). Random Forest moves a little from seed to seed.
# MAGIC
# MAGIC **Decision rule (set before running):** on 2025, a pool "wins" only if its worst seed beats the other pool's best
# MAGIC seed. If the seed ranges overlap, call it a tie. Also report whether each pool beats "same as last month".
# MAGIC
# MAGIC **Honest framing:** 2025 has already been looked at in earlier notebooks, so this is an exploratory comparison,
# MAGIC not a fresh untouched test. Small slices: UPS-LAX is roughly 7 routes, FedEx-LAX roughly 19.
# MAGIC
# MAGIC **Output tables:** `t100_broad_vs_local_tuning`, `t100_broad_vs_local_preds`, `t100_broad_vs_local`.

# COMMAND ----------

import time
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor

TUNE_SEED = 42
FINAL_SEEDS = [42, 1, 2]
NATIONAL_TUNE_FRACTION = 0.3
GRID = [(d, m) for d in [6, 8, 10] for m in [10, 50]]   # (maxDepth, minInstancesPerNode)

# Same clue list as notebooks 03 / 03c.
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
WIDE_CLUES = ["carrier_wt_lag1", "carrier_yoy_growth", "origin_out_wt_lag1", "dest_in_wt_lag1"]
OWN_CLUES = [c for c in MAIN_CLUES if c not in WIDE_CLUES]
CAT_G = ["carrier_g", "origin_g", "dest_g", "main_aircraft_type_g"]
KEY = ["carrier", "origin", "dest", "label_month"]

data = spark.table("t100_model_prepped")
CAP = 2.0 * data.filter("split = 'train'").agg(F.max("label")).first()[0]   # same safety rail as notebook 03

lax_any = (F.col("origin") == "LAX") | (F.col("dest") == "LAX")
ups_fx = F.col("carrier").isin("5X", "FX")
lax_ups_fx = F.col("is_ups_lax") | F.col("is_fedex_lax")

POOLS = [
    ("1 national",               F.lit(True), MAIN_CLUES),
    ("2 UPS+FedEx all airports", ups_fx,      MAIN_CLUES),
    ("3 all carriers at LAX",    lax_any,     MAIN_CLUES),
    ("4 UPS+FedEx at LAX",       lax_ups_fx,  MAIN_CLUES),
    ("5 UPS+FedEx at LAX, own clues", lax_ups_fx, OWN_CLUES),
]

PERIOD = {"validate": "2024 (used to pick settings)", "test": "2025", "demo_2026": "2026 Jan-Jun"}
train_all = data.filter("split = 'train'")
eval_rows = (data.filter(lax_ups_fx & F.col("split").isin(*PERIOD.keys()))
             .withColumn("period", F.create_map(*[F.lit(x) for kv in PERIOD.items() for x in kv])[F.col("split")])
             .withColumn("slc", F.when(F.col("is_ups_lax"), "UPS-LAX").otherwise("FedEx-LAX")))
# Serverless can't .cache(), so save the scoring rows as a small table and read it back (same trick as 03c).
eval_rows.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_broad_vs_local_eval")
eval_rows = spark.table("t100_broad_vs_local_eval")
validate_eval = eval_rows.filter("split = 'validate'")

print("Scoring rows (identical for every pool):")
eval_rows.groupBy("period", "slc").agg(F.count("*").alias("rows"),
                                       F.countDistinct("origin", "dest", "carrier").alias("routes")) \
         .orderBy("period", "slc").show(truncate=False)

nulls = eval_rows.select([F.sum(F.col(c).isNull().cast("int")).alias(c)
                          for c in ["label", "wt_lag1", "wt_lag12", "wt_avg12"]]).first().asDict()
print("Blank values in scoring rows (should all be 0):", nulls)

print("\nTraining rows per pool (2003-2023):")
for name, cond, _ in POOLS:
    print(f"  {name:32s} {train_all.filter(cond).count():>10,}")

# COMMAND ----------

def rf_pipeline(clues, depth, min_inst, seed):
    """Same Random Forest setup as notebook 03 (predicts the change from last month), with depth and min rows set."""
    idx = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in CAT_G]
    asm = VectorAssembler(inputCols=clues + [c + "_idx" for c in CAT_G], outputCol="features")
    rf = RandomForestRegressor(featuresCol="features", labelCol="change", numTrees=30, subsamplingRate=0.7,
                               featureSubsetStrategy="onethird", maxBins=64, minInstancesPerNode=min_inst,
                               seed=seed, maxDepth=depth)
    return Pipeline(stages=idx + [asm, rf])

def to_pounds(pred_df):
    """Last month + predicted change, kept between 0 and the safety cap (same rails as notebook 03)."""
    return pred_df.withColumn("pred_lbs", F.least(F.greatest(F.col("wt_lag1") + F.col("prediction"),
                                                             F.lit(0.0)), F.lit(CAP)))

def wape(df):
    r = df.agg(F.sum(F.abs(F.col("pred_lbs") - F.col("label"))).alias("sae"),
               F.sum(F.abs("label")).alias("y")).first()
    return r["sae"] / r["y"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Tune each pool on 2024 (UPS+FedEx LAX rows only)
# MAGIC Rough time: national ~3-6 min, the others under a minute each.

# COMMAND ----------

tuning, best = [], {}
for name, cond, clues in POOLS:
    pool = train_all.filter(cond)
    if name.startswith("1"):
        pool = pool.sample(fraction=NATIONAL_TUNE_FRACTION, seed=TUNE_SEED)
    for depth, min_inst in GRID:
        t0 = time.time()
        try:
            m = rf_pipeline(clues, depth, min_inst, TUNE_SEED).fit(pool)
            score = wape(to_pounds(m.transform(validate_eval)))
        except Exception as e:
            print(f"{name} depth {depth} min {min_inst} FAILED: {str(e)[:150]}")
            score = None
        secs = round(time.time() - t0, 1)
        tuning.append((name, depth, min_inst, score, secs))
        print(f"{name:32s} depth {depth:2d} min {min_inst:2d}  2024 WAPE "
              f"{'failed' if score is None else f'{score:.4f}'}  ({secs}s)")
        if score is not None and (name not in best or score < best[name][2]):
            best[name] = (depth, min_inst, score)

spark.createDataFrame(tuning, "pool string, depth int, min_rows int, wape_2024 double, seconds double") \
     .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_broad_vs_local_tuning")
print("\nPicked settings:", {k: f"depth {v[0]}, min {v[1]}" for k, v in best.items()})

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Final fit on all 2003-2023 rows of each pool, 3 seeds, score 2024 / 2025 / 2026
# MAGIC Rough time: national ~4-6 min (3 full fits), the others a minute or two in total.

# COMMAND ----------

score_cols = KEY + ["label", "wt_lag1", "wt_lag12", "wt_avg12", "period", "slc"]
first, fit_times = True, {}
for name, cond, clues in POOLS:
    if name not in best:
        print(f"{name}: every setting failed, skipped")
        continue
    depth, min_inst, _ = best[name]
    pool = train_all.filter(cond)
    for seed in FINAL_SEEDS:
        t0 = time.time()
        m = rf_pipeline(clues, depth, min_inst, seed).fit(pool)
        fit_times[(name, seed)] = round(time.time() - t0, 1)
        out = (to_pounds(m.transform(eval_rows))
               .select(*KEY, F.lit(name).alias("config"), F.lit(seed).alias("seed"), "pred_lbs"))
        w = out.write.mode("overwrite").option("overwriteSchema", "true") if first else out.write.mode("append")
        w.saveAsTable("t100_broad_vs_local_preds")
        first = False
        print(f"{name:32s} seed {seed:2d}: fit in {fit_times[(name, seed)]}s")

# Simple baselines on the exact same rows (seed 0 = no randomness).
for bname, col in [("baseline: same as last month", "wt_lag1"),
                   ("baseline: same month last year", "wt_lag12"),
                   ("baseline: 12-month average", "wt_avg12")]:
    (eval_rows.select(*KEY, F.lit(bname).alias("config"), F.lit(0).alias("seed"),
                      F.col(col).cast("double").alias("pred_lbs"))
     .write.mode("append").saveAsTable("t100_broad_vs_local_preds"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Scores
# MAGIC WAPE = total pounds missed / total actual pounds (lower is better). "vs last month" = how much less error than
# MAGIC "same as last month" on the same rows (positive = better). Each pool shows its average over 3 seeds and the
# MAGIC range (best to worst seed).

# COMMAND ----------

preds = spark.table("t100_broad_vs_local_preds")
j = preds.join(eval_rows.select(*KEY, "label", "period", "slc"), KEY)
check = j.groupBy("config", "seed", "period").count().groupBy("period").agg(
    F.min("count").alias("min_rows"), F.max("count").alias("max_rows"))
check.show(truncate=False)   # min_rows must equal max_rows: every pool scored the exact same rows

both = j.withColumn("slc", F.lit("UPS+FedEx LAX"))
s = (j.unionByName(both)
     .withColumn("ae", F.abs(F.col("pred_lbs") - F.col("label")))
     .withColumn("se", (F.col("pred_lbs") - F.col("label")) ** 2))
per_seed = (s.groupBy("config", "seed", "period", "slc")
            .agg(F.count("*").alias("rows"), F.sum("ae").alias("sae"), F.sum(F.abs("label")).alias("y"),
                 F.avg("se").alias("mse"))
            .withColumn("wape", F.col("sae") / F.col("y"))
            .withColumn("rmse_k", F.sqrt("mse") / 1e3))
lm = (per_seed.filter(F.col("config") == "baseline: same as last month")
      .select("period", "slc", F.col("wape").alias("lm_wape")))
summary = (per_seed.groupBy("config", "period", "slc")
           .agg(F.first("rows").alias("rows"),
                F.avg("wape").alias("wape_avg"), F.min("wape").alias("wape_best_seed"),
                F.max("wape").alias("wape_worst_seed"), F.avg("rmse_k").alias("rmse_k_avg"))
           .join(lm, ["period", "slc"])
           .withColumn("vs_last_month_pct", (1 - F.col("wape_avg") / F.col("lm_wape")) * 100))
summary.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_broad_vs_local")

# COMMAND ----------

res = spark.table("t100_broad_vs_local")
for period in ["2025", "2026 Jan-Jun", "2024 (used to pick settings)"]:
    print(f"\n===== {period} =====")
    (res.filter(F.col("period") == period)
     .groupBy("config").pivot("slc", ["UPS+FedEx LAX", "UPS-LAX", "FedEx-LAX"])
     .agg(F.first(F.concat(F.format_number(F.col("wape_avg"), 4), F.lit("  ["),
                           F.format_number(F.col("wape_best_seed"), 4), F.lit("-"),
                           F.format_number(F.col("wape_worst_seed"), 4), F.lit("]  "),
                           F.format_number(F.col("vs_last_month_pct"), 1), F.lit("%"))))
     .orderBy("config").show(truncate=False))
# Read each cell as: average WAPE  [best seed - worst seed]  % less error than "same as last month".

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - The verdict, using the rule set before running

# COMMAND ----------

t = {r["config"]: r for r in res.filter((F.col("period") == "2025") & (F.col("slc") == "UPS+FedEx LAX")).collect()}
nat = t.get("1 national")
for name, _, _ in POOLS[1:]:
    loc = t.get(name)
    if nat is None or loc is None:
        continue
    if nat["wape_worst_seed"] < loc["wape_best_seed"]:
        verdict = "NATIONAL wins (every seed better)"
    elif loc["wape_worst_seed"] < nat["wape_best_seed"]:
        verdict = f"{name.upper()} wins (every seed better)"
    else:
        verdict = "TIE (seed ranges overlap)"
    gap = (1 - nat["wape_avg"] / loc["wape_avg"]) * 100
    print(f"national vs {name:32s}: {verdict:40s} national avg error is {gap:+.1f}% vs this pool")
print("\nPositive % = national had less error. Check the UPS-LAX and FedEx-LAX columns above too: "
      "the two carriers can disagree.")
print("Fit times (s):", {f"{k[0]} s{k[1]}": v for k, v in fit_times.items()})
