# Databricks notebook source
# MAGIC %md
# MAGIC # 03f - Seasonal baseline: does Random Forest beat "last month, adjusted for the season"?
# MAGIC
# MAGIC **Why (Nov 14, 2026):** RF's 2025 edge over "same as last month" came mostly from January and December
# MAGIC (notebook 08), and permutation importance (03e Step 7) says RF leans on month-of-year and same-month-last-year.
# MAGIC So the fair question is: does a free seasonal rule do as well? If yes, RF's win is mostly seasonality,
# MAGIC and you don't need ML to get it.
# MAGIC
# MAGIC **Nothing is trained here.** Reads tables 03e already saved: `t100_lax_rows`, `t100_route_month`,
# MAGIC `t100_lax_predictions`, `t100_model_prepped`. Run time: a few minutes.
# MAGIC
# MAGIC ## The new guesses
# MAGIC Each row = what we knew at the end of month M; the answer is month M+1.
# MAGIC
# MAGIC | Name | Guess for next month | Plain meaning |
# MAGIC |---|---|---|
# MAGIC | `seasonal_ratio` (**main**) | last month x (same month last year / the month before that, last year) | "Last year, Dec -> Jan dropped 20%, so this Jan = this Dec x 0.8" |
# MAGIC | `seasonal_add` (check) | last month + (same month last year - the month before that, last year) | Same idea in pounds instead of % |
# MAGIC | `seasonal_ratio_nocap` (check) | the main one without the ratio limits | Shows what the limits do |
# MAGIC
# MAGIC In column names (row for UPS LAX -> SDF, Dec 2024, forecasting Jan 2025):
# MAGIC - `wt_lag1` = Dec 2024 (last month)
# MAGIC - `wt_lag12` = Jan 2024 (same month last year)
# MAGIC - `wt_lag13` = Dec 2023 (built here; one month before that)
# MAGIC - seasonal_ratio = Dec 2024 x (Jan 2024 / Dec 2023)
# MAGIC
# MAGIC ## Rules fixed BEFORE running (don't change them after seeing results)
# MAGIC 1. The ratio is limited to **0.5 - 2.0**. Without a limit, a tiny route (1,000 lbs a year ago) can produce
# MAGIC    a 100x jump and one row wrecks the score. That would make the baseline lose unfairly.
# MAGIC 2. If the month before last year's month had **0** pounds (route didn't fly), the guess falls back to last month.
# MAGIC 3. Every guess is kept between 0 and the same cap the models use (263,327,936 lbs).
# MAGIC 4. **Verdict rule** (main guess vs RF, same rows, WAPE):
# MAGIC    - below RF's best seed -> "seasonal rule beats RF"
# MAGIC    - inside RF's best-worst seed range -> "tie"
# MAGIC    - above RF's worst seed -> "RF beats the seasonal rule"
# MAGIC
# MAGIC **Honest framing:** this baseline was added after seeing 2025 results. It's a baseline, not a tuned model,
# MAGIC and its rules are fixed above, but say "added after review" in the paper.

# COMMAND ----------

from pyspark.sql import functions as F

KEY = ["carrier", "origin", "dest"]
RATIO_MIN, RATIO_MAX = 0.5, 2.0          # fixed before running
PERIOD = {"validate": "2024", "test": "2025", "demo_2026": "2026 Jan-Jun"}
EXPECTED_ROWS = {"validate": 323, "test": 354, "demo_2026": 150}
COMPARE = ["Random Forest", "Linear Regression", "last_month", "avg_12_months", "same_month_last_year"]
NEW = ["seasonal_ratio", "seasonal_add", "seasonal_ratio_nocap"]
COLS = ["carrier", "origin", "dest", "route", "label_month", "split", "is_ups_lax", "is_fedex_lax",
        "label", "wt_lag1", "model", "seed", "pred"]

for t in ["t100_lax_rows", "t100_route_month", "t100_lax_predictions", "t100_model_prepped"]:
    assert spark.catalog.tableExists(t), f"missing table {t} - run notebooks 01-03 and 03e first"
print("all input tables found")

CAP = 2.0 * spark.table("t100_model_prepped").filter("split = 'train'").agg(F.max("label")).first()[0]
print(f"cap: {CAP:,.0f} lbs (03e used 263,327,936)")
assert abs(CAP - 263327936) < 1, "cap changed - the prepped table is different from 03e's run, stop and look"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Build `wt_lag13` and check the lookup is lined up right
# MAGIC Same lookup is used to rebuild `wt_lag1` and `wt_lag12`. If those don't match the saved columns exactly,
# MAGIC the month math is off and the notebook stops.

# COMMAND ----------

lax = spark.table("t100_lax_rows").filter(F.col("split").isin(*PERIOD))
rmw = spark.table("t100_route_month").select(*KEY, F.col("month_start").alias("_m"),
                                             F.col("weight_lbs").cast("double").alias("_w"))


def weight_at(df, months_from_label, name):
    """Route's weight N months before the label month. No row that month = 0 (same rule as notebook 02)."""
    return (df.withColumn("_m", F.add_months("label_month", months_from_label))
              .join(rmw, KEY + ["_m"], "left")
              .withColumn(name, F.coalesce(F.col("_w"), F.lit(0.0)))
              .drop("_m", "_w"))


rows = weight_at(weight_at(weight_at(lax, -1, "chk_lag1"), -12, "chk_lag12"), -13, "wt_lag13")
rows.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_seasonal_rows")
rows = spark.table("t100_lax_seasonal_rows")

counts = {r["split"]: r["n"] for r in rows.groupBy("split").agg(F.count("*").alias("n")).collect()}
bad1 = rows.filter(F.abs(F.col("chk_lag1") - F.col("wt_lag1")) > 0.5).count()
bad12 = rows.filter(F.abs(F.col("chk_lag12") - F.col("wt_lag12")) > 0.5).count()
print("rows per split:", counts, "(must be", EXPECTED_ROWS, ")")
print("wt_lag1 mismatches (must be 0):", bad1, "| wt_lag12 mismatches (must be 0):", bad12)
assert counts == EXPECTED_ROWS, "row counts changed - stop and look"
assert bad1 == 0 and bad12 == 0, "month lookup is off - stop and look"
print("LOOKUP CHECKS PASSED")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Make the seasonal guesses

# COMMAND ----------


def clip(c):
    return F.least(F.greatest(c, F.lit(0.0)), F.lit(CAP))


has_base = F.col("wt_lag13") > 0
ratio = F.col("wt_lag12") / F.col("wt_lag13")
lag1 = F.col("wt_lag1")

rows = (rows
        .withColumn("seasonal_ratio", clip(F.when(has_base, lag1 * F.least(F.greatest(ratio, F.lit(RATIO_MIN)),
                                                                              F.lit(RATIO_MAX))).otherwise(lag1)))
        .withColumn("seasonal_add", clip(F.when(has_base, lag1 + F.col("wt_lag12") - F.col("wt_lag13")).otherwise(lag1)))
        .withColumn("seasonal_ratio_nocap", clip(F.when(has_base, lag1 * ratio).otherwise(lag1))))

(rows.groupBy("split")
 .agg(F.count("*").alias("rows"),
      F.sum((~has_base).cast("int")).alias("fell_back_to_last_month"),
      F.sum((has_base & ((ratio < RATIO_MIN) | (ratio > RATIO_MAX))).cast("int")).alias("ratio_hit_limit"))
 .orderBy("split").show())

new_preds = None
for name in NEW:
    p = rows.select(*[c for c in COLS if c not in ("model", "seed", "pred")],
                    F.lit(name).alias("model"), F.lit(0).alias("seed"), F.col(name).alias("pred"))
    new_preds = p if new_preds is None else new_preds.unionByName(p)

old_preds = (spark.table("t100_lax_predictions").filter(F.col("model").isin(*COMPARE))
             .select(*COLS))
allp = old_preds.unionByName(new_preds)

# Same rows check: every model must score the same 827 route-months.
per = sorted({r["n"] for r in allp.groupBy("model", "seed").agg(F.count("*").alias("n")).collect()})
print("rows per model+seed:", per, "(must be one number: 827)")
assert per == [827], "models don't cover the same rows - stop and look"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Score everything the same way as 03e
# MAGIC RF is scored per seed, then the seed scores are averaged (same as 03e). Best/worst seed shown too.

# COMMAND ----------


def add_slices(df):
    return (df.withColumn("slice", F.lit("UPS+FedEx LAX"))
            .unionByName(df.filter("is_ups_lax").withColumn("slice", F.lit("UPS-LAX")))
            .unionByName(df.filter("is_fedex_lax").withColumn("slice", F.lit("FedEx-LAX"))))


e = F.col("pred") - F.col("label")
per_seed = (add_slices(allp).groupBy("split", "slice", "model", "seed")
            .agg(F.count("*").alias("rows"),
                 (F.sum(F.abs(e)) / F.sum(F.abs("label"))).alias("wape"),
                 (F.sqrt(F.avg(e * e)) / 1e3).alias("rmse_k")))
scores = (per_seed.groupBy("split", "slice", "model")
          .agg(F.first("rows").alias("rows"), F.count("*").alias("seeds"),
               F.avg("wape").alias("wape"), F.min("wape").alias("wape_best"), F.max("wape").alias("wape_worst"),
               F.avg("rmse_k").alias("rmse_k")))
scores.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_seasonal_scores")
sc = spark.table("t100_lax_seasonal_scores")

# Self-checks against 03e's printed numbers.
lm = sc.filter("split = 'test' AND slice = 'UPS+FedEx LAX' AND model = 'last_month'").first()["wape"]
rf = sc.filter("split = 'test' AND slice = 'UPS+FedEx LAX' AND model = 'Random Forest'").first()["wape"]
print(f"2025 last month WAPE {lm:.4f} (03e: 0.1128) | 2025 RF WAPE {rf:.4f} (03e: 0.1038)")
assert abs(lm - 0.1128) < 0.0005, "last-month baseline changed - stop and look"
assert abs(rf - 0.1038) < 0.0005, "RF predictions changed since 03e - stop and look"
print("SELF-CHECKS PASSED")

for split in ["test", "demo_2026", "validate"]:
    for sl in ["UPS+FedEx LAX", "UPS-LAX", "FedEx-LAX"]:
        print(f"\n=== {PERIOD[split]} | {sl} ===")
        (sc.filter((F.col("split") == split) & (F.col("slice") == sl)).orderBy("wape")
         .select("model", "rows", "seeds", F.round("wape", 4).alias("WAPE"),
                 F.round("wape_best", 4).alias("best_seed"), F.round("wape_worst", 4).alias("worst_seed"),
                 F.round("rmse_k", 1).alias("RMSE_k_lbs"))
         .show(truncate=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Verdict (rule fixed at the top: main seasonal guess vs RF's seed range)

# COMMAND ----------

print(f"{'period':13s} {'slice':14s} {'seasonal':>9s} {'RF avg':>8s} {'RF range':>17s}  verdict")
for split in ["test", "demo_2026"]:
    for sl in ["UPS+FedEx LAX", "UPS-LAX", "FedEx-LAX"]:
        s = sc.filter((F.col("split") == split) & (F.col("slice") == sl) & (F.col("model") == "seasonal_ratio")).first()
        r = sc.filter((F.col("split") == split) & (F.col("slice") == sl) & (F.col("model") == "Random Forest")).first()
        if s["wape"] < r["wape_best"]:
            v = "seasonal rule BEATS RF"
        elif s["wape"] <= r["wape_worst"]:
            v = "TIE (inside RF's seed range)"
        else:
            v = "RF beats seasonal rule"
        print(f"{PERIOD[split]:13s} {sl:14s} {s['wape']:9.4f} {r['wape']:8.4f} "
              f"[{r['wape_best']:.4f}-{r['wape_worst']:.4f}]  {v}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 - UPS LAX -> SDF month by month (2025): did the seasonal rule catch January and December?
# MAGIC Miss = |guess - actual|, millions of lbs. RF miss = average of the 3 seeds' misses.

# COMMAND ----------

sdf = allp.filter((F.col("carrier") == "5X") & (F.col("route") == "LAX-SDF") & (F.col("split") == "test")
                  & F.col("model").isin("last_month", "seasonal_ratio", "Random Forest"))
(sdf.groupBy("label_month", "model").agg(F.avg(F.abs(F.col("pred") - F.col("label"))).alias("miss"),
                                         F.first("label").alias("actual"))
 .groupBy("label_month").pivot("model", ["last_month", "seasonal_ratio", "Random Forest"])
 .agg(F.round(F.first("miss") / 1e6, 2))
 .orderBy("label_month").show(12, truncate=False))

(sdf.groupBy("model", "seed")
 .agg((F.sum(F.abs(F.col("pred") - F.col("label"))) / F.sum("label")).alias("w"))
 .groupBy("model").agg(F.round(F.avg("w") * 100, 2).alias("SDF_2025_WAPE_pct"))
 .orderBy("SDF_2025_WAPE_pct").show(truncate=False))
print("For reference (notebook 08): SDF 2025 last month 10.18%, RF 7.83%")
print("\nPaste everything this notebook printed back into the chat.")
