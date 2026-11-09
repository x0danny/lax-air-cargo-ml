# Databricks notebook source
# MAGIC %md
# MAGIC # 08 - UPS LAX -> SDF, month by month (LAX-only models)
# MAGIC
# MAGIC **What this is:** a close look at one route using predictions that already exist. **No training.**
# MAGIC It only reads `t100_lax_predictions` (saved by notebook 03e) and `t100_route_month` (saved by notebook 02).
# MAGIC
# MAGIC **What is being forecast (same definition everywhere in this notebook):**
# MAGIC next month's **cargo weight = freight + mail, in pounds**, for **UPS (5X), LAX -> SDF direction only**,
# MAGIC all-cargo service classes G/P. "Actual", every model and every baseline use this same number.
# MAGIC
# MAGIC **Which months mean what:**
# MAGIC | Split | Months | Role |
# MAGIC |---|---|---|
# MAGIC | validate | 2024 | Used to pick model settings, so these scores are flattering |
# MAGIC | test | 2025 | Backtest (we have looked at it before, so "exploratory", not untouched) |
# MAGIC | demo_2026 | Jan-Jun 2026 | Later months, same trained models |
# MAGIC
# MAGIC Models were trained on Oct 2003 - Dec 2023 UPS + FedEx LAX route-months only. Random Forest and GBT were fit with
# MAGIC 3 seeds (42, 1, 2).
# MAGIC
# MAGIC **How seeds are handled (same rule as 03e and 06):** scores are computed **for each seed separately, then
# MAGIC averaged**, with the best-worst range shown. Predictions are NOT averaged across seeds before scoring (that would
# MAGIC be a 3-model ensemble, a different model). The month table and chart show the 3-seed average prediction only
# MAGIC as a picture (the chart also draws each run faintly). `RF_seed_wins` counts how many of the 3 runs beat
# MAGIC "same as last month" that month. SDF's numbers will differ from the all-LAX table (different routes); what
# MAGIC matches is the scoring method.
# MAGIC
# MAGIC **Limits to keep in mind:** monthly totals only (no single flights, shifts or cans). The test assumes last
# MAGIC month's numbers were already available, which is not true in real life (BTS publishes months later).

# COMMAND ----------

from pyspark.sql import functions as F

CARRIER, ORIGIN, DEST = "5X", "LAX", "SDF"     # change these to look at another route, e.g. "FX", "LAX", "MEM"
OUT_DIR = "/Volumes/workspace/default/t100_raw/figures/"   # where the CSV and chart get saved
dbutils.fs.mkdirs(OUT_DIR)   # creates the folder if it is missing (does nothing if it exists)
M = 1e6
PERIOD = {"validate": "2024 (picks settings)", "test": "2025 (test)", "demo_2026": "2026 Jan-Jun"}
BASELINES = ["last_month", "avg_12_months", "same_month_last_year"]
MODELS = ["Random Forest", "Linear Regression", "Generalized Linear Regression", "Decision Tree", "Gradient-Boosted Trees"]

for t in ["t100_lax_predictions", "t100_route_month"]:
    assert spark.catalog.tableExists(t), f"missing table {t} - run notebooks 02 and 03e first"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - What was actually saved for this route? (check before reading anything else)

# COMMAND ----------

P = (spark.table("t100_lax_predictions")
     .filter((F.col("carrier") == CARRIER) & (F.col("origin") == ORIGIN) & (F.col("dest") == DEST)))
assert P.count() > 0, f"no saved predictions for {CARRIER} {ORIGIN}-{DEST}"

print("Months saved per split:")
(P.groupBy("split").agg(F.countDistinct("label_month").alias("months"),
                        F.min("label_month").alias("first"), F.max("label_month").alias("last"))
 .orderBy("first").show(truncate=False))

print("Rows per model (RF/GBT should have 3 seeds; baselines 0 or 1):")
P.groupBy("model").agg(F.countDistinct("seed").alias("seeds"), F.count("*").alias("rows")).orderBy("model").show(truncate=False)

# Every model must have the SAME actual value for a given month. If not, something is mixed up: stop.
n_labels = P.groupBy("label_month").agg(F.countDistinct("label").alias("n")).filter("n > 1").count()
print("months where models disagree on the actual value (must be 0):", n_labels)
assert n_labels == 0, "actual values differ between models for the same month - stop and look"

# One row per model + seed + month. Duplicates would double-count months in the totals below.
n_dup = P.groupBy("model", "seed", "label_month").count().filter("count > 1").count()
print("duplicate model/seed/month rows (must be 0):", n_dup)
assert n_dup == 0, "duplicate prediction rows - stop and look"

# Every seed of a model must cover exactly the same months, or per-seed scores aren't comparable.
seed_months = (P.filter(F.col("seed").isNotNull())
               .groupBy("model", "seed").agg(F.sort_array(F.collect_set("label_month")).alias("ms")))
n_cover = seed_months.groupBy("model").agg(F.countDistinct("ms").alias("n")).filter("n > 1")
print("models whose seeds cover different months (must be none):")
n_cover.show(truncate=False)
assert n_cover.count() == 0, "seeds of the same model cover different months - stop and look"
all_months = P.select("label_month").distinct().count()
short = P.groupBy("model").agg(F.countDistinct("label_month").alias("m")).filter(F.col("m") != all_months)
print(f"models missing some of the {all_months} months (must be none):")
short.show(truncate=False)
assert short.count() == 0, "a model is missing months - stop and look"

# Baselines must be saved once per month (not once per seed), or the joins below multiply rows.
n_bad_base = (P.filter(F.col("model").isin(BASELINES)).groupBy("model", "label_month").count()
              .filter("count > 1").count())
assert n_bad_base == 0, "a baseline has more than one row per month - stop and look"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - The month-by-month table
# MAGIC `miss` = prediction minus actual (positive = predicted too high). RF columns use the 3-seed average for display.
# MAGIC `RF_seed_wins` = how many of the 3 RF runs (seeds) missed by less than "same as last month" that month.
# MAGIC `majority_RF_beat_last_month` = "yes" if 2 or 3 of the 3 runs did. This counts WINS, not SIZE: RF can win
# MAGIC several months narrowly and still lose the period overall on one big miss. Step 3 has the size.

# COMMAND ----------

per_model = (P.groupBy("label_month", "split", "label", "model")
             .agg(F.avg("pred").alias("pred"), F.min("pred").alias("pred_lo"), F.max("pred").alias("pred_hi")))

wide = (per_model.groupBy("label_month", "split", "label")
        .pivot("model", BASELINES + MODELS).agg(F.first("pred")))
rf_range = (per_model.filter(F.col("model") == "Random Forest")
            .select("label_month", F.col("pred_lo").alias("rf_lo"), F.col("pred_hi").alias("rf_hi")))

# Per-seed head-to-head vs "same as last month"
lm_pred = P.filter(F.col("model") == "last_month").select("label_month", F.col("pred").alias("_lm"))
rf_wins = (P.filter(F.col("model") == "Random Forest").join(lm_pred, "label_month")
           .groupBy("label_month")
           .agg(F.sum((F.abs(F.col("pred") - F.col("label")) < F.abs(F.col("_lm") - F.col("label"))).cast("int"))
                 .alias("rf_seed_wins"),
                F.countDistinct("seed").alias("rf_seeds")))

flights = (spark.table("t100_route_month")
           .filter((F.col("carrier") == CARRIER) & (F.col("origin") == ORIGIN) & (F.col("dest") == DEST))
           .select(F.col("month_start").alias("label_month"), F.col("departures").alias("flights")))

walk = (wide.join(rf_range, "label_month", "left").join(rf_wins, "label_month", "left")
        .join(flights, "label_month", "left")
        .withColumn("rf_miss", F.col("Random Forest") - F.col("label"))
        .withColumn("lm_miss", F.col("last_month") - F.col("label"))
        .withColumn("avg12_miss", F.col("avg_12_months") - F.col("label"))
        .withColumn("closer", F.when(F.col("rf_seed_wins") * 2 > F.col("rf_seeds"), "yes").otherwise("no"))
        .orderBy("label_month"))

show_cols = [
    F.date_format("label_month", "yyyy-MM").alias("month"), "split",
    F.col("flights"),
    F.round(F.col("label") / M, 3).alias("actual_M"),
    F.round(F.col("last_month") / M, 3).alias("last_mo_M"),
    F.round(F.col("Random Forest") / M, 3).alias("RF_M"),
    F.round(F.col("avg_12_months") / M, 3).alias("avg12_M"),
    F.round(F.col("lm_miss") / M, 3).alias("last_mo_miss"),
    F.round(F.col("rf_miss") / M, 3).alias("RF_miss"),
    F.round(F.col("avg12_miss") / M, 3).alias("avg12_miss"),
    F.round((F.col("rf_hi") - F.col("rf_lo")) / M, 3).alias("RF_seed_range"),
    F.concat_ws("/", F.col("rf_seed_wins").cast("string"), F.col("rf_seeds").cast("string")).alias("RF_seed_wins"),
    F.col("closer").alias("majority_RF_beat_last_month"),
]
walk.select(*show_cols).show(100, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Totals per period for this route
# MAGIC Total miss = sum of |prediction - actual| over the months, in millions of lbs. Route WAPE = total miss / total actual.
# MAGIC RF and GBT: scored **per seed, then averaged**; `WAPE_lo`-`WAPE_hi` is the best-worst seed (same rule as 03e).
# MAGIC This is ONE route (12 or 6 months per period), so treat it as an example, not proof.

# COMMAND ----------

per_seed = (P.groupBy("split", "model", "seed")
            .agg(F.count("*").alias("months"),
                 F.sum(F.abs(F.col("pred") - F.col("label"))).alias("miss"),
                 F.sum("label").alias("actual"))
            .withColumn("route_WAPE", F.col("miss") / F.col("actual")))
per_period = (per_seed.groupBy("split", "model")
              .agg(F.max("months").alias("months"), F.avg("miss").alias("miss"), F.max("actual").alias("actual"),
                   F.avg("route_WAPE").alias("route_WAPE"),
                   F.min("route_WAPE").alias("WAPE_lo"), F.max("route_WAPE").alias("WAPE_hi"),
                   F.count("*").alias("seeds_scored")))
lm = per_period.filter(F.col("model") == "last_month").select("split", F.col("route_WAPE").alias("_lm"))
per_period = (per_period.join(lm, "split")
              .withColumn("vs_last_month_pct", (F.col("_lm") - F.col("route_WAPE")) / F.col("_lm") * 100)
              .drop("_lm"))

order = F.when(F.col("model").isin(BASELINES), 0).otherwise(1)
for sp in ["validate", "test", "demo_2026"]:
    print(f"\n=== {CARRIER} {ORIGIN}-{DEST} | {PERIOD[sp]} ===")
    (per_period.filter(F.col("split") == sp).orderBy(order, "route_WAPE")
     .select("model", "months", "seeds_scored", F.round(F.col("miss") / M, 3).alias("total_miss_M"),
             F.round(F.col("actual") / M, 2).alias("total_actual_M"),
             F.round("route_WAPE", 4).alias("route_WAPE"),
             F.round("WAPE_lo", 4).alias("WAPE_lo"), F.round("WAPE_hi", 4).alias("WAPE_hi"),
             F.round("vs_last_month_pct", 1).alias("vs_last_month_pct"))
     .show(truncate=False))

print("Months where the majority of RF runs beat 'same as last month' (a count of wins, not their size):")
walk.groupBy("split").agg(F.sum((F.col("closer") == "yes").cast("int")).alias("majority_RF_beat"),
                          F.sum((F.col("closer") == "no").cast("int")).alias("majority_RF_did_not"),
                          F.count("*").alias("months")).orderBy("split").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3b - Does RF lag when the route moves? (evidence check, not proof)
# MAGIC Each month is grouped by what the ACTUAL did vs the month before: up more than 5%, down more than 5%, or flat.
# MAGIC `avg_RF_signed_miss` < 0 in "up" months means RF tended to predict too LOW when cargo rose (it lagged the climb).
# MAGIC **Compare it with the last-month columns next to it.** "Same as last month" ALWAYS guesses too low in up months
# MAGIC and too high in down months (that's how it works). So RF lagging too is not a special weakness. The question is
# MAGIC whether RF's miss is SMALLER or BIGGER than last month's in each group.
# MAGIC Uses each RF run's own miss, averaged. A few months per group, so this is a description, not proof of why the
# MAGIC route changed. It does not show the USPS contract caused anything.

# COMMAND ----------

act = walk.select("label_month", "label", F.col("last_month").alias("prev_actual"), "lm_miss")
moves = (act.withColumn("chg_pct", (F.col("label") - F.col("prev_actual")) / F.col("prev_actual") * 100)
         .withColumn("move", F.when(F.col("chg_pct") > 5, "up >5%")
                              .when(F.col("chg_pct") < -5, "down >5%").otherwise("flat (+/-5%)")))
rf_runs = (P.filter(F.col("model") == "Random Forest")
           .select("label_month", "split", "seed", (F.col("pred") - F.col("label")).alias("signed_miss")))
rf_by_move = (rf_runs.join(moves.select("label_month", "move"), "label_month")
              .groupBy("split", "move")
              .agg(F.countDistinct("label_month").alias("months"),
                   F.avg("signed_miss").alias("rf_signed"), F.avg(F.abs("signed_miss")).alias("rf_abs")))
lm_by_move = (moves.join(walk.select("label_month", "split"), "label_month")
              .groupBy("split", "move")
              .agg(F.avg("lm_miss").alias("lm_signed"), F.avg(F.abs("lm_miss")).alias("lm_abs")))
(rf_by_move.join(lm_by_move, ["split", "move"])
 .select("split", "move", "months",
         F.round(F.col("rf_signed") / M, 3).alias("RF_signed_miss_M"),
         F.round(F.col("lm_signed") / M, 3).alias("last_mo_signed_miss_M"),
         F.round(F.col("rf_abs") / M, 3).alias("RF_abs_miss_M"),
         F.round(F.col("lm_abs") / M, 3).alias("last_mo_abs_miss_M"),
         F.when(F.col("rf_abs") < F.col("lm_abs"), "RF smaller").otherwise("RF bigger").alias("RF_vs_last_month"))
 .orderBy("split", "move").show(truncate=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Save the table and a chart for the slides

# COMMAND ----------

import matplotlib.pyplot as plt
import datetime as _dt

pdf = walk.select("label_month", "split", "flights", "label", "last_month", "Random Forest", "avg_12_months",
                  "rf_lo", "rf_hi", "rf_seed_wins", "rf_seeds",
                  F.col("closer").alias("majority_RF_beat_last_month")).toPandas()
tag = f"{CARRIER}_{ORIGIN}_{DEST}".lower()
pdf.to_csv(f"{OUT_DIR}walkthrough_{tag}.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 5))
x = pdf["label_month"]
ax.plot(x, pdf["label"] / M, marker="o", linewidth=2.5, label="Actual (freight + mail)")
ax.plot(x, pdf["last_month"] / M, linestyle="--", label="Same as last month")
seeds_pdf = (P.filter(F.col("model") == "Random Forest").select("label_month", "seed", "pred")
             .toPandas().pivot(index="label_month", columns="seed", values="pred").reindex(x))
for i, s in enumerate(seeds_pdf.columns):
    ax.plot(x, seeds_pdf[s].values / M, color="green", alpha=0.25, linewidth=1,
            label="RF individual runs (3 seeds)" if i == 0 else None)
ax.plot(x, pdf["Random Forest"] / M, marker="s", color="green", label="Random Forest (3-run average, for display)")
ax.plot(x, pdf["avg_12_months"] / M, linestyle=":", color="purple", label="12-month average")
for d, txt in [(_dt.date(2025, 1, 1), "2025 test"), (_dt.date(2026, 1, 1), "2026")]:
    ax.axvline(d, color="gray", linewidth=1)
    ax.text(d, ax.get_ylim()[0], " " + txt, color="gray", va="bottom")
ax.text(pdf["label_month"].iloc[0], ax.get_ylim()[0], "2024 (picks settings)", color="gray", va="bottom")
ax.set_ylabel("Million lbs per month")
ax.set_title(f"UPS {ORIGIN} -> {DEST}: actual vs forecasts (models trained on LAX routes, 2003-2023)"
             if CARRIER == "5X" else f"{CARRIER} {ORIGIN} -> {DEST}: actual vs forecasts")
ax.legend(loc="upper left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}walkthrough_{tag}.png", dpi=150)
print("saved:", f"{OUT_DIR}walkthrough_{tag}.csv", "and .png")
