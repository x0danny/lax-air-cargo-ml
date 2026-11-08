# Databricks notebook source
# MAGIC %md
# MAGIC # 07 - Route activity: among UPS/FedEx LAX routes that flew this month, which will have no recorded G/P departures next month?
# MAGIC
# MAGIC **Why (Oct 23, 2026):** notebook 06 (E2-E4) found that 18-26% of forecast rows are months with **no recorded G/P
# MAGIC flights** (actual = 0 lbs), and that the 12-month average overpredicts least in those months. This notebook asks
# MAGIC whether a classifier can see those months coming, and only then whether that helps the weight forecast.
# MAGIC
# MAGIC **This is an extension, not a replacement.** Notebooks 01-06 and their results are unchanged.
# MAGIC
# MAGIC **Input:** `t100_lax_rows` (03e), `t100_route_month` (02), `t100_lax_predictions` (03e). No new data.
# MAGIC
# MAGIC ### The target
# MAGIC `inactive_next` = 1 if the route has **no recorded G/P departures** in the label month, else 0.
# MAGIC Defined by **departures**, not pounds (a flight can carry 0 recorded lbs). The rare class (1) is the one we care
# MAGIC about, so precision / recall below are for "no recorded flights".
# MAGIC
# MAGIC Wording: "no recorded G/P flights" is all the data shows. It is not a route closure, and not a reason.
# MAGIC
# MAGIC ### Important: what the rows are, so the question is narrow
# MAGIC Every row is a route that **had a G/P record** in the feature month (that is how notebook 02 builds rows). So the
# MAGIC question is: **"Among UPS/FedEx LAX routes that flew this month, which will have no recorded G/P departures next
# MAGIC month?"** It does NOT test whether an already-inactive route resumes service.
# MAGIC "Same as last month" for activity always says "flies next month" and never flags anything. It is kept as a
# MAGIC baseline, but the real simple guesses to beat are below. Both use **departures** (same as the target), counted
# MAGIC over **calendar months** (a month with no record counts as 0 departures), not the last N available rows:
# MAGIC
# MAGIC | Baseline | Rule | Ramp version |
# MAGIC |---|---|---|
# MAGIC | `always_active` | never predicts a stop (= same as last month) | "it flew last month, it'll fly again" |
# MAGIC | `quiet_last_year` | flag if 0 recorded G/P departures in the label month one year earlier | "it didn't run last December either" |
# MAGIC | `few_active_months` | flag if departures > 0 in fewer than K of the 12 calendar months ending with this month (K picked on 2024) | "this route comes and goes" |
# MAGIC
# MAGIC ### Rules set BEFORE running (so results can't be tuned to look good)
# MAGIC 1. Same time split as 03e: train label months 2003-2023, pick settings and thresholds on 2024, test 2025, demo 2026 H1.
# MAGIC 2. Settings chosen by 2024 **average precision** (area under the precision-recall curve) for class 1.
# MAGIC 3. Each model's yes/no threshold = the one with the best 2024 F1 for class 1. Then frozen for 2025 / 2026.
# MAGIC 4. RF and GBT are fit with 3 seeds and **scored per seed**, then averaged (same as 03e).
# MAGIC 5. **Comparison rule (fixed now):** the yardstick is **average precision** (threshold-free, so precision and recall
# MAGIC    can't be cherry-picked against each other). Model settings, thresholds and the strongest baseline are all chosen
# MAGIC    on 2024. In 2025 a classifier "beats" that baseline only if its **worst seed** has higher AP. That is a
# MAGIC    stability check, NOT statistical significance (about 60 positive months per year).
# MAGIC 6. Combination test (Step 5) is chosen on 2024 and reported on 2025 / 2026 whether it helps or not.
# MAGIC
# MAGIC **Key mistake to watch:** flagging "no recorded flights" when flights happened. Those pounds would be forecast as 0.
# MAGIC Step 4 reports them as `false_stop_M_lbs`.
# MAGIC
# MAGIC | Step | What | Rubric |
# MAGIC |---|---|---|
# MAGIC | 1 | Build the target, checks, base rates | Data engineering |
# MAGIC | 2 | Tune 5 Spark ML classifiers on 2024 | Spark ML, >= 4 algorithms |
# MAGIC | 3 | Final fit, scores on 2024 / 2025 / 2026, per seed | Train/test, metrics |
# MAGIC | 4 | Comparison with 3 baselines, confusion tables, false-stop pounds | Comparison tables |
# MAGIC | 5 | Does it help the weight forecast? (all months, WAPE) | Business link |
# MAGIC | 6 | What the best classifier leans on | Influential columns |
# MAGIC
# MAGIC **Run time:** about 10-20 minutes on Databricks Free Edition.

# COMMAND ----------

import time
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import (LogisticRegression, DecisionTreeClassifier, RandomForestClassifier,
                                       GBTClassifier, LinearSVC)
from pyspark.ml.functions import vector_to_array

SEED = 42
SEEDS = [42, 1, 2]
MAX_BINS = 64
M = 1e6

# Same clues as 03e (built from month M and earlier only).
MAIN_CLUES = [
    "wt_lag1", "wt_lag2", "wt_lag3", "wt_lag12", "wt_avg3", "wt_avg12", "wt_vs_avg12",
    "freight_lag1", "mail_lag1", "mail_avg12", "mail_share_lag1",
    "dep_lag1", "dep_avg12", "dep_months_12", "route_age_months",   # dep_months_12 replaces active_months_12 (rebuilt from departures, calendar months, Step 1)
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
PERIOD = {"validate": "2024 (picks settings)", "test": "2025", "demo_2026": "2026 Jan-Jun"}
SPLITS = list(PERIOD.keys())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Build the target and check it

# COMMAND ----------

for t in ["t100_lax_rows", "t100_route_month", "t100_lax_predictions"]:
    assert spark.catalog.tableExists(t), f"missing table {t} - run notebooks 02 and 03e first"

rm_dep = (spark.table("t100_route_month")
          .select("carrier", "origin", "dest", F.col("month_start").alias("label_month"),
                  F.col("departures").alias("next_departures")))
rows = (spark.table("t100_lax_rows")
        .join(rm_dep, KEY, "left")
        .withColumn("next_departures", F.coalesce(F.col("next_departures"), F.lit(0)))
        .withColumn("inactive_next", (F.col("next_departures") <= 0).cast("double"))
        .withColumn("y", F.col("inactive_next")))
# Calendar-aligned departure history for the baselines (departures, not pounds; missing month = 0 departures).
rm_all = (spark.table("t100_route_month")
          .select("carrier", "origin", "dest", F.col("month_start").alias("m"), F.col("departures").alias("d")))
hist = (rows.select("carrier", "origin", "dest", "label_month", "feature_month")
        .join(rm_all, ["carrier", "origin", "dest"], "left")
        .filter(F.col("m").between(F.add_months(F.col("feature_month"), -11), F.col("feature_month")))
        .groupBy("carrier", "origin", "dest", "label_month")
        .agg(F.countDistinct(F.when(F.col("d") > 0, F.col("m"))).alias("dep_months_12")))
ly = rm_all.select("carrier", "origin", "dest", F.add_months(F.col("m"), 12).alias("label_month"),
                   F.col("d").alias("dep_same_month_last_year"))
rows = (rows.join(hist, KEY, "left").join(ly, KEY, "left")
        .withColumn("dep_months_12", F.coalesce(F.col("dep_months_12"), F.lit(0)))
        .withColumn("dep_same_month_last_year", F.coalesce(F.col("dep_same_month_last_year"), F.lit(0))))
rows.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_activity_rows")
rows = spark.table("t100_lax_activity_rows")

# 1c. History checks. dep_months_12 is 0-12; the feature month itself should count (the route has a G/P record),
#     unless that record had 0 departures. Also shows how often pounds and departures disagree.
print("1c. dep_months_12 range:", rows.agg(F.min("dep_months_12"), F.max("dep_months_12")).first())
fm = rm_all.select("carrier", "origin", "dest", F.col("m").alias("feature_month"), F.col("d").alias("dep_feature_month"))
rows = rows.join(fm, ["carrier", "origin", "dest", "feature_month"], "left") \
           .withColumn("dep_feature_month", F.coalesce(F.col("dep_feature_month"), F.lit(0)))
n_zero_fm = rows.filter(F.col("dep_feature_month") <= 0).count()
print("    rows whose feature month has 0 recorded G/P departures (must be 0):", n_zero_fm)
assert n_zero_fm == 0, ("some rows did not fly in the feature month, so 'routes that flew this month' is not true "
                        "for every row - stop and paste this to Claude before going on")
print("    rows where last year's pounds = 0 but departures > 0 (why the baseline uses departures):",
      rows.filter((F.col("wt_lag12") <= 0) & (F.col("dep_same_month_last_year") > 0)).count())
assert rows.agg(F.max("dep_months_12")).first()[0] <= 12, "more than 12 months counted - stop and look"
assert rows.groupBy(*KEY).count().filter("count > 1").count() == 0, "duplicate rows after joins - stop and look"

# 1a. Target vs notebook 02's label type. Expected: every route_stopped row is inactive (1); continuing rows are
#     active (0) unless a G/P row existed with 0 departures (printed so it is seen, not hidden).
print("1a. target vs label_type (all splits):")
rows.groupBy("label_type").agg(F.count("*").alias("rows"), F.sum("y").alias("inactive_next"),
                               F.sum((F.col("label") == 0).cast("int")).alias("label_lbs_is_0")).show()
bad = rows.filter((F.col("label_type") == "route_stopped") & (F.col("y") == 0)).count()
assert bad == 0, "a route_stopped row has departures next month - stop and look"
print("1a passed: every route_stopped row has no recorded G/P departures next month")

# 1b. Rows and base rates per split. Must match notebook 06 E2: 2024 83 / 2025 62 / 2026 36 inactive.
base = (rows.groupBy("split")
        .agg(F.count("*").alias("rows"), F.sum("y").cast("int").alias("inactive"),
             F.round(F.avg("y") * 100, 1).alias("pct_inactive"),
             F.sum(F.col("is_ups_lax").cast("int")).alias("UPS_rows"),
             F.sum(F.when(F.col("is_ups_lax"), F.col("y"))).cast("int").alias("UPS_inactive"))
        .orderBy("split"))
base.show()
counts = {r["split"]: r["inactive"] for r in base.collect()}
# Reconcile, don't force: 06 counted label = 0 months; this target counts 0-departure months. They can differ
# legitimately (a G/P record with 0 departures). Show every difference by label_type.
E2 = {"validate": 83, "test": 62, "demo_2026": 36}
for sp, n06 in E2.items():
    print(f"{sp}: inactive by departures = {counts.get(sp)}, notebook 06 E2 (label = 0, no G/P record) = {n06}, "
          f"difference = {(counts.get(sp) or 0) - n06}")
(rows.filter(F.col("split").isin(*E2.keys()))
 .groupBy("split", "label_type").agg(F.sum("y").cast("int").alias("inactive_by_departures"),
                                      F.sum((F.col("label") == 0).cast("int")).alias("label_is_0"))
 .orderBy("split", "label_type").show())
if any((counts.get(sp) or 0) != n06 for sp, n06 in E2.items()):
    print("!! counts differ from notebook 06. The table above shows where (continuing rows with 0 departures?). "
          "Paste it to Claude; results are still valid for THIS target, but say which definition you used.")

train = rows.filter("split = 'train'")
n_train, n_pos = train.count(), train.agg(F.sum("y")).first()[0]
print(f"training rows {n_train:,}, inactive {int(n_pos):,} ({n_pos / n_train * 100:.1f}%)")

# Class weights so the rare class isn't ignored: each class gets half the total weight.
w1 = 0.5 * n_train / n_pos
w0 = 0.5 * n_train / (n_train - n_pos)
rows = rows.withColumn("w", F.when(F.col("y") == 1, F.lit(w1)).otherwise(F.lit(w0)))
train = rows.filter("split = 'train'")
scored = rows.filter(F.col("split").isin(*SPLITS))
validate = rows.filter("split = 'validate'")
print(f"class weights: inactive {w1:.2f}, active {w0:.2f}")

_cands = MAIN_CLUES + ["log_" + c for c in LOG_COLS]
_sd = train.agg(*[F.stddev(c).alias(c) for c in _cands]).first()
ZERO_VAR = {c for c in _cands if not _sd[c]}
print("clues with no variation in training (left out of the linear models):", sorted(ZERO_VAR))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Helper functions
# MAGIC Metrics are computed in plain Python from (target, score) pairs: the data is small (at most ~6,400 rows
# MAGIC per split), and this avoids evaluator differences on serverless.
# MAGIC - **ROC AUC:** chance a random "no flights" month gets a higher score than a random "flew" month (0.5 = coin flip).
# MAGIC - **Average precision (AP):** area under the precision-recall curve for class 1. A coin flip scores about the
# MAGIC   base rate (~0.18-0.26 here), so read AP against that.
# MAGIC - **Precision:** of the months flagged "no flights", how many really had none.
# MAGIC - **Recall:** of the months with no flights, how many were flagged.

# COMMAND ----------

def build(kind, params, seed=SEED):
    linear = kind in ("lr", "svc")
    cats = CAT_G + (["month_g"] if linear else [])
    stages = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cats]
    if linear:
        stages.append(OneHotEncoder(inputCols=[c + "_idx" for c in cats],
                                    outputCols=[c + "_vec" for c in cats], handleInvalid="keep"))
        num = [("log_" + c if c in LOG_COLS else c) for c in MAIN_CLUES if c not in LINEAR_DROP]
        num = [c for c in num if c not in ZERO_VAR]
        stages.append(VectorAssembler(inputCols=num + [c + "_vec" for c in cats], outputCol="raw_features",
                                      handleInvalid="error"))
        stages.append(StandardScaler(inputCol="raw_features", outputCol="features", withMean=False, withStd=True))
        feats = num + [c + "_vec" for c in cats]
    else:
        feats = MAIN_CLUES + [c + "_idx" for c in cats]
        stages.append(VectorAssembler(inputCols=feats, outputCol="features", handleInvalid="error"))
    common = dict(featuresCol="features", labelCol="y", weightCol="w")
    p = dict(params)
    if kind == "lr":
        est = LogisticRegression(maxIter=100, elasticNetParam=0.0, **common, **p)
    elif kind == "svc":
        est = LinearSVC(maxIter=100, **common, **p)
    elif kind == "dt":
        est = DecisionTreeClassifier(maxBins=MAX_BINS, seed=seed, **common, **p)
    elif kind == "rf":
        est = RandomForestClassifier(numTrees=50, subsamplingRate=0.7, featureSubsetStrategy="sqrt",
                                     maxBins=MAX_BINS, seed=seed, **common, **p)
    elif kind == "gbt":
        est = GBTClassifier(maxIter=50, stepSize=0.1, subsamplingRate=0.8, maxBins=MAX_BINS, seed=seed,
                            **common, **p)
    else:
        raise ValueError(kind)
    return Pipeline(stages=stages + [est]), feats


def score_col(kind):
    """Higher = more likely 'no recorded flights'. LinearSVC has no probability, so its raw margin is used."""
    if kind == "svc":
        return vector_to_array("rawPrediction")[1]
    return vector_to_array("probability")[1]


def predict(model, kind, df, name, seed):
    return (model.transform(df)
            .select(*KEY, "route", "split", "is_ups_lax", "is_fedex_lax", "y", "label",
                    F.lit(name).alias("model"), F.lit(seed).alias("seed"),
                    score_col(kind).cast("double").alias("score")))


def pairs(df):
    return [(int(r["y"]), float(r["score"])) for r in df.select("y", "score").collect()]


def roc_auc(p):
    pos = sum(y for y, _ in p); neg = len(p) - pos
    if not pos or not neg:
        return None
    by = {}
    for y, s in p:
        a = by.setdefault(s, [0, 0]); a[y] += 1           # a[0] = active count, a[1] = inactive count
    below, total = 0, 0.0
    for s in sorted(by):
        n0, n1 = by[s]
        total += n1 * (below + 0.5 * n0)
        below += n0
    return total / (pos * neg)


def avg_precision(p):
    pos = sum(y for y, _ in p)
    if not pos:
        return None
    by = {}
    for y, s in p:
        a = by.setdefault(s, [0, 0]); a[y] += 1
    tp = fp = 0; ap = 0.0; prev_recall = 0.0
    for s in sorted(by, reverse=True):                    # tied scores are treated as one step
        n0, n1 = by[s]
        tp += n1; fp += n0
        recall = tp / pos
        ap += (recall - prev_recall) * (tp / (tp + fp))
        prev_recall = recall
    return ap


def confusion(p, thr):
    tp = sum(1 for y, s in p if y == 1 and s >= thr); fn = sum(1 for y, s in p if y == 1 and s < thr)
    fp = sum(1 for y, s in p if y == 0 and s >= thr); tn = sum(1 for y, s in p if y == 0 and s < thr)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1, balanced_acc=(rec + spec) / 2)


def best_threshold(p):
    """Threshold with the best F1 for class 1 (ties -> higher threshold = fewer false stops)."""
    cands = sorted({s for _, s in p})
    best = (cands[-1] + 1, -1.0)
    for t in cands:
        f = confusion(p, t)["f1"]
        if f > best[1] or (f == best[1] and t > best[0]):
            best = (t, f)
    return best[0]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Tune five Spark ML classifiers on 2024
# MAGIC
# MAGIC | Model | Settings tried |
# MAGIC |---|---|
# MAGIC | Logistic Regression | regParam 0.001, 0.01, 0.1 |
# MAGIC | Linear SVM (LinearSVC) | regParam 0.001, 0.01, 0.1 |
# MAGIC | Decision Tree | depth 3, 5, 7 x min rows per leaf 10, 50 |
# MAGIC | Random Forest | depth 4, 6, 8 x min rows per leaf 10, 50 |
# MAGIC | Gradient-Boosted Trees | depth 2, 3, 5 (min rows per leaf 10) |

# COMMAND ----------

MODELS = {
    "Logistic Regression": ("lr", [{"regParam": r} for r in [0.001, 0.01, 0.1]]),
    "Linear SVM": ("svc", [{"regParam": r} for r in [0.001, 0.01, 0.1]]),
    "Decision Tree": ("dt", [{"maxDepth": d, "minInstancesPerNode": m} for d in [3, 5, 7] for m in [10, 50]]),
    "Random Forest": ("rf", [{"maxDepth": d, "minInstancesPerNode": m} for d in [4, 6, 8] for m in [10, 50]]),
    "Gradient-Boosted Trees": ("gbt", [{"maxDepth": d, "minInstancesPerNode": 10} for d in [2, 3, 5]]),
}
tuning, best = [], {}
for name, (kind, grid) in MODELS.items():
    for params in grid:
        t0 = time.time()
        try:
            m = build(kind, params)[0].fit(train)
            ap = avg_precision(pairs(predict(m, kind, validate, name, SEED)))
        except Exception as e:
            print(f"{name} {params} FAILED: {str(e)[:200]}")
            ap = None
        secs = round(time.time() - t0, 1)
        tuning.append((name, str(params), ap, secs))
        print(f"{name:24s} {str(params):42s} 2024 AP {'failed' if ap is None else f'{ap:.3f}'} ({secs}s)")
        if ap is not None and (name not in best or ap > best[name][1]):
            best[name] = (params, ap)
spark.createDataFrame(tuning, "model string, params string, ap_2024 double, seconds double") \
     .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_activity_tuning")
print("\nWinning settings (2024 AP):")
for k, v in best.items():
    print(f"  {k:24s} {v[0]}  AP {v[1]:.3f}")
assert len(best) >= 4, "fewer than 4 classifiers worked - stop and look"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Final fit (train 2003-2023), score 2024 / 2025 / 2026
# MAGIC Settings are the same as Step 2's winners, so the 2024 numbers are flattering (they picked the settings).
# MAGIC RF and GBT: 3 seeds. Thresholds are set per model + seed on 2024 and frozen.

# COMMAND ----------

first, fitted, fit_secs = True, {}, {}
for name, (kind, _) in MODELS.items():
    if name not in best:
        continue
    for sd in (SEEDS if kind in ("rf", "gbt") else [SEED]):
        t0 = time.time()
        m = build(kind, best[name][0], seed=sd)[0].fit(train)
        secs = round(time.time() - t0, 1)
        if sd == SEED:
            fitted[name] = (m, kind); fit_secs[name] = secs
        out = predict(m, kind, scored, name, sd if kind in ("rf", "gbt") else 0)
        (out.write.mode("overwrite").option("overwriteSchema", "true") if first else out.write.mode("append")) \
            .saveAsTable("t100_lax_activity_predictions")
        first = False
        print(f"{name:24s} seed {sd:2d} trained in {secs}s")

# Baselines as scores (higher = more likely no flights). Thresholds also picked on 2024.
base_scores = (scored.select(*KEY, "route", "split", "is_ups_lax", "is_fedex_lax", "y", "label",
                             F.lit(0.0).alias("s_always"),
                             (F.col("dep_same_month_last_year") <= 0).cast("double").alias("s_lastyear"),
                             (1 - F.col("dep_months_12") / 12.0).cast("double").alias("s_few")))
for bname, col in [("always_active", "s_always"), ("quiet_last_year", "s_lastyear"), ("few_active_months", "s_few")]:
    (base_scores.select(*KEY, "route", "split", "is_ups_lax", "is_fedex_lax", "y", "label",
                        F.lit(bname).alias("model"), F.lit(0).alias("seed"), F.col(col).alias("score"))
     .write.mode("append").saveAsTable("t100_lax_activity_predictions"))

ap_tbl = spark.table("t100_lax_activity_predictions")
_per = sorted({r["n"] for r in ap_tbl.groupBy("model", "seed").agg(F.count("*").alias("n")).collect()})
_nulls = ap_tbl.filter(F.col("score").isNull() | F.isnan("score")).count()
print("rows per model+seed:", _per, "| blank scores:", _nulls)
assert len(_per) == 1 and _nulls == 0, "prediction table check failed - stop and look"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Scores vs the three baselines
# MAGIC `false_stop_M_lbs` = pounds on months the model flagged "no flights" that actually flew. Those pounds would be
# MAGIC forecast as 0 if the flag were used to zero out the forecast. `always_active` never flags, so its row shows
# MAGIC the cost of never catching a stop (recall 0).

# COMMAND ----------

SLICES = {"UPS+FedEx LAX": None, "UPS-LAX": "is_ups_lax", "FedEx-LAX": "is_fedex_lax"}
all_p = {}
for r in ap_tbl.select("model", "seed", "split", "is_ups_lax", "is_fedex_lax", "y", "score", "label").collect():
    for sl, flag in SLICES.items():
        if flag is None or r[flag]:
            all_p.setdefault((r["model"], r["seed"], r["split"], sl), []).append((int(r["y"]), float(r["score"]), float(r["label"])))

thresholds = {}
for (model, seed, split, sl), p in all_p.items():
    if split == "validate" and sl == "UPS+FedEx LAX":
        thresholds[(model, seed)] = 0.5 if model == "always_active" else best_threshold([(y, s) for y, s, _ in p])

results = []
for (model, seed, split, sl), p in all_p.items():
    ys = [(y, s) for y, s, _ in p]
    c = confusion(ys, thresholds[(model, seed)])
    false_stop_lbs = sum(lbs for y, s, lbs in p if y == 0 and s >= thresholds[(model, seed)])
    results.append((model, seed, split, sl, len(p), sum(y for y, _ in ys), roc_auc(ys), avg_precision(ys),
                    c["precision"], c["recall"], c["f1"], c["balanced_acc"], c["tp"], c["fp"], c["fn"], c["tn"],
                    false_stop_lbs / M, thresholds[(model, seed)]))
schema = ("model string, seed int, split string, slice string, rows int, inactive int, roc_auc double, ap double, "
          "precision double, recall double, f1 double, balanced_acc double, tp int, fp int, fn int, tn int, "
          "false_stop_M_lbs double, threshold double")
per_seed = spark.createDataFrame(results, schema)
per_seed.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_activity_scores_seed")

summary = (per_seed.groupBy("split", "slice", "model")
           .agg(F.first("rows").alias("rows"), F.first("inactive").alias("inactive"), F.count("*").alias("seeds"),
                F.avg("roc_auc").alias("roc_auc"), F.avg("ap").alias("ap"), F.min("ap").alias("ap_worst_seed"),
                F.avg("precision").alias("precision"), F.avg("recall").alias("recall"),
                F.avg("f1").alias("f1"), F.avg("balanced_acc").alias("balanced_acc"),
                F.avg("tp").alias("caught"), F.avg("fn").alias("missed"),
                F.avg("fp").alias("false_stops"), F.avg("false_stop_M_lbs").alias("false_stop_M_lbs")))
# Stored at FULL precision. All choices and verdicts below use these; rounding is for display only.
summary.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_activity_scores")
sm = spark.table("t100_lax_activity_scores")

BASE_NAMES = ["always_active", "quiet_last_year", "few_active_months"]
order = F.when(F.col("model").isin(BASE_NAMES), 0).otherwise(1)
for split in ["test", "demo_2026", "validate"]:
    for sl in SLICES:
        print(f"\n=== {PERIOD[split]} | {sl} ===")
        (sm.filter((F.col("split") == split) & (F.col("slice") == sl)).orderBy(order, F.desc("ap"))
         .select("model", "rows", "inactive", "seeds",
                 *[F.round(c, 3).alias(c) for c in ["roc_auc", "ap", "ap_worst_seed", "precision", "recall",
                                                     "f1", "balanced_acc"]],
                 *[F.round(c, 1).alias(c) for c in ["caught", "missed", "false_stops"]],
                 F.round("false_stop_M_lbs", 2).alias("false_stop_M_lbs"))
         .show(truncate=False))

# COMMAND ----------

# Pre-set rule 5: baseline chosen on 2024; in 2025 a classifier beats it only if its WORST seed has higher AP.
t25 = {r["model"]: r for r in sm.filter((F.col("split") == "test") & (F.col("slice") == "UPS+FedEx LAX")).collect()}
t24 = {r["model"]: r for r in sm.filter((F.col("split") == "validate") & (F.col("slice") == "UPS+FedEx LAX")).collect()}
best_base = max(BASE_NAMES, key=lambda b: t24[b]["ap"] or 0)          # chosen on 2024, as pre-set
print(f"Strongest baseline on 2024 AP (chosen before looking at 2025): {best_base}")
print(f"2025: {best_base} AP {t25[best_base]['ap']:.4f}, base rate {t25[best_base]['inactive'] / t25[best_base]['rows']:.3f}")
print("Verdicts below are a stability check across seeds, not statistical significance.")
for name in best:
    r = t25.get(name)
    if r:
        verdict = "BEATS" if r["ap_worst_seed"] > t25[best_base]["ap"] else "does NOT beat"
        print(f"  {name:24s} AP {r['ap']:.4f} (worst seed {r['ap_worst_seed']:.4f}) -> {verdict} {best_base}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 - Does the activity flag help the weight forecast? (all months, pounds)
# MAGIC Uses the **03e Random Forest weight forecast** (each of its 3 seeds) and the **best classifier by 2024 AP**
# MAGIC (seed 42 only, so this is one classifier, not a mix of seeds).
# MAGIC
# MAGIC The choice is made on 2024, between two options, before looking at 2025:
# MAGIC - **RF alone:** don't use the flag at all (this option can win).
# MAGIC - **hard flag:** if the classifier flags "no recorded flights", forecast 0 lbs; otherwise keep the RF forecast.
# MAGIC
# MAGIC Also shown, NOT eligible to be chosen: **experimental score-based shrinkage** = RF forecast x (1 - classifier
# MAGIC score). It is not an expected-pounds calculation: the classifier was trained with class weights, so its scores
# MAGIC are not calibrated probabilities, and the RF weight model already learned from zero months.
# MAGIC
# MAGIC Scored by WAPE on **all** rows (flying and non-flying months), next to RF alone, last month and the 12-month
# MAGIC average. This is the evaluation population of 03e, so the RF-alone numbers must match 03e exactly.

# COMMAND ----------

val_ap = {r["model"]: r["ap"] for r in
          sm.filter((F.col("split") == "validate") & (F.col("slice") == "UPS+FedEx LAX")).collect()
          if r["model"] in best}
clf_name = max(val_ap, key=val_ap.get)
clf_kind = MODELS[clf_name][0]
clf_seed = SEED if clf_kind in ("rf", "gbt") else 0
clf_thr = thresholds[(clf_name, clf_seed)]
print(f"classifier used: {clf_name} (2024 AP {val_ap[clf_name]:.3f}), threshold {clf_thr:.4f}")

clf = (ap_tbl.filter((F.col("model") == clf_name) & (F.col("seed") == clf_seed))
       .select(*KEY, F.col("score").alias("p_stop")))
wt = spark.table("t100_lax_predictions").filter(F.col("model").isin("Random Forest", "last_month", "avg_12_months"))
comb = wt.join(clf, KEY, "inner")
n_wt = wt.filter((F.col("model") == "Random Forest") & (F.col("seed") == 42)).count()
n_cb = comb.filter((F.col("model") == "Random Forest") & (F.col("seed") == 42)).count()
print("RF rows / joined rows (must be equal):", n_wt, "/", n_cb)
assert n_wt == n_cb, "classifier and weight forecasts don't line up - stop and look"

rf = comb.filter(F.col("model") == "Random Forest")
variants = (rf.withColumn("model", F.lit("RF alone"))
            .unionByName(rf.withColumn("pred", F.when(F.col("p_stop") >= clf_thr, F.lit(0.0)).otherwise(F.col("pred")))
                           .withColumn("model", F.lit("RF + flag (hard)"))))
if clf_kind != "svc":
    variants = variants.unionByName(rf.withColumn("pred", F.col("pred") * (1 - F.col("p_stop")))
                                      .withColumn("model", F.lit("RF x (1-score) [experimental]")))
variants = variants.unionByName(comb.filter(F.col("model") != "Random Forest"))

def slices(df):
    return (df.withColumn("slice", F.lit("UPS+FedEx LAX"))
            .unionByName(df.filter("is_ups_lax").withColumn("slice", F.lit("UPS-LAX")))
            .unionByName(df.filter("is_fedex_lax").withColumn("slice", F.lit("FedEx-LAX"))))

ws = (slices(variants).groupBy("split", "slice", "model", "seed")
      .agg((F.sum(F.abs(F.col("pred") - F.col("label"))) / F.sum("label")).alias("wape")))
wsum = (ws.groupBy("split", "slice", "model")
        .agg(F.count("*").alias("seeds"), F.avg("wape").alias("wape"),
             F.min("wape").alias("best_seed"), F.max("wape").alias("worst_seed")))
wsum.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_lax_activity_combined")
for split in ["validate", "test", "demo_2026"]:
    print(f"\n=== {PERIOD[split]}: WAPE on all rows (lower is better) ===")
    (spark.table("t100_lax_activity_combined").filter(F.col("split") == split)
     .groupBy("model").pivot("slice", list(SLICES)).agg(F.round(F.first("wape"), 4)).orderBy("model").show(truncate=False))

# Check: "RF alone" must reproduce 03e EXACTLY (same predictions, same rows), for every split and slice.
ref = (spark.table("t100_lax_model_scores").filter(F.col("model") == "Random Forest")
       .select("split", "slice", F.col("wape").alias("wape_03e")))
chk = (spark.table("t100_lax_activity_combined").filter(F.col("model") == "RF alone")
       .join(ref, ["split", "slice"], "full")
       .withColumn("diff", F.abs(F.col("wape") - F.col("wape_03e"))))
chk.select("split", "slice", "wape", "wape_03e", "diff").orderBy("split", "slice").show(truncate=False)
_worst = chk.agg(F.max("diff")).first()[0]
_missing = chk.filter(F.col("wape").isNull() | F.col("wape_03e").isNull()).count()
assert _missing == 0 and _worst is not None and _worst < 1e-9, "RF alone does not reproduce 03e exactly - stop and look"
print("RF alone reproduces 03e exactly on every split and slice")

v = {r["model"]: r["wape"] for r in spark.table("t100_lax_activity_combined")
     .filter((F.col("split") == "validate") & (F.col("slice") == "UPS+FedEx LAX")).collect()}
cands = ["RF alone", "RF + flag (hard)"]                     # full precision; "don't use the flag" can win
pick = min(cands, key=lambda k: v[k])
print(f"\nPre-set choice on 2024 (full precision): '{pick}'  "
      f"[RF alone {v['RF alone']:.6f} | hard flag {v['RF + flag (hard)']:.6f}]")
if pick == "RF alone":
    print("-> On 2024 the flag did not help the weight forecast, so the pre-set choice is not to use it. "
          "2025 / 2026 rows above are shown for the record only.")
else:
    print("-> Read the 2025 / 2026 rows above: the flag counts as helping only if it also beats RF alone there.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 - What the best tree classifier leans on (built-in importance, seed 42)

# COMMAND ----------

tree_names = [n for n in ["Gradient-Boosted Trees", "Random Forest", "Decision Tree"] if n in fitted]
if tree_names:
    tn = max(tree_names, key=lambda n: val_ap[n])
    mdl, _ = fitted[tn]
    feats = MAIN_CLUES + [c + "_idx" for c in CAT_G]
    imp = sorted(zip(feats, mdl.stages[-1].featureImportances.toArray()), key=lambda x: -x[1])
    print(f"{tn}: top 12 clues")
    for f_, v_ in imp[:12]:
        print(f"  {f_:26s} {v_:.3f}")

print("\nTraining seconds (seed 42):", fit_secs)
print("Spark version:", spark.version)
print("Paste everything this notebook printed back into the chat.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Honest limits
# MAGIC 1. **Small and rare:** about 60-80 "no flights" months per test period. Per-carrier numbers are hints.
# MAGIC 2. **2024-2026 were already looked at** in earlier notebooks: exploratory, not an untouched exam.
# MAGIC 3. **"No recorded G/P flights" is not a closure or a cause.** It can be a gap, a class change or late filing.
# MAGIC    Say "no recorded flights", never "route stopped" (that is only notebook 02's internal label name).
# MAGIC 4. **Only routes that flew this month are predicted.** Whether an inactive route resumes is not tested.
# MAGIC 5. **Combination results are pounds only.** Months with no flights can't be valued in estimated dollars.
# MAGIC 6. **Step 5 is the result that matters.** Keep it even if classification scores look good and WAPE gets worse.
