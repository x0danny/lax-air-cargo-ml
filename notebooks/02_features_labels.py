# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Model rows: next-month label, clues, split, baselines
# MAGIC
# MAGIC **Input:** `t100_segment` and `t100_market` (saved by notebook 01).
# MAGIC
# MAGIC **Output tables**
# MAGIC | Table | What it holds |
# MAGIC |---|---|
# MAGIC | `t100_route_month` | One row per carrier x origin x destination x month (service class G or P). Also used by notebook 04 charts. |
# MAGIC | `t100_model_rows` | Same rows + next-month answer (label) + clues + split. **Notebook 03 trains on this.** |
# MAGIC | `t100_forecast_rows` | June 2026 rows. Their answer (July 2026) is not in our data (frozen at June 2026), so notebook 03 forecasts it and notebook 03b scores it once July is downloaded. |
# MAGIC | `t100_baseline_scores` | Scores of the 3 simple guesses on 2024, 2025 and 2026. The 5 models in notebook 03 must beat these. |
# MAGIC
# MAGIC **Steps:** 1 aggregate -> 2 history clues -> 3 aircraft clues -> 4 carrier/airport clues -> 5 market clues -> 6 label with the zero rule -> 7 postal flag + season -> 8 split -> 9 checks -> 10 baselines and metrics
# MAGIC
# MAGIC **Oct 18 changes (after outside review):** market 3-month average fixed (Step 5); checks now stop the notebook
# MAGIC if they fail (9b); new coverage check (9f) for new vs restarting routes; new zero-label and reporting-gap
# MAGIC counts (9g). Wording tightened on P, route_stopped, the config-2 check and the test year.
# MAGIC
# MAGIC **The one idea to keep in mind the whole way:** each row is *"what we knew at the end of month M"*,
# MAGIC and its answer (the label) is *"total weight on that route in month M+1"*.
# MAGIC
# MAGIC Example: the row for **UPS (5X) LAX -> SDF, October 2024** holds October 2024 and earlier.
# MAGIC Its label is the **November 2024** weight. Nothing from November is allowed into the clues.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Settings. These are the frozen rules from the handoff.
FIRST_LABEL_MONTH = "2003-10-01"  # all-cargo carriers report from Oct 2002, so Oct 2003 is the first label with a full year of history behind it
TRAIN_END         = "2023-12-01"  # train: label months Oct 2003 - Dec 2023
VALIDATE_END      = "2024-12-01"  # validate / tune: label months in 2024
TEST_END          = "2025-12-01"  # test: label months in 2025. After that = 2026 demo months.
POSTAL_SWITCH     = "2024-10-01"  # USPS air contract moved from FedEx to UPS (started Sep 30, 2024)

KEY = ["carrier", "origin", "dest"]  # one route for one carrier, one direction

def add_month_index(df):
    """Turn year + month into one counting number (Jan 1990 = 23880, Feb 1990 = 23881 ...).
    Counting numbers make 'exactly 1 month later' and '12 months back' simple, exact math."""
    return df.withColumn("month_index", F.col("year") * 12 + F.col("month") - 1)

def index_to_date(col_name):
    c = F.col(col_name)
    return F.make_date(F.floor(c / 12).cast("int"), (c % 12 + 1).cast("int"), F.lit(1))

def z(col):
    """Blank -> 0."""
    return F.coalesce(col, F.lit(0))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Aggregate to carrier x route x month (service class G or P)
# MAGIC
# MAGIC The segment table has **one line per carrier, route, aircraft type and service class per month** (a monthly total,
# MAGIC not one flight; one line can hold 30 flights). If UPS flew LAX -> SDF
# MAGIC with both a 767-300 (type 626) and another type in the same month, that is two lines. We add them
# MAGIC up so each carrier-route-month is **one row**.
# MAGIC
# MAGIC - Keep service class **G** (scheduled all-cargo) and **P** (non-scheduled all-cargo, i.e. cargo charters).
# MAGIC   Passenger flights (F = scheduled, L = non-scheduled) are left out, so belly cargo on passenger planes is not in the target.
# MAGIC   Check 9d: 99.4% of the G/P weight flew on cargo-configured planes.
# MAGIC - `weight_lbs` = freight + mail = **the number we predict**. Freight and mail are kept as their own columns too,
# MAGIC   because UPS LAX went from mostly freight to more than half mail after Oct 2024.
# MAGIC - Aircraft details are **clues, not part of the row key**. We keep the main aircraft type (most departures),
# MAGIC   how many types flew, and how many departures were in a cargo-configured plane (config 2).

# COMMAND ----------

seg = add_month_index(spark.table("t100_segment"))

core = (
    seg.filter(F.col("service_class").isin("G", "P"))
    .withColumn("freight", z(F.col("freight_lbs")))
    .withColumn("mail", z(F.col("mail_lbs")))
    .withColumn("deps", z(F.col("departures_performed")))
    .withColumn("is_cargo_config", F.col("aircraft_config") == 2)
)

route_month = (
    core.groupBy(*KEY, "month_index")
    .agg(
        F.sum("freight").alias("freight_lbs"),
        F.sum("mail").alias("mail_lbs"),
        F.sum("deps").alias("departures"),
        F.sum(z(F.col("payload_lbs"))).alias("payload_lbs"),
        F.sum(z(F.col("ramp_minutes"))).alias("ramp_minutes"),
        F.sum(F.when(F.col("is_cargo_config"), F.col("deps")).otherwise(0)).alias("cargo_config_departures"),
        F.sum(F.when(F.col("is_cargo_config"), F.col("freight") + F.col("mail")).otherwise(0)).alias("cargo_config_weight_lbs"),
        F.countDistinct("aircraft_type").alias("n_aircraft_types"),
        F.max("distance").alias("distance"),
        F.max(F.col("is_international").cast("int")).alias("is_international"),
    )
    .withColumn("weight_lbs", F.col("freight_lbs") + F.col("mail_lbs"))
)

# Main aircraft type = the type with the most departures that month (ties: more weight, then lowest code).
by_type = (core.groupBy(*KEY, "month_index", "aircraft_type")
           .agg(F.sum("deps").alias("d"), F.sum(F.col("freight") + F.col("mail")).alias("w")))
pick = Window.partitionBy(*KEY, "month_index").orderBy(F.desc("d"), F.desc("w"), F.asc("aircraft_type"))
main_type = (by_type.withColumn("r", F.row_number().over(pick)).filter("r = 1")
             .select(*KEY, "month_index", F.col("aircraft_type").alias("main_aircraft_type")))

route_month = (route_month.join(main_type, KEY + ["month_index"], "left")
               .withColumn("month_start", index_to_date("month_index")))

# Free Databricks (Serverless) does not allow .cache(), so we save and read back instead.
route_month.write.mode("overwrite").saveAsTable("t100_route_month")
rm = spark.table("t100_route_month")
print("t100_route_month rows:", rm.count())

# COMMAND ----------

# Look at one route we know from the ramp: UPS LAX -> SDF. Handoff says ~2.0M lbs/month through 2023,
# climbing from Apr 2024, ~5.9M by Oct 2024, ~92% full by weight in 2025-26.
(rm.filter((F.col("carrier") == "5X") & (F.col("origin") == "LAX") & (F.col("dest") == "SDF"))
 .filter(F.col("month_start").between("2023-07-01", "2025-03-01"))
 .select("month_start", "departures", "main_aircraft_type",
         F.round(F.col("freight_lbs") / 1e6, 2).alias("freight_M"),
         F.round(F.col("mail_lbs") / 1e6, 2).alias("mail_M"),
         F.round(F.col("weight_lbs") / 1e6, 2).alias("total_M"),
         F.round(F.col("weight_lbs") / F.col("payload_lbs") * 100, 1).alias("full_pct"))
 .orderBy("month_start").show(30))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - History clues (lags and averages)
# MAGIC
# MAGIC **Lags count back from the month we are forecasting.** For the UPS LAX -> SDF row that forecasts **November 2024**:
# MAGIC
# MAGIC | Clue | Month it reads | Plain meaning |
# MAGIC |---|---|---|
# MAGIC | `wt_lag1` | Oct 2024 | last month (the feature month itself) |
# MAGIC | `wt_lag2` | Sep 2024 | two months back |
# MAGIC | `wt_lag3` | Aug 2024 | three months back |
# MAGIC | `wt_lag12` | Nov 2023 | same month last year (catches peak season) |
# MAGIC | `wt_avg3` | Aug - Oct 2024 | 3-month average |
# MAGIC | `wt_avg12` | Nov 2023 - Oct 2024 | 12-month average |
# MAGIC
# MAGIC **Why not plain `lag()`?** `lag()` grabs the *previous row*, not the *previous month*. If a route skipped
# MAGIC a month (no flights in March), `lag()` would hand you February and call it March. We use a window on the
# MAGIC month counting number instead (`rangeBetween`), so "12 months back" is always exactly 12 months back,
# MAGIC and a month with no row counts as **0**, not as some older month. Step 9 checks this on every row.
# MAGIC
# MAGIC **Assumption to say out loud:** a missing past month is treated as 0 even if the carrier simply did not file
# MAGIC that month. Carrier gaps are rare (9g counts them), so this affects well under 1% of rows.
# MAGIC
# MAGIC Extra history clues: freight and mail separately, mail share (UPS LAX jumped here after Oct 2024),
# MAGIC departures, how many of the last 12 months the route flew, and how old the route is.

# COMMAND ----------

w = Window.partitionBy(*KEY).orderBy("month_index")

def months_back(k):   # exactly k months before this row's month
    return w.rangeBetween(-k, -k)

def last_n(n):        # this month and the n-1 months before it
    return w.rangeBetween(-(n - 1), 0)

feat = (
    rm
    .withColumn("wt_lag1",  F.col("weight_lbs").cast("double"))
    .withColumn("wt_lag2",  z(F.sum("weight_lbs").over(months_back(1))).cast("double"))
    .withColumn("wt_lag3",  z(F.sum("weight_lbs").over(months_back(2))).cast("double"))
    .withColumn("wt_lag12", z(F.sum("weight_lbs").over(months_back(11))).cast("double"))
    .withColumn("wt_avg3",  z(F.sum("weight_lbs").over(last_n(3))) / 3)
    .withColumn("wt_avg12", z(F.sum("weight_lbs").over(last_n(12))) / 12)
    .withColumn("wt_vs_avg12", F.when(F.col("wt_avg12") > 0, F.col("wt_lag1") / F.col("wt_avg12")).otherwise(0))
    .withColumn("freight_lag1", F.col("freight_lbs").cast("double"))
    .withColumn("mail_lag1",    F.col("mail_lbs").cast("double"))
    .withColumn("mail_avg12",   z(F.sum("mail_lbs").over(last_n(12))) / 12)
    .withColumn("mail_share_lag1", F.when(F.col("weight_lbs") > 0, F.col("mail_lbs") / F.col("weight_lbs")).otherwise(0))
    .withColumn("dep_lag1",   F.col("departures").cast("double"))
    .withColumn("dep_avg12",  z(F.sum("departures").over(last_n(12))) / 12)
    .withColumn("active_months_12", F.count("*").over(last_n(12)))
    .withColumn("route_age_months",
                F.col("month_index") - F.min("month_index").over(w.rowsBetween(Window.unboundedPreceding, 0)))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Aircraft clues (from the feature month)
# MAGIC
# MAGIC | Clue | UPS LAX example |
# MAGIC |---|---|
# MAGIC | `payload_per_departure` | How much one plane can lift. A 767-300 (type 626) is the usual LAX -> SDF plane. |
# MAGIC | `weight_util_lag1` | How full by weight. LAX -> SDF ~92.8% vs LAX -> DFW ~55.9% in 2025-26 (notebook 01 cell "SDF vs DFW 2025-26"). By weight only; says nothing about space. |
# MAGIC | `cargo_config_share` | Share of departures in a cargo-configured plane. ~1.0 for UPS (100% at LAX); 99.4% of all G/P weight. Rare mismatches are mostly carrier 5Y coded config 1. |
# MAGIC | `n_aircraft_types`, `main_aircraft_type` | Did the carrier mix plane sizes on this route? |
# MAGIC | `block_min_per_departure` | Gate-to-gate minutes per flight. Long-haul vs short West Coast feeder (ONT, OAK, BFI). |

# COMMAND ----------

def per_dep(c):
    return F.when(F.col("departures") > 0, F.col(c) / F.col("departures")).otherwise(0)

feat = (
    feat
    .withColumn("payload_per_departure", per_dep("payload_lbs"))
    .withColumn("weight_util_lag1", F.when(F.col("payload_lbs") > 0, F.col("weight_lbs") / F.col("payload_lbs")).otherwise(0))
    .withColumn("cargo_config_share", per_dep("cargo_config_departures"))
    .withColumn("block_min_per_departure", per_dep("ramp_minutes"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Carrier and airport size clues (from the feature month)
# MAGIC
# MAGIC - `carrier_wt_lag1`: the carrier's total G/P weight across its whole network.
# MAGIC   `carrier_yoy_growth` = this month vs the same month a year earlier. This is how the model can "see"
# MAGIC   FedEx shrinking (FedEx LAX freight fell ~48% from 2018 to 2025).
# MAGIC - `origin_out_wt_lag1` / `dest_in_wt_lag1`: how much weight leaves the origin airport and arrives at the
# MAGIC   destination airport (all carriers). Numbers like these let tree models tell LAX from a tiny airport
# MAGIC   **without** a 300-value airport column (the maxBins trap from the handoff).

# COMMAND ----------

carrier_tot = rm.groupBy("carrier", "month_index").agg(F.sum("weight_lbs").cast("double").alias("carrier_wt_lag1"))
wc = Window.partitionBy("carrier").orderBy("month_index")
carrier_tot = (carrier_tot
               .withColumn("_yr_ago", F.sum("carrier_wt_lag1").over(wc.rangeBetween(-12, -12)))
               .withColumn("carrier_yoy_growth",
                           F.when(F.col("_yr_ago") > 0, F.col("carrier_wt_lag1") / F.col("_yr_ago")).otherwise(0))
               .drop("_yr_ago"))

origin_tot = rm.groupBy("origin", "month_index").agg(F.sum("weight_lbs").cast("double").alias("origin_out_wt_lag1"))
dest_tot = rm.groupBy("dest", "month_index").agg(F.sum("weight_lbs").cast("double").alias("dest_in_wt_lag1"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 - Market clues (separate, never added to segment weight)
# MAGIC
# MAGIC The market table counts freight from where it was **loaded** to where it was **unloaded** under one flight
# MAGIC number. On a nonstop like UPS LAX -> SDF it equals the segment number (100.0% in notebook 01). On a route
# MAGIC with a stop, it tells you how much was really headed to that destination.
# MAGIC
# MAGIC - We sum it up on its own, then attach it as clues (`mkt_wt_lag1`, `mkt_wt_avg3`) from the feature month and earlier.
# MAGIC - **Fixed Oct 18:** the 3-month average now joins months M, M-1 and M-2 one by one. Before, it was only
# MAGIC   computed on months that had a market row, so a route with market rows in April and May but none in June
# MAGIC   got a June average of 0 instead of (Apr + May + 0) / 3.
# MAGIC - **We never add market weight to segment weight.** That would count the same box twice.
# MAGIC - Name it "on-flight market freight", not demand.
# MAGIC - The market table is domestic only, and 205 rows have blank freight -> treated as 0.
# MAGIC   International routes get 0 and `has_market = 0`, so the model knows the 0 means "no data", not "no freight".

# COMMAND ----------

mkt_m = (
    add_month_index(spark.table("t100_market"))
    .filter(F.col("service_class").isin("G", "P"))
    .groupBy(*KEY, "month_index")
    .agg(F.sum(z(F.col("freight_lbs")) + z(F.col("mail_lbs"))).cast("double").alias("w"))
)
# Same market weight, shifted so it lands on the row for month M, M+1 and M+2.
# Joined to the segment row on its own month, these give market weight for M, M-1 and M-2.
mkt0 = mkt_m.select(*KEY, "month_index", F.col("w").alias("mkt_wt_lag1"))
mkt1 = mkt_m.select(*KEY, (F.col("month_index") + 1).alias("month_index"), F.col("w").alias("_mkt_m1"))
mkt2 = mkt_m.select(*KEY, (F.col("month_index") + 2).alias("month_index"), F.col("w").alias("_mkt_m2"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 - The label (answer) and the zero rule
# MAGIC
# MAGIC For a row in month M we look up the **same carrier, same route, month M+1** (counting number + 1, so it is
# MAGIC exactly one calendar month later, never "the next row").
# MAGIC
# MAGIC | What happens in month M+1 | `label_type` | Label | UPS LAX example |
# MAGIC |---|---|---|---|
# MAGIC | The route flies again | `continues` | its weight | LAX -> SDF Oct 2024 row gets the Nov 2024 weight |
# MAGIC | No G/P row for the route, but the carrier filed something that month | `route_stopped` | **0** (assumed) | If UPS filed other flights but no LAX -> BFI row, we assume LAX -> BFI carried 0 |
# MAGIC | The carrier filed nothing at all that month | `carrier_not_reporting` | blank, row left out | We can't tell "stopped" from "didn't file" |
# MAGIC | M+1 is after June 2026 | `past_end_of_data` | blank | June 2026 rows -> saved as the July 2026 forecast |
# MAGIC
# MAGIC `route_stopped` means "absent next month, assumed 0 under our reporting rule". It does not prove the route
# MAGIC closed for good (it could be a gap, a service-class change or a late filing).
# MAGIC
# MAGIC A route can only be forecast if it had a row in month M. Two kinds of weight are left out of every score:
# MAGIC **brand-new** routes, and **restarting** routes (flew in April, skipped May, back in June: no May row to
# MAGIC forecast June from). Check 9f measures both, per year. So "all routes" in the scores means
# MAGIC "routes that reported the month before", not every route flying in the target month.

# COMMAND ----------

LAST_INDEX = seg.agg(F.max("month_index")).first()[0]   # June 2026

nxt = rm.select(*KEY, (F.col("month_index") - 1).alias("month_index"),
                F.col("weight_lbs").cast("double").alias("next_weight"),
                F.col("freight_lbs").cast("double").alias("next_freight"),
                F.col("mail_lbs").cast("double").alias("next_mail"))

# Did the carrier report ANYTHING (any service class, domestic or international) in month M+1?
carrier_next = (seg.select("carrier", (F.col("month_index") - 1).alias("month_index")).distinct()
                .withColumn("carrier_reports_next", F.lit(True)))

rows = (
    feat
    .join(carrier_tot, ["carrier", "month_index"], "left")
    .join(origin_tot, ["origin", "month_index"], "left")
    .join(dest_tot, ["dest", "month_index"], "left")
    .join(mkt0, KEY + ["month_index"], "left")
    .join(mkt1, KEY + ["month_index"], "left")
    .join(mkt2, KEY + ["month_index"], "left")
    .withColumn("mkt_wt_avg3", (z(F.col("mkt_wt_lag1")) + z(F.col("_mkt_m1")) + z(F.col("_mkt_m2"))) / 3)
    .drop("_mkt_m1", "_mkt_m2")
    .join(nxt, KEY + ["month_index"], "left")
    .join(carrier_next, ["carrier", "month_index"], "left")
    .withColumn("has_market", F.col("mkt_wt_lag1").isNotNull().cast("int"))
    .withColumn("feature_month", index_to_date("month_index"))
    .withColumn("label_month", F.add_months("feature_month", 1))
    .withColumn("label_type",
                F.when(F.col("next_weight").isNotNull(), F.lit("continues"))
                 .when(F.col("carrier_reports_next"), F.lit("route_stopped"))
                 .when(F.col("month_index") >= LAST_INDEX, F.lit("past_end_of_data"))
                 .otherwise(F.lit("carrier_not_reporting")))
    .withColumn("label",
                F.when(F.col("label_type") == "continues", F.col("next_weight"))
                 .when(F.col("label_type") == "route_stopped", F.lit(0.0)))
    .withColumn("label_freight", F.when(F.col("label").isNotNull(), z(F.col("next_freight"))))
    .withColumn("label_mail", F.when(F.col("label").isNotNull(), z(F.col("next_mail"))))
    .withColumn("is_continuing", F.col("label_type") == "continues")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7 - Postal-contract flag and season
# MAGIC
# MAGIC `postal_contract` = 1 when the carrier holds the USPS air contract **in the month we forecast**:
# MAGIC FedEx (FX) for label months before Oct 2024, UPS (5X) from Oct 2024 on. It is a calendar fact announced in
# MAGIC April 2024, so it is fair to know it ahead of time.
# MAGIC
# MAGIC UPS LAX -> SDF: label Sep 2024 -> 0, label Oct 2024 -> 1.
# MAGIC
# MAGIC **Honest limits of this flag:**
# MAGIC 1. The LAX -> SDF climb starts in **April 2024**, before the flag flips. The flag can't explain Apr-Sep 2024.
# MAGIC 2. In training (through 2023) the flag is 1 only for FedEx, so it mostly acts as a "this is FedEx" marker.
# MAGIC    The model never sees UPS = 1 until 2024. Notebook 03 should compare scores **with vs without** it, and can
# MAGIC    also refit on train + 2024 before scoring 2025 so Oct-Dec 2024 is seen.
# MAGIC
# MAGIC Season: `label_month_of_year` (1-12) and `is_peak_season` (Nov-Dec, when the crew says more planes come in).

# COMMAND ----------

def is_lax(carrier):
    return (F.col("carrier") == carrier) & ((F.col("origin") == "LAX") | (F.col("dest") == "LAX"))

switch = F.to_date(F.lit(POSTAL_SWITCH))
rows = (
    rows
    .withColumn("postal_contract",
                (((F.col("carrier") == "5X") & (F.col("label_month") >= switch)) |
                 ((F.col("carrier") == "FX") & (F.col("label_month") < switch))).cast("int"))
    .withColumn("label_month_of_year", F.month("label_month"))
    .withColumn("is_peak_season", F.col("label_month_of_year").isin(11, 12).cast("int"))
    .withColumn("is_ups_lax", is_lax("5X"))
    .withColumn("is_fedex_lax", is_lax("FX"))
    .withColumn("route", F.concat_ws("-", "origin", "dest"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8 - Split by the month we forecast (no shuffling)
# MAGIC
# MAGIC | Split | Label months | Why |
# MAGIC |---|---|---|
# MAGIC | train | Oct 2003 - Dec 2023 | Learn the normal patterns. UPS LAX here is ~2.0M lbs/month to SDF, mostly freight. |
# MAGIC | validate | 2024 | Pick settings (tuning). Includes the start of the UPS postal shift. |
# MAGIC | test | 2025 | Chronological backtest. Model choice uses 2024 only, but we have looked at 2025 results across runs, so it is no longer untouched. July 2026+ (notebook 03b) is the untouched check. |
# MAGIC | demo_2026 | Jan - Jun 2026 | Show-and-tell months. |
# MAGIC
# MAGIC **Why not a random split?** A random split would put Nov 2024 in training and Oct 2024 in test, so the model
# MAGIC would "remember" the future. A random 70/30 is shown in notebook 03 only as a non-time-based diagnostic,
# MAGIC not a valid forecast score.

# COMMAND ----------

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
CATEGORY_CLUES = ["carrier", "origin", "dest", "main_aircraft_type"]
MARKET_CLUES = ["mkt_wt_lag1", "mkt_wt_avg3", "has_market"]   # drop these for the "without market" run

d = lambda s: F.to_date(F.lit(s))
rows = rows.withColumn(
    "split",
    F.when(F.col("label_month") < d(FIRST_LABEL_MONTH), F.lit("too_early"))
     .when(F.col("label_month") <= d(TRAIN_END), F.lit("train"))
     .when(F.col("label_month") <= d(VALIDATE_END), F.lit("validate"))
     .when(F.col("label_month") <= d(TEST_END), F.lit("test"))
     .otherwise(F.lit("demo_2026")),
)

ID_COLS = ["carrier", "origin", "dest", "route", "feature_month", "label_month", "split",
           "label_type", "is_continuing", "is_ups_lax", "is_fedex_lax"]
LABEL_COLS = ["label", "label_freight", "label_mail"]

all_rows = (rows.filter(F.col("split") != "too_early")
            .select(*ID_COLS, *LABEL_COLS, *NUMERIC_CLUES, *[c for c in CATEGORY_CLUES if c not in ID_COLS])
            .fillna(0, subset=NUMERIC_CLUES)
            .fillna("unknown", subset=["main_aircraft_type"]))
all_rows.write.mode("overwrite").saveAsTable("t100_rows_all")

ra = spark.table("t100_rows_all")
ra.filter(F.col("label").isNotNull()).write.mode("overwrite").saveAsTable("t100_model_rows")
ra.filter(F.col("label_type") == "past_end_of_data").write.mode("overwrite").saveAsTable("t100_forecast_rows")

mr = spark.table("t100_model_rows")
print("t100_model_rows:", mr.count(), "| t100_forecast_rows:", spark.table("t100_forecast_rows").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 9 - Checks (read these before notebook 03)

# COMMAND ----------

# 9a. How many rows got each kind of label, per split. 'carrier_not_reporting' rows are left out of modeling.
(ra.groupBy("split").pivot("label_type", ["continues", "route_stopped", "carrier_not_reporting", "past_end_of_data"])
 .count().orderBy("split").show())

# COMMAND ----------

# 9b. Calendar checks. All three numbers must be 0 (the notebook stops if not).
#   1) label month is exactly feature month + 1
#   2) the label really is next month's weight for that route (continuing rows)
#   3) wt_lag12 really is the weight from 12 months before the label month (0 if the route didn't fly)
rmw = rm.select(*KEY, F.col("month_start").alias("m"), F.col("weight_lbs").cast("double").alias("w"))
bad_gap = mr.filter(F.months_between("label_month", "feature_month") != 1).count()
bad_label = (mr.filter("is_continuing").select(*KEY, F.col("label_month").alias("m"), "label")
             .join(rmw, KEY + ["m"], "left").filter(z(F.col("w")) != F.col("label")).count())
bad_lag12 = (mr.select(*KEY, F.add_months("label_month", -12).alias("m"), "wt_lag12")
             .join(rmw, KEY + ["m"], "left").filter(z(F.col("w")) != F.col("wt_lag12")).count())
print("label month not +1:", bad_gap, "| label mismatch:", bad_label, "| lag12 mismatch:", bad_lag12)
assert bad_gap == 0 and bad_label == 0 and bad_lag12 == 0, "no-peeking check failed - stop and look"
# These checks prove the calendar lining-up is right. They do not prove the data was public at that time
# (BTS publishes months late) or that a missing month really was 0.

# COMMAND ----------

# 9c. Walk through UPS LAX -> SDF across the postal switch (weights in millions of lbs).
#   Watch: wt_lag12 stays ~2M while the label jumps; postal_contract flips at label month Oct 2024;
#   mail share climbs.
(mr.filter((F.col("carrier") == "5X") & (F.col("route") == "LAX-SDF"))
 .filter(F.col("label_month").between("2024-01-01", "2025-03-01"))
 .select("feature_month", "label_month",
         *[F.round(F.col(c) / 1e6, 2).alias(c) for c in ["wt_lag1", "wt_lag12", "wt_avg12", "label"]],
         F.round("mail_share_lag1", 2).alias("mail_share"), "postal_contract", "split")
 .orderBy("label_month").show(30))

# COMMAND ----------

# 9d. Strict check: how much of the G/P weight flew on cargo-configured planes (config 2)?
#     Descriptive only: this shows how much weight is on config-2 planes. It is NOT a model rerun on config 2.
#     A true strict test would filter raw segments to aircraft_config = 2 and rebuild features and labels.
#     Not done (99.4% of weight is already config 2); listed under limits.
rm.select(F.round(F.sum("cargo_config_weight_lbs") / F.sum("weight_lbs") * 100, 1).alias("pct_weight_on_config2")).show()
(rm.filter((F.col("carrier") == "5X") & ((F.col("origin") == "LAX") | (F.col("dest") == "LAX")))
 .select(F.round(F.sum("cargo_config_weight_lbs") / F.sum("weight_lbs") * 100, 1).alias("ups_lax_pct_on_config2")).show())

# COMMAND ----------

# 9e. Split sizes (rows and total label weight in billions of lbs).
(mr.groupBy("split")
 .agg(F.count("*").alias("rows"),
      F.round(F.sum("label") / 1e9, 2).alias("label_B_lbs"),
      F.sum(F.col("is_ups_lax").cast("int")).alias("ups_lax_rows"),
      F.sum(F.col("is_fedex_lax").cast("int")).alias("fedex_lax_rows"),
      F.round(F.avg((F.col("wt_avg12") > 0).cast("int")) * 100, 1).alias("pct_rows_with_cargo_last_12m"))
 .orderBy("split").show())

# COMMAND ----------

# 9f. Coverage: how much target-month weight can we score at all?
#   covered    = route had a row the month before -> it has a feature row -> it is scored
#                (this includes rows later labeled route_stopped)
#   restarting = route flew before, but not the month before -> no feature row -> not scored
#   new        = first month the route ever appears -> not scored
#   Here lag() is the RIGHT tool: we want the previous month the route actually flew.
wr = Window.partitionBy(*KEY).orderBy("month_index")
cov = (rm.withColumn("prev", F.lag("month_index").over(wr))
         .withColumn("kind", F.when(F.col("prev").isNull(), "new")
                              .when(F.col("prev") == F.col("month_index") - 1, "covered")
                              .otherwise("restarting"))
         .withColumn("yr", F.year("month_start"))
         .withColumn("slice", F.when(is_lax("5X") | is_lax("FX"), "UPS+FedEx LAX").otherwise("other")))
cov_y = (cov.filter(F.col("yr") >= 2004)
            .groupBy("yr").pivot("kind", ["covered", "restarting", "new"]).agg(F.sum("weight_lbs")).fillna(0)
            .withColumn("pct_not_scored", F.round((F.col("restarting") + F.col("new"))
                        / (F.col("covered") + F.col("restarting") + F.col("new")) * 100, 2))
            .withColumn("pct_restarting", F.round(F.col("restarting") / (F.col("covered") + F.col("restarting") + F.col("new")) * 100, 2))
            .withColumn("pct_new", F.round(F.col("new") / (F.col("covered") + F.col("restarting") + F.col("new")) * 100, 2)))
print("9f. All routes - share of target-month weight not scored, by year")
cov_y.select("yr", "pct_not_scored", "pct_restarting", "pct_new").orderBy("yr").show(30)
print("9f. UPS + FedEx at LAX - same, by year")
(cov.filter((F.col("yr") >= 2004) & (F.col("slice") == "UPS+FedEx LAX"))
    .groupBy("yr").pivot("kind", ["covered", "restarting", "new"]).agg(F.sum("weight_lbs")).fillna(0)
    .withColumn("pct_not_scored", F.round((F.col("restarting") + F.col("new"))
                / (F.col("covered") + F.col("restarting") + F.col("new")) * 100, 2))
    .select("yr", "pct_not_scored").orderBy("yr").show(30))
print("9f. By split period (train = 2004-2023 here, since 2003 has a partial year)")
(cov.filter(F.col("yr") >= 2004)
    .withColumn("period", F.when(F.col("yr") <= 2023, "train").when(F.col("yr") == 2024, "validate")
                           .when(F.col("yr") == 2025, "test").otherwise("demo_2026"))
    .groupBy("period", "slice").pivot("kind", ["covered", "restarting", "new"]).agg(F.sum("weight_lbs")).fillna(0)
    .withColumn("pct_restarting", F.round(F.col("restarting") / (F.col("covered") + F.col("restarting") + F.col("new")) * 100, 2))
    .withColumn("pct_new", F.round(F.col("new") / (F.col("covered") + F.col("restarting") + F.col("new")) * 100, 2))
    .select("period", "slice", "pct_restarting", "pct_new").orderBy("period", "slice").show())

# COMMAND ----------

# 9g. Zeros and reporting gaps.
#   a) How many labels are exactly 0, by label type? (route_stopped is always 0; continuing rows can be 0 too)
(mr.groupBy("split", "label_type")
   .agg(F.count("*").alias("rows"), F.sum((F.col("label") == 0).cast("int")).alias("label_is_0"))
   .orderBy("split", "label_type").show())
#   b) carrier_not_reporting share, per split, leaving out past_end_of_data
(ra.filter(F.col("label_type") != "past_end_of_data")
   .groupBy("split")
   .agg(F.round(F.avg((F.col("label_type") == "carrier_not_reporting").cast("int")) * 100, 2).alias("pct_carrier_not_reporting"))
   .orderBy("split").show())
#   c) Which carriers are missing in 2026, and how much weight did they carry the month before?
(ra.filter((F.col("label_type") == "carrier_not_reporting") & (F.col("split") == "demo_2026"))
   .groupBy("label_month", "carrier").agg(F.count("*").alias("rows"), F.round(F.sum("wt_lag1") / 1e6, 2).alias("prior_month_M_lbs"))
   .orderBy(F.desc("prior_month_M_lbs")).show(30))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 10 - Baselines and metrics
# MAGIC
# MAGIC Three simple guesses. Any real model has to beat them, or it isn't worth the trouble.
# MAGIC
# MAGIC | Baseline | Guess for next month | UPS LAX -> SDF, forecasting Nov 2024 |
# MAGIC |---|---|---|
# MAGIC | Last month | `wt_lag1` | Uses Oct 2024 (~5.9M). Catches the new postal level fast. |
# MAGIC | Same month last year | `wt_lag12` | Uses Nov 2023 (~2.0M). Good for holiday peaks, but blind to the contract change. |
# MAGIC | 12-month average | `wt_avg12` | Mixes old ~2M months with new ~6M months. Always behind after a break. |
# MAGIC
# MAGIC **Metrics** (the same function is reused in notebook 03):
# MAGIC | Metric | Plain meaning |
# MAGIC |---|---|
# MAGIC | RMSE | Typical miss in lbs, with big misses punished extra. Shown in thousands of lbs. |
# MAGIC | MAE | Average miss in lbs. |
# MAGIC | R2 | Share of the up-and-down the guess explains. 1 = perfect, 0 = no better than always guessing the average. Goal > 0.7. |
# MAGIC | WAPE | Total miss / total actual weight. 0.10 = off by 10% of all the weight. Easiest one to say on the ramp. |
# MAGIC
# MAGIC Scored four ways: all routes, UPS-LAX (in and out), FedEx-LAX, and continuing routes only.

# COMMAND ----------

def score(df, pred_cols, group_cols, label_col="label"):
    """RMSE, MAE, R2, WAPE for each prediction column, in one pass over the data."""
    y = F.col(label_col)
    aggs = [F.count("*").alias("rows"), F.var_pop(y).alias("_var"), F.sum(F.abs(y)).alias("_sum_y")]
    for p in pred_cols:
        err = F.col(p) - y
        aggs += [F.sum(err * err).alias(p + "__sse"), F.sum(F.abs(err)).alias(p + "__sae")]
    g = df.groupBy(*group_cols).agg(*aggs)
    out = None
    for p in pred_cols:
        t = g.select(
            *group_cols, F.lit(p).alias("model"), "rows",
            F.round(F.sqrt(F.col(p + "__sse") / F.col("rows")) / 1e3, 1).alias("RMSE_k_lbs"),
            F.round(F.col(p + "__sae") / F.col("rows") / 1e3, 1).alias("MAE_k_lbs"),
            F.round(1 - F.col(p + "__sse") / (F.col("_var") * F.col("rows")), 3).alias("R2"),
            F.round(F.col(p + "__sae") / F.col("_sum_y"), 3).alias("WAPE"),
            (F.col(p + "__sae") / F.col("_sum_y")).alias("WAPE_exact"),   # unrounded; use this for comparisons
        )
        out = t if out is None else out.unionByName(t)
    return out

def add_slices(df):
    """Stack the same rows 4 ways so one groupBy scores every slice."""
    return (df.withColumn("slice", F.lit("all routes"))
            .unionByName(df.filter("is_ups_lax").withColumn("slice", F.lit("UPS-LAX")))
            .unionByName(df.filter("is_fedex_lax").withColumn("slice", F.lit("FedEx-LAX")))
            .unionByName(df.filter("is_continuing").withColumn("slice", F.lit("continuing routes"))))

BASELINES = {"last_month": "wt_lag1", "same_month_last_year": "wt_lag12", "avg_12_months": "wt_avg12"}
scored = mr.filter(F.col("split").isin("validate", "test", "demo_2026"))
for name, col in BASELINES.items():
    scored = scored.withColumn(name, F.col(col))

baseline_scores = score(add_slices(scored), list(BASELINES), ["split", "slice"])
baseline_scores.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_baseline_scores")
spark.table("t100_baseline_scores").orderBy("split", "slice", "model").show(50, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to look for, and what goes to notebook 03
# MAGIC
# MAGIC - **UPS-LAX in validate (2024):** "last month" should beat "same month last year" by a lot, because the
# MAGIC   postal volume arrived and stayed. This is the "the model breaks when the business changes" story.
# MAGIC - **FedEx-LAX:** the mirror image. Old-pattern baselines overshoot as FedEx shrinks.
# MAGIC - **All routes:** expect high R2 for every baseline, because big routes stay big. That's why WAPE and the
# MAGIC   UPS/FedEx slices matter more than the overall R2.
# MAGIC
# MAGIC **Notebook 03 reads:** `t100_model_rows`, with `NUMERIC_CLUES`, `CATEGORY_CLUES`, `MARKET_CLUES` (copy the
# MAGIC lists above), filter `split` for train / validate / test, and reuse `score()` + `add_slices()` so model
# MAGIC scores line up with `t100_baseline_scores`.
# MAGIC
# MAGIC **Limit to say out loud:** this is a backtest, not a live tool. BTS publishes T-100 months late, so every
# MAGIC score means "if you had complete numbers for last month." A carrier would know its own numbers right away,
# MAGIC but not its competitors' (the airport-total clues), and BTS can revise old months.

