# Databricks notebook source
# MAGIC %md
# MAGIC # 03b - Score the frozen Oct 17 July 2026 forecast against real July data
# MAGIC
# MAGIC **Why this matters:** the 2025 test has been looked at across several runs. July 2026 has not been seen by
# MAGIC anyone working on the model. The forecast was saved on Oct 17 (`t100_forecast_jul2026_oct17`, frozen by
# MAGIC notebook 03 Step 0) before the July data was downloaded. Nothing here retrains or retunes anything.
# MAGIC
# MAGIC **Before running:**
# MAGIC 1. In a browser, download the newest BTS **28DS (T-100 Domestic Segment)** file that includes July 2026.
# MAGIC    (BTS blocks scripted downloads, so use the browser.) Optional: the newest **28IS** (international) file too;
# MAGIC    international data comes out about 3 months after domestic, so it may stop before July.
# MAGIC 2. Upload it (the .gz is fine) to the folders below. **Do not** put it in the main `domestic_segment/` folder:
# MAGIC    the training data must stay frozen at June 2026.
# MAGIC 3. Make sure notebook 03 Step 0 ran (the frozen table must exist).
# MAGIC
# MAGIC **Scoring rule (same zero rule as notebook 02):** a forecast route that flies in July -> its July weight; no
# MAGIC G/P row but the carrier filed something in July -> 0; carrier filed nothing in July -> left out.
# MAGIC If no international July data is loaded, only domestic routes are scored.
# MAGIC
# MAGIC **Output:** `t100_july2026_actuals`, `t100_july2026_check` (row level), `t100_july2026_scores`.

# COMMAND ----------

JULY_PATH = "/Volumes/workspace/default/t100_raw/july_check/"   # sub-folders: domestic_segment/ (+ optional international_segment/)
FROZEN = "t100_forecast_jul2026_oct17"
JULY_YEAR, JULY_MONTH = 2026, 7

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, LongType

S, I, L = StringType(), IntegerType(), LongType()
# Same 28-column segment layout as notebook 01.
segment_schema = StructType([
    StructField("year", I), StructField("month", I), StructField("origin", S), StructField("origin_city_id", S),
    StructField("origin_wac", S), StructField("origin_city", S), StructField("dest", S), StructField("dest_city_id", S),
    StructField("dest_wac", S), StructField("dest_city", S), StructField("carrier", S), StructField("carrier_entity", S),
    StructField("carrier_group", S), StructField("distance", I), StructField("service_class", S),
    StructField("aircraft_group", S), StructField("aircraft_type", S), StructField("aircraft_config", I),
    StructField("departures_performed", I), StructField("departures_scheduled", I), StructField("payload_lbs", L),
    StructField("seats", L), StructField("passengers", L), StructField("freight_lbs", L), StructField("mail_lbs", L),
    StructField("ramp_minutes", L), StructField("air_minutes", L), StructField("carrier_wac", S), StructField("_extra", S),
])

def read_folder(sub):
    try:
        df = (spark.read.option("sep", "|").option("header", "false").schema(segment_schema)
              .csv(JULY_PATH + sub).drop("_extra").filter(F.col("year").isNotNull()))
        df.limit(1).count()          # forces a read so a missing folder fails here
        return df
    except Exception as e:
        print(f"{sub}: not loaded ({str(e)[:120]})")
        return None

dom = read_folder("domestic_segment/")
intl = read_folder("international_segment/")
assert dom is not None, "upload the newest 28DS file to " + JULY_PATH + "domestic_segment/ first"
assert spark.catalog.tableExists(FROZEN), FROZEN + " is missing - run notebook 03 Step 0 first"

new = dom.withColumn("is_international", F.lit(0))
if intl is not None:
    new = new.unionByName(intl.withColumn("is_international", F.lit(1)))

print("months in the downloaded file(s):")
new.groupBy("is_international").agg(F.min(F.make_date("year", "month", F.lit(1))).alias("first"),
                                     F.max(F.make_date("year", "month", F.lit(1))).alias("last")).show()

jul = new.filter((F.col("year") == JULY_YEAR) & (F.col("month") == JULY_MONTH))
has_intl_july = jul.filter("is_international = 1").limit(1).count() > 0
print("July rows, domestic:", jul.filter("is_international = 0").count(), "| international July loaded:", has_intl_july)
assert jul.filter("is_international = 0").limit(1).count() > 0, "the domestic file has no July 2026 rows"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check 1 - Did BTS revise months we already had?
# MAGIC The new file repeats earlier 2026 months. If its totals differ from our June-frozen copy, BTS revised them.
# MAGIC Small differences are normal; note them as a data-vintage limit.

# COMMAND ----------

gp = lambda df: df.filter(F.col("service_class").isin("G", "P"))
wsum = lambda: F.sum(F.coalesce(F.col("freight_lbs"), F.lit(0)) + F.coalesce(F.col("mail_lbs"), F.lit(0)))
old_m = (gp(spark.table("t100_segment")).filter(~F.col("is_international") & (F.col("year") == JULY_YEAR))
         .groupBy("month").agg(wsum().alias("ours")))
new_m = (gp(new).filter((F.col("is_international") == 0) & (F.col("year") == JULY_YEAR) & (F.col("month") < JULY_MONTH))
         .groupBy("month").agg(wsum().alias("new_file")))
(old_m.join(new_m, "month", "inner")
 .withColumn("diff_pct", F.round((F.col("new_file") / F.col("ours") - 1) * 100, 3))
 .orderBy("month").show())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - July actuals and the frozen forecast, lined up

# COMMAND ----------

actual = (gp(jul).groupBy("carrier", "origin", "dest")
          .agg(wsum().cast("double").alias("july_actual_lbs"),
               F.max("is_international").alias("is_international")))
actual.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_july2026_actuals")
actual = spark.table("t100_july2026_actuals")
carriers_july = jul.select("carrier").distinct().withColumn("carrier_reports_july", F.lit(True))

june_info = (spark.table("t100_route_month").filter(F.col("month_start") == F.to_date(F.lit("2026-06-01")))
             .select("carrier", "origin", "dest", F.col("is_international").alias("june_intl")))
avg12 = spark.table("t100_forecast_rows").select("carrier", "origin", "dest", "wt_avg12")

fc = (spark.table(FROZEN)
      .join(june_info, ["carrier", "origin", "dest"], "left")
      .join(avg12, ["carrier", "origin", "dest"], "left")
      .join(actual.select("carrier", "origin", "dest", "july_actual_lbs"), ["carrier", "origin", "dest"], "left")
      .join(carriers_july, "carrier", "left"))
if not has_intl_july:
    fc = fc.filter(F.coalesce(F.col("june_intl"), F.lit(0)) == 0)

check = (fc.withColumn("outcome", F.when(F.col("july_actual_lbs").isNotNull(), "continues")
                                   .when(F.col("carrier_reports_july"), "route_stopped")
                                   .otherwise("carrier_not_reporting"))
           .withColumn("label", F.when(F.col("outcome") == "continues", F.col("july_actual_lbs"))
                                 .when(F.col("outcome") == "route_stopped", F.lit(0.0))))
check.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_july2026_check")
check = spark.table("t100_july2026_check")
check.groupBy("outcome").count().show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Scores (same formulas as notebooks 02 and 03, unrounded WAPE kept)

# COMMAND ----------

scored = check.filter(F.col("label").isNotNull())
model_name = scored.select("model").first()["model"] + " (Oct 17 frozen)"
long = (scored.select("carrier", "route", "is_ups_lax", "is_fedex_lax", "label",
                      F.lit(model_name).alias("model"), F.col("july_2026_forecast_lbs").alias("pred"))
        .unionByName(scored.select("carrier", "route", "is_ups_lax", "is_fedex_lax", "label",
                                   F.lit("last_month").alias("model"), F.col("june_2026_lbs").alias("pred")))
        .unionByName(scored.select("carrier", "route", "is_ups_lax", "is_fedex_lax", "label",
                                   F.lit("avg_12_months").alias("model"), F.coalesce("wt_avg12", F.lit(0.0)).alias("pred"))))
sl = (long.withColumn("slice", F.lit("all routes" if has_intl_july else "all domestic routes"))
      .unionByName(long.filter("is_ups_lax").withColumn("slice", F.lit("UPS-LAX")))
      .unionByName(long.filter("is_fedex_lax").withColumn("slice", F.lit("FedEx-LAX"))))
y, e = F.col("label"), F.col("pred") - F.col("label")
sc = (sl.groupBy("slice", "model")
      .agg(F.count("*").alias("rows"), F.var_pop(y).alias("_var"), F.sum(F.abs(y)).alias("_sum_y"),
           F.sum(e * e).alias("_sse"), F.sum(F.abs(e)).alias("_sae"))
      .select("slice", "model", "rows",
              F.round(F.sqrt(F.col("_sse") / F.col("rows")) / 1e3, 1).alias("RMSE_k_lbs"),
              F.round(F.col("_sae") / F.col("rows") / 1e3, 1).alias("MAE_k_lbs"),
              F.round(1 - F.col("_sse") / (F.col("_var") * F.col("rows")), 3).alias("R2"),
              (F.col("_sae") / F.col("_sum_y")).alias("WAPE_exact")))
lm = sc.filter(F.col("model") == "last_month").select("slice", F.col("WAPE_exact").alias("_lm"))
sc = (sc.join(lm, "slice").withColumn("vs_last_month", F.round((F.col("_lm") - F.col("WAPE_exact")) / F.col("_lm"), 4))
        .drop("_lm").withColumn("WAPE", F.round("WAPE_exact", 3)))
sc.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_july2026_scores")
(spark.table("t100_july2026_scores").drop("WAPE_exact")
 .orderBy("slice", F.when(F.col("model") == "last_month", 0).otherwise(1), "model").show(truncate=False))
# UPS-LAX / FedEx-LAX are only a handful of routes in one month: read them as a case study, not a stable score.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Case-study routes, June -> forecast -> actual (millions of lbs)

# COMMAND ----------

(check.filter("is_ups_lax OR is_fedex_lax")
 .select("carrier", "route", "outcome",
         F.round(F.col("june_2026_lbs") / 1e6, 2).alias("june_M"),
         F.round(F.col("july_2026_forecast_lbs") / 1e6, 2).alias("forecast_M"),
         F.round(F.col("label") / 1e6, 2).alias("actual_M"),
         F.round((F.col("july_2026_forecast_lbs") - F.col("label")) / 1e3, 0).alias("model_miss_k"),
         F.round((F.col("june_2026_lbs") - F.col("label")) / 1e3, 0).alias("last_month_miss_k"))
 .orderBy("carrier", F.desc("june_M")).show(50, truncate=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - July weight the forecast could not cover
# MAGIC Routes flying in July with no June row (new or restarting) had no forecast. This is the July version of
# MAGIC notebook 02 check 9f.

# COMMAND ----------

fc_keys = spark.table(FROZEN).select("carrier", "origin", "dest").withColumn("had_forecast", F.lit(True))
cov = actual.join(fc_keys, ["carrier", "origin", "dest"], "left")
if not has_intl_july:
    cov = cov.filter("is_international = 0")
(cov.withColumn("lax", (F.col("carrier").isin("5X", "FX") & ((F.col("origin") == "LAX") | (F.col("dest") == "LAX"))))
 .groupBy("lax")
 .agg(F.round(F.sum(F.when(F.col("had_forecast").isNull(), F.col("july_actual_lbs")).otherwise(0))
              / F.sum("july_actual_lbs") * 100, 2).alias("pct_july_weight_without_forecast"),
      F.sum(F.col("had_forecast").isNull().cast("int")).alias("routes_without_forecast"))
 .show())
