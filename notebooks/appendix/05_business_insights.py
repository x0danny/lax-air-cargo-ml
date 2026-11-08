# Databricks notebook source
# MAGIC %md
# MAGIC # 05 - Business insights: Amazon Air, how full, ramp workload
# MAGIC
# MAGIC **Status (Nov 2026): written Oct 19, not part of the presentation.** Kept for reference only.
# MAGIC
# MAGIC **Input:** tables from notebooks 02 and 03 (`t100_route_month`, `t100_predictions`, `t100_forecast_jul2026`).
# MAGIC No model training here, so it runs in a few minutes.
# MAGIC
# MAGIC | Part | Question | Output table |
# MAGIC |---|---|---|
# MAGIC | A | How fast did Amazon-linked cargo airlines grow vs UPS and FedEx? | `t100_amazon_growth` |
# MAGIC | B | Can our weight forecast also tell you how full next month's planes will be? | `t100_fullness_scores` |
# MAGIC | C | What does the ramp workload look like at UPS LAX: planes and pounds per day, busy months, July forecast? | `t100_ups_lax_workload` |
# MAGIC
# MAGIC All weights are service class G/P (all-cargo planes), from `t100_route_month`.

# COMMAND ----------

from pyspark.sql import functions as F

rm = spark.table("t100_route_month").withColumn("yr", F.year("month_start"))
M = 1e6

def lax(c):
    return (F.col("carrier") == c) & ((F.col("origin") == "LAX") | (F.col("dest") == "LAX"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part A - Amazon Air vs UPS vs FedEx
# MAGIC
# MAGIC **Big honest limit first:** Amazon doesn't fly under its own BTS code. It hires contract airlines (ATI 8C, ABX,
# MAGIC Atlas 5Y, Southern 9S, Sun Country SY), and those same airlines also fly for DHL, the military and others.
# MAGIC So we use a **proxy**: flights by those airlines that touch a known Amazon air hub (CVG Cincinnati main hub,
# MAGIC AFW Fort Worth, SBD San Bernardino, LAL Lakeland). That catches most Amazon network flying and leaves out most
# MAGIC DHL flying (DHL's hub is also at CVG, so some DHL weight still gets in). Call it **"Amazon-linked"**, never "Amazon".
# MAGIC
# MAGIC Ramp version: it's like counting trucks at the Amazon dock to guess Amazon's volume. Close, but some trucks
# MAGIC at that dock belong to someone else.

# COMMAND ----------

AMZ_CARRIERS = ["8C", "ABX", "GB", "5Y", "9S", "SY"]   # both BTS spellings of ABX kept; codes not in the data are ignored
AMZ_HUBS = ["CVG", "AFW", "SBD", "LAL"]

print("Amazon-linked carrier codes found in the data:")
(rm.filter(F.col("carrier").isin(AMZ_CARRIERS)).groupBy("carrier")
 .agg(F.min("month_start").alias("first"), F.max("month_start").alias("last"),
      F.round(F.sum("weight_lbs") / 1e9, 2).alias("all_years_B_lbs"))
 .orderBy("carrier").show())

group = (F.when(F.col("carrier") == "5X", "UPS")
          .when(F.col("carrier") == "FX", "FedEx")
          .when(F.col("carrier").isin(AMZ_CARRIERS) &
                (F.col("origin").isin(AMZ_HUBS) | F.col("dest").isin(AMZ_HUBS)), "Amazon-linked")
          .otherwise("Other"))
g = rm.withColumn("grp", group).filter(F.col("yr") >= 2012)

yearly = (g.groupBy("yr").pivot("grp", ["UPS", "FedEx", "Amazon-linked", "Other"])
          .agg(F.round(F.sum("weight_lbs") / 1e9, 2)).fillna(0)
          .join(g.groupBy("yr").agg(F.countDistinct("month_start").alias("months")), "yr")
          .orderBy("yr"))
yearly.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_amazon_growth")
print("National all-cargo weight, billions of lbs per year (2026 = Jan-Jun only, see 'months'):")
spark.table("t100_amazon_growth").show(20)

# COMMAND ----------

# Same thing as departures (flights), and Amazon-linked share of the three-way total.
(g.filter(F.col("grp") != "Other")
 .groupBy("yr").pivot("grp", ["UPS", "FedEx", "Amazon-linked"]).agg(F.sum("departures")).fillna(0)
 .withColumn("amazon_share_of_3_pct",
             F.round(F.col("Amazon-linked") / (F.col("UPS") + F.col("FedEx") + F.col("Amazon-linked")) * 100, 1))
 .orderBy("yr").show(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Southern California: LAX vs ONT vs SBD
# MAGIC Where does each group fly in SoCal? UPS's big SoCal hub is ONT; Amazon's regional air hub is SBD; LAX is a
# MAGIC station for both UPS and FedEx. Weight = in + out at that airport, millions of lbs.

# COMMAND ----------

socal = ["LAX", "ONT", "SBD"]
ends = (g.filter(F.col("origin").isin(socal)).withColumn("airport", F.col("origin"))
        .unionByName(g.filter(F.col("dest").isin(socal)).withColumn("airport", F.col("dest"))))
(ends.filter((F.col("grp") != "Other") & (F.col("yr") >= 2016))
 .groupBy("airport", "yr").pivot("grp", ["UPS", "FedEx", "Amazon-linked"])
 .agg(F.round(F.sum("weight_lbs") / M, 1)).fillna(0)
 .orderBy("airport", "yr").show(40))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part B - Can the forecast tell you how full the planes will be?
# MAGIC
# MAGIC "How full" = weight / what the planes could carry (payload). For next month we don't know the payload yet, so
# MAGIC the forecast assumes **the same planes as this month**:
# MAGIC
# MAGIC - **Forecast fullness** = forecast weight / this month's payload
# MAGIC - **"Same as last month" fullness** = this month's fullness
# MAGIC - **Actual fullness** = next month's weight / next month's payload
# MAGIC
# MAGIC Scored on 2025 (test), continuing routes only (both months must have flights). The miss is in
# MAGIC **percentage points**: forecast 90% full, actual 93% = a 3-point miss.
# MAGIC
# MAGIC Honest limit: if UPS adds a flight next month, payload jumps and fullness drops, and no weight forecast can see
# MAGIC that. Part of the miss here is schedule change, not weight error.

# COMMAND ----------

pred = spark.table("t100_predictions").filter(F.col("model").isin("Random Forest", "last_month")
                                               & (F.col("split") == "test") & F.col("is_continuing"))
cap = rm.select("carrier", "origin", "dest", "month_start", F.col("payload_lbs").cast("double").alias("pay"))
full = (pred
        .join(cap.withColumnRenamed("month_start", "feature_month").withColumnRenamed("pay", "pay_now"),
              ["carrier", "origin", "dest", "feature_month"], "inner")
        .join(cap.withColumnRenamed("month_start", "label_month").withColumnRenamed("pay", "pay_next"),
              ["carrier", "origin", "dest", "label_month"], "inner")
        .filter((F.col("pay_now") > 0) & (F.col("pay_next") > 0))
        .withColumn("util_forecast", F.col("pred") / F.col("pay_now") * 100)
        .withColumn("util_actual", F.col("label") / F.col("pay_next") * 100)
        .withColumn("miss_pts", F.abs(F.col("util_forecast") - F.col("util_actual"))))
sl = (full.withColumn("slice", F.lit("all routes"))
      .unionByName(full.filter("is_ups_lax").withColumn("slice", F.lit("UPS-LAX")))
      .unionByName(full.filter("is_fedex_lax").withColumn("slice", F.lit("FedEx-LAX"))))
fs = (sl.groupBy("slice", "model")
      .agg(F.count("*").alias("rows"),
           F.round(F.avg("miss_pts"), 2).alias("avg_miss_pts"),
           F.round(F.expr("percentile_approx(miss_pts, 0.5)"), 2).alias("median_miss_pts"),
           F.round(F.avg((F.col("miss_pts") <= 5).cast("int")) * 100, 1).alias("pct_within_5_pts"))
      .orderBy("slice", "model"))
fs.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_fullness_scores")
spark.table("t100_fullness_scores").show(truncate=False)

# COMMAND ----------

# How much of the miss is schedule change? Split rows into "same payload next month (within 5%)" vs "payload changed".
(sl.filter(F.col("slice") == "UPS-LAX")
 .withColumn("planes", F.when(F.abs(F.col("pay_next") / F.col("pay_now") - 1) <= 0.05, "same capacity (+/-5%)")
                        .otherwise("capacity changed"))
 .groupBy("planes", "model").agg(F.count("*").alias("rows"), F.round(F.avg("miss_pts"), 2).alias("avg_miss_pts"))
 .orderBy("planes", "model").show(truncate=False))

# COMMAND ----------

# UPS LAX -> SDF, 2025 month by month: forecast fullness vs actual.
(full.filter((F.col("carrier") == "5X") & (F.col("route") == "LAX-SDF"))
 .groupBy("label_month").pivot("model", ["Random Forest", "last_month"]).agg(F.round(F.first("util_forecast"), 1))
 .join(full.filter((F.col("carrier") == "5X") & (F.col("route") == "LAX-SDF"))
       .groupBy("label_month").agg(F.round(F.first("util_actual"), 1).alias("actual_pct")), "label_month")
 .orderBy("label_month").show(12))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part C - UPS LAX ramp workload
# MAGIC
# MAGIC Monthly totals turned into "a normal day". Two units, both shown so nobody mixes them up:
# MAGIC **per weekday** (monthly / 21.7, closer to how a ramp runs) and **per calendar day** (monthly / days in month).
# MAGIC Planes = arrivals + departures at LAX. Pounds = loaded out + unloaded in. Monthly data can't show AM vs PM.
# MAGIC
# MAGIC **Nov 6 scope note:** "per weekday" numbers are NOT used in the presentation (they divide by an assumed 21.7
# MAGIC weekdays). Use monthly arrivals instead.

# COMMAND ----------

ups = rm.filter(lax("5X"))
wk = (ups.groupBy("month_start", "yr")
      .agg(F.sum(F.when(F.col("dest") == "LAX", F.col("departures"))).alias("arrivals"),
           F.sum(F.when(F.col("origin") == "LAX", F.col("departures"))).alias("departures"),
           F.sum(F.when(F.col("origin") == "LAX", F.col("weight_lbs"))).alias("lbs_out"),
           F.sum(F.when(F.col("dest") == "LAX", F.col("weight_lbs"))).alias("lbs_in"))
      .fillna(0)
      .withColumn("days", F.dayofmonth(F.last_day("month_start")))
      .withColumn("planes_per_weekday", F.round((F.col("arrivals") + F.col("departures")) / 21.7, 1))
      .withColumn("lbs_per_weekday_k", F.round((F.col("lbs_out") + F.col("lbs_in")) / 21.7 / 1e3, 0))
      .withColumn("lbs_per_calendar_day_k", F.round((F.col("lbs_out") + F.col("lbs_in")) / F.col("days") / 1e3, 0)))
wk.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("t100_ups_lax_workload")
wk = spark.table("t100_ups_lax_workload")

print("By year: average month, and the busiest month")
(wk.filter(F.col("yr") >= 2018).groupBy("yr")
 .agg(F.round(F.avg("planes_per_weekday"), 1).alias("planes_per_weekday_avg"),
      F.max("planes_per_weekday").alias("planes_per_weekday_busiest_month"),
      F.round(F.avg("lbs_per_weekday_k"), 0).alias("k_lbs_per_weekday_avg"),
      F.max("lbs_per_weekday_k").alias("k_lbs_per_weekday_busiest_month"))
 .orderBy("yr").show())

# COMMAND ----------

# Season pattern: how each calendar month compares with an average month, 2025 only (the post-change level),
# and 2018-2023 (old level) side by side. 1.10 = 10% busier than an average month.
def season(y0, y1, name):
    base = wk.filter(F.col("yr").between(y0, y1)).withColumn("lbs", F.col("lbs_out") + F.col("lbs_in"))
    yr_avg = base.groupBy("yr").agg(F.avg("lbs").alias("yr_avg"))
    return (base.join(yr_avg, "yr").withColumn("idx", F.col("lbs") / F.col("yr_avg"))
            .groupBy(F.month("month_start").alias("month")).agg(F.round(F.avg("idx"), 2).alias(name)))
season(2018, 2023, "index_2018_2023").join(season(2025, 2025, "index_2025"), "month").orderBy("month").show(12)

# COMMAND ----------

# July 2026 forecast as workload (UPS LAX routes). Planes assume June's flight count (same-schedule scenario).
fc = spark.table("t100_forecast_jul2026").filter("is_ups_lax")
june = rm.filter(lax("5X") & (F.col("month_start") == F.to_date(F.lit("2026-06-01")))) \
         .select("carrier", "origin", "dest", F.col("departures").alias("june_flights"))
j = fc.join(june, ["carrier", "origin", "dest"], "left").fillna(0, subset=["june_flights"])
j.select("route", F.round(F.col("june_2026_lbs") / M, 2).alias("june_M"),
         F.round(F.col("july_2026_forecast_lbs") / M, 2).alias("july_fc_M"), "june_flights",
         F.round(F.col("july_2026_forecast_lbs") / F.when(F.col("june_flights") > 0, F.col("june_flights")) / 1e3, 1)
          .alias("k_lbs_per_flight_if_same_flights")) \
 .orderBy(F.desc("july_fc_M")).show(truncate=False)
tot = j.agg(F.sum("july_2026_forecast_lbs").alias("lbs"), F.sum("june_flights").alias("flights")).first()
print(f"July 2026 forecast, all UPS LAX routes: {tot['lbs']/M:.2f}M lbs "
      f"= ~{tot['lbs']/21.7/1e3:,.0f}k lbs per weekday, ~{tot['flights']/21.7:.1f} planes per weekday if June's schedule holds")
