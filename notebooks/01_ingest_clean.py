# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Load and clean BTS T-100 data (three tables)
# MAGIC
# MAGIC | Table | BTS name | Folder | Columns |
# MAGIC |---|---|---|---|
# MAGIC | Domestic segment | Data Bank 28DS (`db28seg.dd...`) | `domestic_segment/` | 28 |
# MAGIC | International segment | Data Bank 28IS (`db28seg.fd...`) | `international_segment/` | 28 |
# MAGIC | Domestic market | Data Bank 28DM (`db28mkt.dd...`) | `domestic_market/` | 19 |
# MAGIC
# MAGIC What this notebook does:
# MAGIC 1. Reads the raw BTS files (pipe-separated).
# MAGIC 2. Gives every column a name and a type.
# MAGIC 3. Makes sure no month is counted twice when two files overlap.
# MAGIC 4. Runs checks, then saves two tables: `t100_segment` and `t100_market`.
# MAGIC
# MAGIC Segment = one row per carrier, route, aircraft type and service class **per month** (a monthly total, not one
# MAGIC flight: one row can hold 30 LAX -> SDF departures). It says what was carried and how much the planes could carry.
# MAGIC The data include foreign carriers on U.S. routes (e.g. CZ China Southern at LAX), and a box on LAX -> SDF -> JFK
# MAGIC is counted on both legs, so totals are pounds moved, not unique shipments.
# MAGIC Market = freight from where it was loaded to where it was unloaded under one flight number.
# MAGIC **Never add segment freight and market freight together.** That counts the same freight twice.

# COMMAND ----------

# CHANGE THIS to the folder that holds the three sub-folders of unzipped .asc files.
BASE_PATH = "/Volumes/workspace/default/t100_raw/"

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, LongType

S, I, L = StringType(), IntegerType(), LongType()

# The first 15 columns are the same in the segment and market files.
shared_cols = [
    StructField("year", I),                  # year of the data
    StructField("month", I),                 # month of the data
    StructField("origin", S),                # origin airport code (LAX)
    StructField("origin_city_id", S),        # BTS number for the origin city
    StructField("origin_wac", S),            # world area code of origin
    StructField("origin_city", S),           # origin city name
    StructField("dest", S),                  # destination airport code (SDF)
    StructField("dest_city_id", S),
    StructField("dest_wac", S),
    StructField("dest_city", S),
    StructField("carrier", S),               # carrier code (5X = UPS, FX = FedEx)
    StructField("carrier_entity", S),        # DOT entity code
    StructField("carrier_group", S),         # carrier size group
    StructField("distance", I),              # miles between the two airports
    StructField("service_class", S),         # F, G, L or P (G = scheduled all-cargo)
]

# Segment files: 28 real columns.
segment_schema = StructType(shared_cols + [
    StructField("aircraft_group", S),        # general aircraft category
    StructField("aircraft_type", S),         # 3-digit aircraft code (626 = Boeing 767-300)
    StructField("aircraft_config", I),       # 1 passenger, 2 cargo, 3 combo, 4 seaplane
    StructField("departures_performed", I),  # flights actually flown that month
    StructField("departures_scheduled", I),
    StructField("payload_lbs", L),           # pounds the planes could have carried
    StructField("seats", L),
    StructField("passengers", L),
    StructField("freight_lbs", L),           # pounds of freight carried
    StructField("mail_lbs", L),              # pounds of mail carried
    StructField("ramp_minutes", L),          # gate-to-gate minutes (block time)
    StructField("air_minutes", L),           # wheels-up to wheels-down minutes
    StructField("carrier_wac", S),           # world area code of the carrier
    StructField("_extra", S),                # empty: every line ends with a "|"
])

# Market files: 19 real columns. No aircraft, departures or payload.
market_schema = StructType(shared_cols + [
    StructField("passengers", L),
    StructField("freight_lbs", L),
    StructField("mail_lbs", L),
    StructField("carrier_wac", S),
    StructField("_extra", S),
])

# COMMAND ----------

def read_bts(folder, schema):
    """Read every BTS file in one folder, and count each month only once."""
    raw = (
        spark.read
        .option("sep", "|")
        .option("header", "false")
        .schema(schema)
        .csv(BASE_PATH + folder)
        .withColumn("source_file", F.lower(F.col("_metadata.file_name")))
        .drop("_extra")
        # The big archive files start with a header line ("year|month|...").
        # The monthly files do not. A header line cannot be read as a number,
        # so its year comes out blank. This removes it.
        .filter(F.col("year").isNotNull())
    )
    # The newest BTS file covers a rolling 12 months, so it repeats months that
    # are also in the yearly file. If a month is in two files, keep it from one
    # file only (the one whose name sorts last, which is the newer one).
    keep = (
        raw.select("year", "month", "source_file").distinct()
        .groupBy("year", "month")
        .agg(F.max("source_file").alias("source_file"))
    )
    out = raw.join(F.broadcast(keep), ["year", "month", "source_file"], "inner")
    print(folder, "| rows read:", raw.count(), "| rows kept:", out.count())
    # Show every month that sits in more than one file, and which file we kept. Check by eye that the kept file
    # is the newer one (the rule "name sorts last = newer" is an assumption, so it must be checked).
    (raw.select("year", "month", "source_file").distinct()
     .groupBy("year", "month")
     .agg(F.count("*").alias("n_files"), F.sort_array(F.collect_list("source_file")).alias("files"),
          F.max("source_file").alias("kept"))
     .filter("n_files > 1").orderBy("year", "month").show(50, truncate=False))
    return out

seg_dom = read_bts("domestic_segment/", segment_schema).withColumn("is_international", F.lit(False))
seg_int = read_bts("international_segment/", segment_schema).withColumn("is_international", F.lit(True))
mkt_dom = read_bts("domestic_market/", market_schema)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build the two tables
# MAGIC - `weight_lbs` = freight + mail. This is what we predict. UPS flies a lot
# MAGIC   of mail, so freight alone leaves out part of the load.
# MAGIC - `is_all_cargo` = the plane is in cargo setup. Only these rows are used
# MAGIC   for the "how full" math.
# MAGIC - `weight_util` = weight divided by what the planes could carry.

# COMMAND ----------

def add_common(df):
    return (
        df
        .withColumn("month_start", F.make_date("year", "month", F.lit(1)))
        .withColumn("route", F.concat_ws("-", "origin", "dest"))
        .withColumn("weight_lbs", F.col("freight_lbs") + F.col("mail_lbs"))
    )

segment = (
    add_common(seg_dom.unionByName(seg_int))
    .withColumn("is_all_cargo", F.col("aircraft_config") == 2)
    .withColumn(
        "weight_util",
        F.when(F.col("payload_lbs") > 0, F.col("weight_lbs") / F.col("payload_lbs")),
    )
)

market = add_common(mkt_dom)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Checks
# MAGIC Read these before trusting the tables.

# COMMAND ----------

# 1. Did every column read correctly? Blank counts should all be 0.
#    A big number here means the column order is wrong for one of the files.
seg_check = ["year", "month", "origin", "dest", "carrier", "distance",
             "aircraft_config", "departures_performed", "payload_lbs",
             "freight_lbs", "mail_lbs", "ramp_minutes"]
mkt_check = ["year", "month", "origin", "dest", "carrier", "distance",
             "passengers", "freight_lbs", "mail_lbs"]
segment.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in seg_check]).show(vertical=True)
market.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in mkt_check]).show(vertical=True)

# COMMAND ----------

# 2. Rows per year in each table. Look for missing years or a year that is
#    about double its neighbors (that would mean a month got counted twice).
(segment.groupBy("year")
 .agg(F.sum((~F.col("is_international")).cast("int")).alias("segment_domestic"),
      F.sum(F.col("is_international").cast("int")).alias("segment_international"))
 .join(market.groupBy("year").agg(F.count("*").alias("market_domestic")), "year", "full")
 .orderBy("year")
 .show(100))

# COMMAND ----------

# 3. How many segment rows carry weight, and how many are all-cargo?
segment.select(
    F.count("*").alias("rows"),
    F.sum((F.col("weight_lbs") > 0).cast("int")).alias("rows_with_weight"),
    F.sum(F.col("is_all_cargo").cast("int")).alias("all_cargo_rows"),
    F.sum((F.col("departures_performed") == 0).cast("int")).alias("rows_with_zero_departures"),
).show(vertical=True)

# COMMAND ----------

# 4. First year UPS (5X) and FedEx (FX) show up. All-cargo carriers are only
#    expected from October 2002, so this tells us how far back the case study goes.
(segment.filter(F.col("carrier").isin("5X", "FX"))
 .groupBy("carrier")
 .agg(F.min("month_start").alias("first_month"),
      F.max("month_start").alias("last_month"),
      F.count("*").alias("rows"))
 .show())

# COMMAND ----------

# 5. UPS and FedEx rows that touch LAX.
(segment
 .filter(F.col("carrier").isin("5X", "FX"))
 .filter((F.col("origin") == "LAX") | (F.col("dest") == "LAX"))
 .groupBy("carrier")
 .agg(F.count("*").alias("lax_rows"),
      F.sum("departures_performed").alias("departures"),
      F.round(F.sum("freight_lbs") / 1e6, 1).alias("freight_million_lbs"),
      F.round(F.sum("mail_lbs") / 1e6, 1).alias("mail_million_lbs"))
 .show())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save the cleaned tables

# COMMAND ----------

segment.write.mode("overwrite").saveAsTable("t100_segment")
market.write.mode("overwrite").saveAsTable("t100_market")
print("t100_segment rows:", spark.table("t100_segment").count())
print("t100_market rows:", spark.table("t100_market").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## First look: UPS out of LAX
# MAGIC Compare these numbers with what you see on the ramp.

# COMMAND ----------

t = spark.table("t100_segment")

(t.filter((F.col("carrier") == "5X") & (F.col("origin") == "LAX"))
 .groupBy("dest", "dest_city")
 .agg(F.sum("departures_performed").alias("departures"),
      F.round(F.sum("freight_lbs") / 1e6, 1).alias("freight_million_lbs"),
      F.round(F.sum("mail_lbs") / 1e6, 1).alias("mail_million_lbs"),
      F.round(F.sum("weight_lbs") / F.sum("departures_performed")).alias("lbs_per_departure"),
      F.round(F.sum("weight_lbs") / F.sum("payload_lbs") * 100, 1).alias("weight_util_pct"))
 .orderBy(F.desc("freight_million_lbs"))
 .show(20, truncate=False))

# COMMAND ----------

# Does segment weight match market weight on a nonstop route?
# For UPS LAX to Louisville the two should be close. A gap means some
# flights on this route make a stop.
seg_side = (t.filter((F.col("carrier") == "5X") & (F.col("route") == "LAX-SDF"))
            .groupBy("month_start").agg(F.sum("weight_lbs").alias("segment_lbs")))
mkt_side = (spark.table("t100_market")
            .filter((F.col("carrier") == "5X") & (F.col("route") == "LAX-SDF"))
            .groupBy("month_start").agg(F.sum("weight_lbs").alias("market_lbs")))
(seg_side.join(mkt_side, "month_start", "full")
 .withColumn("market_vs_segment_pct", F.round(F.col("market_lbs") / F.col("segment_lbs") * 100, 1))
 .orderBy("month_start")
 .show(500))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ad hoc LAX analysis (cells A-H)
# MAGIC Run after the tables are saved. These feed the handoff's findings tables and notebook 04.
# MAGIC Unless a cell says "G/P", it uses all service classes, so numbers can differ a little from notebook 02.

# COMMAND ----------

# Ad hoc LAX analysis (saved Oct 18; these fed the handoff's findings tables).
# A. UPS and FedEx departures out of LAX by year. All service classes.
#    flights_per_day = departures / (months x 30.4) = per CALENDAR day.
yearly = (spark.table("t100_segment")
  .filter(F.col("carrier").isin("5X", "FX") & (F.col("origin") == "LAX"))
  .groupBy("carrier", "year")
  .agg(F.countDistinct("month").alias("months"),
       F.sum("departures_performed").alias("departures"),
       F.round(F.sum("freight_lbs") / 1e6, 1).alias("freight_M_lbs"),
       F.round(F.sum("mail_lbs") / 1e6, 1).alias("mail_M_lbs"),
       F.round(F.sum("weight_lbs") / F.sum("payload_lbs") * 100, 1).alias("full_by_weight_pct"))
  .withColumn("flights_per_day", F.round(F.col("departures") / (F.col("months") * 30.4), 1))
  .orderBy("carrier", "year"))
yearly.show(100)

# COMMAND ----------

from pyspark.sql.window import Window

# B. Top 8 carriers leaving LAX per year, ranked by DEPARTURES (not pounds), cargo-configured planes only.
#    A carrier missing from a year's top 8 may still have flown LAX that year.
top = (spark.table("t100_segment")
  .filter((F.col("origin") == "LAX") & F.col("is_all_cargo") & F.col("year").between(2018, 2026))
  .groupBy("year", "carrier")
  .agg(F.sum("departures_performed").alias("departures"),
       F.round(F.sum("weight_lbs") / 1e6, 1).alias("weight_M_lbs"))
  .withColumn("rank", F.row_number().over(Window.partitionBy("year").orderBy(F.desc("departures"))))
  .filter("rank <= 8")
  .orderBy("year", "rank"))
top.show(100)

# COMMAND ----------

# C. Kalitta (KAQ) routes out of LAX. A route list shows where planes went, not who bought the space,
#    so it can't prove whose freight it was.
(spark.table("t100_segment")
 .filter((F.col("carrier") == "KAQ") & (F.col("origin") == "LAX"))
 .groupBy("year", "dest", "dest_city", "aircraft_type", "carrier_entity")
 .agg(F.sum("departures_performed").alias("departures"))
 .orderBy("year", F.desc("departures"))
 .show(50, truncate=False))

# COMMAND ----------

(spark.table("t100_segment")
 .filter((F.col("carrier") == "KAQ") & (F.col("origin") == "LAX") & F.col("year").between(2019, 2023))
 .groupBy("year", "dest", "dest_city")
 .agg(F.sum("departures_performed").alias("departures"),
      F.round(F.sum("weight_lbs") / 1e6, 1).alias("weight_M_lbs"))
 .withColumn("rank", F.row_number().over(Window.partitionBy("year").orderBy(F.desc("departures"))))
 .filter("rank <= 6")
 .orderBy("year", "rank")
 .show(50, truncate=False))

# COMMAND ----------

# D. UPS at LAX. All service classes.
#    UNITS: per WEEKDAY (monthly count / 21.7 assumed weekdays), not per calendar day like cell A.
#    "busiest_month" = the busiest MONTH's average per weekday, not the busiest single day.
#    Monthly totals can't show AM vs PM shifts or which planes stay overnight.
ups = spark.table("t100_segment").filter(F.col("carrier") == "5X")

# A. Planes per OPERATING day: arrivals (the AM planes) and departures.
#    Assumes UPS flies about 21.7 weekdays a month. Also shows the busiest month each year.
arr = ups.filter(F.col("dest") == "LAX").groupBy("year", "month").agg(F.sum("departures_performed").alias("arrivals"))
dep = ups.filter(F.col("origin") == "LAX").groupBy("year", "month").agg(F.sum("departures_performed").alias("departures"))
(arr.join(dep, ["year", "month"], "full").fillna(0)
 .groupBy("year")
 .agg(F.round(F.avg("arrivals") / 21.7, 1).alias("arrivals_per_weekday"),
      F.round(F.max("arrivals") / 21.7, 1).alias("arrivals_busiest_month"),
      F.round(F.avg("departures") / 21.7, 1).alias("departures_per_weekday"),
      F.round(F.max("departures") / 21.7, 1).alias("departures_busiest_month"))
 .filter("year >= 2005").orderBy("year").show(30))

# B. Where UPS planes ARRIVING at LAX came from, 2018-2026.
#    Short hops from Ontario would be extra planes on the ramp.
(ups.filter((F.col("dest") == "LAX") & F.col("year").between(2018, 2026))
 .groupBy("year", "origin", "origin_city")
 .agg(F.sum("departures_performed").alias("arrivals"))
 .orderBy("year", F.desc("arrivals"))
 .show(80, truncate=False))

# C. Other airlines flying LAX to/from UPS hubs (could be flying FOR UPS).
hubs = ["SDF", "ONT", "PHL", "RFD"]
(spark.table("t100_segment")
 .filter(F.col("is_all_cargo") & ~F.col("carrier").isin("5X", "FX") & F.col("year").between(2015, 2026)
         & (((F.col("origin") == "LAX") & F.col("dest").isin(hubs)) |
            ((F.col("dest") == "LAX") & F.col("origin").isin(hubs))))
 .groupBy("year", "carrier", "origin", "dest")
 .agg(F.sum("departures_performed").alias("flights"))
 .orderBy("year", F.desc("flights"))
 .show(80))

# COMMAND ----------

# E. UPS inbound to LAX by year (all service classes).
(spark.table("t100_segment")
 .filter((F.col("carrier") == "5X") & (F.col("dest") == "LAX") & (F.col("year") >= 2015))
 .groupBy("year")
 .agg(F.sum("departures_performed").alias("arrivals"),
      F.round(F.sum("freight_lbs") / 1e6, 1).alias("freight_in_M_lbs"),
      F.round(F.sum("mail_lbs") / 1e6, 1).alias("mail_in_M_lbs"),
      F.round(F.sum("weight_lbs") / F.sum("payload_lbs") * 100, 1).alias("full_by_weight_pct"))
 .orderBy("year")
 .show())

# COMMAND ----------

# F. UPS LAX -> SDF and LAX -> DFW in 2025-26 (G/P only). Source for "~91,400 lbs per flight" and
#    "92.8% vs 55.9% full by weight". Compare with cell "First look", which averages ALL years (70,394 lbs, 64.3%).
(spark.table("t100_segment")
 .filter((F.col("carrier") == "5X") & (F.col("origin") == "LAX") & F.col("dest").isin("SDF", "DFW")
         & F.col("service_class").isin("G", "P") & (F.col("year") >= 2025))
 .groupBy("dest")
 .agg(F.countDistinct("year", "month").alias("months"),
      F.sum("departures_performed").alias("departures"),
      F.round(F.sum("weight_lbs") / F.sum("departures_performed")).alias("lbs_per_departure"),
      F.round(F.sum("payload_lbs") / F.sum("departures_performed")).alias("payload_per_departure"),
      F.round(F.sum("weight_lbs") / F.sum("payload_lbs") * 100, 1).alias("full_by_weight_pct"))
 .orderBy("dest").show())

# COMMAND ----------

# G. LAWA cross-check numbers (UPS and FedEx at LAX, both directions, all service classes).
#    Source: LAWA airline market share reports (yearly totals, arrivals + departures, cargo in + out).
#    https://www.lawa.org/lawa-investor-relations/statistics-for-lax/market-share-statistics
#    LAWA reports cargo in short tons (2,000 lbs). Freight + mail tons, converted to lbs:
#      UPS   2021: 1,424 operations,  90.93M lbs.  2025: 2,054 operations, 139.85M lbs (33,317.5 + 36,606.7 tons).
#      FedEx 2021: 10,110 operations, 360,496 freight tons = 720.99M lbs.
#            2025: 5,854 operations, 223,204 freight tons = 446.41M lbs. (FedEx mail shows ~0 in LAWA and T-100.)
#    Only these yearly totals are compared, not every row.
lawa = spark.createDataFrame(
    [("5X", 2021, 1424, 90.93), ("5X", 2025, 2054, 139.85),
     ("FX", 2021, 10110, 720.99), ("FX", 2025, 5854, 446.41)],
    "carrier string, year int, lawa_operations int, lawa_cargo_M_lbs double")
(spark.table("t100_segment")
 .filter(F.col("carrier").isin("5X", "FX") & ((F.col("origin") == "LAX") | (F.col("dest") == "LAX"))
         & F.col("year").isin(2021, 2025))
 .groupBy("carrier", "year")
 .agg(F.sum("departures_performed").alias("t100_operations"),
      F.round(F.sum("weight_lbs") / 1e6, 2).alias("t100_cargo_M_lbs"))
 .join(lawa, ["carrier", "year"])
 .withColumn("ops_gap_pct", F.round((F.col("t100_operations") / F.col("lawa_operations") - 1) * 100, 2))
 .withColumn("cargo_gap_pct", F.round((F.col("t100_cargo_M_lbs") / F.col("lawa_cargo_M_lbs") - 1) * 100, 2))
 .select("carrier", "year", "t100_operations", "lawa_operations", "ops_gap_pct",
         "t100_cargo_M_lbs", "lawa_cargo_M_lbs", "cargo_gap_pct")
 .orderBy("carrier", "year").show())

# COMMAND ----------

# H. When did each carrier first fly out of LAX (G/P, unfiltered)? Checks claims like "3S new in 2026".
(spark.table("t100_segment")
 .filter((F.col("origin") == "LAX") & F.col("service_class").isin("G", "P") & F.col("carrier").isin("3S", "KAQ", "8C", "CZ"))
 .groupBy("carrier").agg(F.min("month_start").alias("first_month"), F.max("month_start").alias("last_month"),
                          F.sum("departures_performed").alias("departures"))
 .orderBy("first_month").show())
