# Databricks notebook source
# MAGIC %md
# MAGIC # 06 - Form 41 cost layer: what the UPS and FedEx LAX flights cost
# MAGIC
# MAGIC **What this adds:** notebooks 01-03e predict **pounds**. This notebook turns pounds into **dollars**, using what
# MAGIC UPS and FedEx report to the DOT about what each aircraft type costs them to fly (Form 41, Schedule P-5.2).
# MAGIC No model training here. It runs in a few minutes.
# MAGIC
# MAGIC | Part | Question | Output table |
# MAGIC |---|---|---|
# MAGIC | A | Load the raw Form 41 files and pull out P-5.2 | `form41_p52` |
# MAGIC | B | Do the Form 41 numbers check out? (entity codes, quarters, totals, fuel price, hours vs T-100) | (checks only) |
# MAGIC | C | Cost per flight hour for each carrier + aircraft type + quarter | `form41_cost_per_hour` |
# MAGIC | D | ESTIMATED cost of each UPS/FedEx LAX route per month, per pound, and for unused weight capacity | `lax_route_cost_month` |
# MAGIC | E | Forecast miss weighted by estimated cost (Random Forest per seed, last month, 12-month average) | `lax_forecast_miss_dollars` |
# MAGIC
# MAGIC **Ramp version:** T-100 tells you how many pounds went out on LAX -> SDF and how long the planes were in the
# MAGIC air (it does not count cans). Form 41 tells you what an airborne hour of a 767 costs UPS on average.
# MAGIC Airborne hours on the route x cost per hour = estimated cost of the route. Divide by pounds = cost per pound.
# MAGIC
# MAGIC ### The raw files
# MAGIC BTS archive "db10" files (`db10.201801.201912.asc` ... `db10.202401.202512.asc`), 2018-2025, pipe-separated,
# MAGIC **no header line**. Each line is one number: one carrier entity, one schedule, one quarter, one account, one
# MAGIC aircraft type. The files hold every Form 41 schedule (balance sheet B-1, P-1.2, P-5.1, P-5.2, P-6, P-7);
# MAGIC we keep only P-5.2 = "aircraft operating expenses by aircraft type" for big carriers.
# MAGIC
# MAGIC | Col | Name here | Example | Meaning |
# MAGIC |---|---|---|---|
# MAGIC | 1 | `carrier_entity` | 06910 | DOT entity code. **Same code as `carrier_entity` in T-100**, so they join directly. |
# MAGIC | 2 | `sched_type` | P | B = balance sheet, P = profit & loss |
# MAGIC | 3 | `sched_num` | 05 | 05 = schedule P-5 |
# MAGIC | 4 | `sched_sub` | 2 | 2 = P-5.2 (big carriers), 1 = P-5.1 (small carriers) |
# MAGIC | 5 | `year` | 2025 | |
# MAGIC | 6 | `qtr_end_month` | 12 | 03, 06, 09, 12 = quarter 1-4 |
# MAGIC | 7 | `rec_code` | 2 | not used |
# MAGIC | 8 | `account` | 70989 | the line item (see table below) |
# MAGIC | 10 | `aircraft_code` | 6262 | 3-digit aircraft type + 1-digit config. 626 = Boeing 767-300, 2 = cargo. 9999 = all types total |
# MAGIC | 12 | `value` | 416895816 | dollars (or hours / days / gallons for the Z accounts) |
# MAGIC
# MAGIC ### Entities found (decoded from the fleets in the files on Oct 22, 2026)
# MAGIC | Carrier | Domestic entity | International entities | Fleet in P-5.2 |
# MAGIC |---|---|---|---|
# MAGIC | UPS (5X) | 06910 | 16911, 16912, 16913 | 757, 767, A300, MD-11, 747-400, 747-8 |
# MAGIC | FedEx (FX) | 06200 | 16195, 16196, 16197 | Cessna 208, ATR, 757, 767, 777F, A300, A310, DC-10/MD-10, MD-11 |
# MAGIC
# MAGIC Step B prints the entity codes that T-100 uses for UPS and FedEx, so this is checked, not assumed.

# COMMAND ----------

# CHANGE THIS to the folder that holds the four db10 .asc files (unzipped, names unchanged).
FORM41_PATH = "/Volumes/workspace/default/form41_raw/"

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import StructType, StructField, StringType

S = StringType()
M = 1e6

# The P-5.2 accounts we use. Dollar accounts are quarterly totals for one carrier entity + aircraft type.
ACCOUNTS = {
    "51230": "pilots_usd",          # pilot and copilot pay
    "51451": "fuel_usd",            # aircraft fuel
    "51470": "rentals_usd",         # aircraft rentals / leases
    "51990": "flying_ops_usd",      # total flying operations (crew + fuel + rentals + insurance + other)
    "52990": "maintenance_usd",     # total direct maintenance (labor + parts + outside repairs + burden)
    "70751": "depreciation_usd",    # depreciation of the aircraft
    "70989": "total_cost_usd",      # TOTAL aircraft operating expenses = flying ops + maintenance + depreciation
    "Z6500": "hours",               # airborne hours, takeoff to touchdown (BTS definition)
    "Z8100": "aircraft_days",       # aircraft days assigned to service (about "planes x days in the quarter")
    "Z9210": "fuel_gallons",        # gallons of fuel used
}
COST_COLS = [v for k, v in ACCOUNTS.items() if v.endswith("_usd")]
STAT_COLS = ["hours", "aircraft_days", "fuel_gallons"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part A - Load the raw files and pull out P-5.2

# COMMAND ----------

schema = StructType([StructField(n, S) for n in [
    "carrier_entity", "sched_type", "sched_num", "sched_sub", "year", "qtr_end_month", "rec_code",
    "account", "_blank9", "aircraft_code", "_blank11", "value"]])

raw = (spark.read.option("sep", "|").option("header", "false").schema(schema).csv(FORM41_PATH)
       .withColumn("source_file", F.col("_metadata.file_name"))
       .select(*[F.trim(F.col(c)).alias(c) for c in schema.fieldNames() if not c.startswith("_blank")], "source_file"))

print("raw Form 41 lines by file:")
raw.groupBy("source_file").agg(F.count("*").alias("lines"), F.min("year").alias("from"), F.max("year").alias("to")) \
   .orderBy("source_file").show(truncate=False)

p52_long = (raw
    .filter((F.col("sched_type") == "P") & (F.col("sched_num") == "05") & (F.col("sched_sub") == "2"))
    .filter(F.col("account").isin(list(ACCOUNTS.keys())))
    .withColumn("year", F.col("year").cast("int"))
    .withColumn("quarter", (F.col("qtr_end_month").cast("int") / 3).cast("int"))
    # 4 lines in the files say the text "NULL" instead of a number (checked Oct 22: entity 16884, an MD-11
    # carrier that is not UPS or FedEx, 2021 Q1 hours/days/gallons; plus one balance-sheet line we don't use).
    # try_cast turns them into blanks instead of crashing. Blank hours then fail the 200-hour rule in Part C.
    .withColumn("value", F.expr("try_cast(value AS DOUBLE)"))
    .withColumn("field", F.col("account")))

# Some quarters list the same account twice (a correction line). Add them up, same as BTS does.
p52_all = (p52_long.groupBy("carrier_entity", "year", "quarter", "aircraft_code")
           .pivot("field", list(ACCOUNTS.keys())).agg(F.sum("value")))
for code, name in ACCOUNTS.items():
    p52_all = p52_all.withColumnRenamed(code, name)
p52_all = p52_all.fillna(0, subset=list(ACCOUNTS.values()))

# Split the "9999 = all types" total rows from the per-aircraft rows.
p52_totals = p52_all.filter(F.col("aircraft_code") == "9999")
p52 = (p52_all.filter(~F.col("aircraft_code").isin("9999", "0000"))
       .withColumn("aircraft_type", F.substring("aircraft_code", 1, 3))
       .withColumn("aircraft_config", F.substring("aircraft_code", 4, 1).cast("int")))

p52.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("form41_p52")
p52 = spark.table("form41_p52")
print("form41_p52 rows (carrier entity x quarter x aircraft type):", p52.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part B - Checks (read these before trusting any dollar number)

# COMMAND ----------

# B1. Which entity codes does T-100 use for UPS (5X) and FedEx (FX)? These must be in Form 41 too.
seg = spark.table("t100_segment")
t100_ent = (seg.filter(F.col("carrier").isin("5X", "FX") & (F.col("year") >= 2018))
            .withColumn("carrier_entity", F.lpad(F.trim(F.col("carrier_entity")), 5, "0"))
            .groupBy("carrier", "carrier_entity")
            .agg(F.sum("departures_performed").alias("departures_2018_on"))
            .orderBy("carrier", F.desc("departures_2018_on")))
f41_ent = p52.select("carrier_entity").distinct().withColumn("in_form41", F.lit(True))
ent_check = t100_ent.join(f41_ent, "carrier_entity", "left").fillna(False, subset=["in_form41"])
ent_check.show(truncate=False)
missing = ent_check.filter(~F.col("in_form41")).collect()
assert not missing, f"T-100 uses entity codes that are not in Form 41: {missing} - stop and look"
print("every UPS/FedEx entity code in T-100 (2018+) is also in Form 41")

# COMMAND ----------

# B2. Every quarter 2018-2025 is there for the four entities that matter most.
KEY_ENT = {"06910": "UPS domestic", "06200": "FedEx domestic"}
qcount = (p52.filter(F.col("carrier_entity").isin(list(KEY_ENT.keys())))
          .groupBy("carrier_entity").agg(F.countDistinct("year", "quarter").alias("quarters"),
                                         F.min("year").alias("from"), F.max("year").alias("to")))
qcount.show()
assert all(r["quarters"] == 32 for r in qcount.collect()), "a quarter is missing - stop and look"
print("UPS and FedEx domestic: all 32 quarters (2018 Q1 - 2025 Q4) present")

# COMMAND ----------

# B3. Per-aircraft rows must add up to the carrier's own "all types" (9999) row. Shows the biggest gap found.
type_sum = p52.groupBy("carrier_entity", "year", "quarter").agg(F.sum("total_cost_usd").alias("sum_types"))
gap = (type_sum.join(p52_totals.select("carrier_entity", "year", "quarter", F.col("total_cost_usd").alias("total_9999")),
                     ["carrier_entity", "year", "quarter"])
       .withColumn("gap_usd", F.abs(F.col("sum_types") - F.col("total_9999"))))
worst = gap.filter(F.col("carrier_entity").isin(list(KEY_ENT.keys()))).agg(F.max("gap_usd")).first()[0]
print(f"largest gap between aircraft rows and the 9999 total (UPS/FedEx domestic): ${worst:,.0f}")
assert worst < 1e4, "aircraft rows don't add up to the carrier total - stop and look"

# B4. Total cost = flying ops + maintenance + depreciation/amortization. Off by more than 1%? Show it.
#     (Depreciation has a few small sub-accounts we don't pull, so a tiny gap is normal.)
parts = (p52.filter(F.col("carrier_entity").isin(list(KEY_ENT.keys())) & (F.col("total_cost_usd") > 0))
         .withColumn("parts", F.col("flying_ops_usd") + F.col("maintenance_usd") + F.col("depreciation_usd"))
         .withColumn("share_explained", F.col("parts") / F.col("total_cost_usd")))
parts.agg(F.round(F.min("share_explained"), 3).alias("min"), F.round(F.expr("percentile_approx(share_explained,0.5)"), 3).alias("median"),
          F.round(F.max("share_explained"), 3).alias("max")).show()

# B5. Fuel price sanity check: fuel dollars / fuel gallons should be a real jet fuel price ($1.50-$4.50/gal).
(p52.filter(F.col("carrier_entity").isin(list(KEY_ENT.keys())) & (F.col("fuel_gallons") > 0))
 .groupBy("carrier_entity", "year")
 .agg(F.round(F.sum("fuel_usd") / F.sum("fuel_gallons"), 2).alias("usd_per_gallon"))
 .groupBy("year").pivot("carrier_entity", list(KEY_ENT.keys())).agg(F.first("usd_per_gallon"))
 .withColumnRenamed("06910", "UPS_usd_per_gal").withColumnRenamed("06200", "FedEx_usd_per_gal")
 .orderBy("year").show())

# COMMAND ----------

# MAGIC %md
# MAGIC ### B6. Hours: Form 41 vs T-100 (a diagnostic, not a decision)
# MAGIC BTS defines P-5.2 account Z6500 as **airborne hours (takeoff to touchdown)**. So Part D always uses T-100
# MAGIC `air_minutes` (wheels up to wheels down), never `ramp_minutes` (gate to gate). That is set by the definition.
# MAGIC
# MAGIC This cell only checks that the two sources roughly agree: add up **all** T-100 flying (every route, every
# MAGIC service class) for each entity + aircraft + quarter and compare with Form 41 hours. A ratio near 1.00 means
# MAGIC the join and units line up. A ratio far from 1.00 for one aircraft means stop and look at that aircraft.
# MAGIC Block hours are printed next to it only for comparison.

# COMMAND ----------

def seg_keyed(df):
    return (df.withColumn("carrier_entity", F.lpad(F.trim(F.col("carrier_entity")), 5, "0"))
              .withColumn("aircraft_code", F.concat(F.lpad(F.trim(F.col("aircraft_type")), 3, "0"),
                                                    F.col("aircraft_config").cast("string")))
              .withColumn("quarter", ((F.col("month") - 1) / 3).cast("int") + 1))

t100_hours = (seg_keyed(seg.filter(F.col("carrier").isin("5X", "FX") & F.col("year").between(2018, 2025)))
              .groupBy("carrier_entity", "aircraft_code", "year", "quarter")
              .agg((F.sum("ramp_minutes") / 60).alias("t100_block_hours"),
                   (F.sum("air_minutes") / 60).alias("t100_air_hours")))
hcmp = (t100_hours.join(p52.select("carrier_entity", "aircraft_code", "year", "quarter", "hours"),
                        ["carrier_entity", "aircraft_code", "year", "quarter"])
        .filter(F.col("hours") > 0))
hratio = hcmp.agg((F.sum("t100_block_hours") / F.sum("hours")).alias("block_vs_form41"),
                  (F.sum("t100_air_hours") / F.sum("hours")).alias("air_vs_form41"),
                  F.count("*").alias("matched_rows")).first()
print(f"T-100 block hours / Form 41 hours   = {hratio['block_vs_form41']:.3f}")
print(f"T-100 airborne hours / Form 41 hours = {hratio['air_vs_form41']:.3f}   ({hratio['matched_rows']} matched rows)")

# Fixed by the BTS definition of Z6500 (airborne hours), not by which ratio is closer.
T100_MIN_COL = "air_minutes"
print(f"--> Part D uses T-100 `{T100_MIN_COL}` (airborne), matching the BTS definition of Form 41 Z6500.")
# The overall ratio includes INTERNATIONAL entities (16xxx). T-100 only sees flights that touch the U.S., so their
# foreign-to-foreign flying (e.g. inside Asia or Europe) is in Form 41 but not in T-100. That pulls the overall
# ratio down (first run, Oct 22: 0.84 overall). The fair test is the DOMESTIC entities, where T-100 sees everything.
dom = hcmp.filter(F.col("carrier_entity").isin(list(KEY_ENT.keys()))).groupBy("carrier_entity").agg(
    F.round(F.sum("t100_air_hours") / F.sum("hours"), 3).alias("air_ratio"),
    F.round(F.sum("t100_block_hours") / F.sum("hours"), 3).alias("block_ratio"))
dom.show()
for r in dom.collect():
    if not 0.85 <= r["air_ratio"] <= 1.15:
        print(f"!! WARNING: domestic entity {r['carrier_entity']} airborne ratio {r['air_ratio']} is >15% off. Stop and look.")
# First run (Oct 22): UPS 06910 airborne ratio 1.01 on every aircraft type; block ratio 1.11-1.19.
# That matches the BTS definition (Z6500 = airborne hours) with data, not just the definition.
# The low international ratios (0.04-0.73) are PLAUSIBLY because T-100 only covers flights touching the U.S.;
# that explanation is not reconciled flight by flight. LAX cost estimates use domestic rates almost entirely.

# Same check per carrier + aircraft, so one odd aircraft can't hide inside the total.
UPS_ENT = ["06910", "16911", "16912", "16913"]
(hcmp.withColumn("carrier", F.when(F.col("carrier_entity").isin(UPS_ENT), "UPS").otherwise("FedEx"))
 .groupBy("carrier", "carrier_entity", "aircraft_code")
 .agg(F.round(F.sum("t100_block_hours") / F.sum("hours"), 2).alias("block_ratio"),
      F.round(F.sum("t100_air_hours") / F.sum("hours"), 2).alias("air_ratio"),
      F.round(F.sum("hours") / 1e3, 0).alias("form41_k_hours"))
 .orderBy("carrier_entity", F.desc("form41_k_hours")).show(60))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part C - Cost per flight hour
# MAGIC One number per carrier entity + aircraft type + quarter: **total aircraft operating cost / hours**.
# MAGIC Includes crew, fuel, maintenance, aircraft rent and depreciation. It does **not** include ramp handling,
# MAGIC landing fees, sorting, trucks or overhead (those are on other Form 41 schedules). So it is the cost to **fly**
# MAGIC the plane, not the full cost of moving a box.

# COMMAND ----------

# Guard: a quarter where a type barely flew (being retired, parked) gives a crazy rate. Example found on Oct 22:
# FedEx DC-10/MD-10, 2023 = $570,400 per hour, because the cost of parking it was spread over very few hours.
# Rates from quarters under MIN_HOURS are not used; Part D lists any LAX flying that loses its rate this way.
MIN_HOURS = 200
print(f"entity+aircraft+quarter rows dropped for < {MIN_HOURS} hours (UPS/FedEx domestic):")
(p52.filter(F.col("carrier_entity").isin(list(KEY_ENT.keys())) & (F.col("hours") > 0) & (F.col("hours") < MIN_HOURS))
 .select("carrier_entity", "aircraft_code", "year", "quarter", "hours", F.round(F.col("total_cost_usd") / M, 2).alias("cost_M"))
 .orderBy("carrier_entity", "aircraft_code", "year", "quarter").show(40))

# Also dropped: zero or negative total cost. Known case (checked Oct 22): FedEx DC-10-10 (7302), 2021 Q1,
# total cost -$1,191,000 on 754 hours, an accounting reversal, not a real negative cost.
# Known counts 2019-2025 domestic with cost > 0 and hours > 0: UPS 168 rows, FedEx 227 (ChatGPT got the same).
# FedEx also has 4 rows under 200 hours (dropped above); UPS has none.
# HOURS FIX (found Oct 22). UPS domestic 2024 Q2: Form 41 reports 45,166 airborne hours, T-100 reports 66,953
# (ratio 1.48). Every other UPS quarter 2023-2025 is 1.00. Form 41 cost and fuel look normal that quarter
# (767 fuel per Form 41 hour = 2,295 gal vs ~1,400-1,630 every other quarter), so the HOURS are under-reported and
# the rate came out ~47% too high. Rule (not hard-coded to UPS): for a DOMESTIC entity, if the whole quarter's
# T-100 airborne hours / Form 41 hours is outside 0.85-1.15, use T-100 airborne hours for that entity-quarter's
# aircraft rows. Form 41 cost is kept as reported. Flagged rows carry hours_fixed = True.
q_ratio = (hcmp.filter(F.col("carrier_entity").isin(list(KEY_ENT.keys())))
           .groupBy("carrier_entity", "year", "quarter")
           .agg(F.round(F.sum("t100_air_hours") / F.sum("hours"), 3).alias("quarter_ratio")))
bad_q = q_ratio.filter((F.col("quarter_ratio") < 0.85) | (F.col("quarter_ratio") > 1.15))
print("Domestic entity-quarters whose Form 41 hours are replaced by T-100 airborne hours:")
bad_q.orderBy("carrier_entity", "year", "quarter").show()

p52h = (p52.join(t100_hours.select("carrier_entity", "aircraft_code", "year", "quarter", "t100_air_hours"),
                 ["carrier_entity", "aircraft_code", "year", "quarter"], "left")
        .join(bad_q.select("carrier_entity", "year", "quarter", F.lit(True).alias("hours_fixed")),
              ["carrier_entity", "year", "quarter"], "left")
        .withColumn("hours_fixed", F.coalesce(F.col("hours_fixed"), F.lit(False))
                                    & F.coalesce(F.col("t100_air_hours") > 0, F.lit(False)))
        .withColumn("form41_hours", F.col("hours"))
        .withColumn("hours", F.when(F.col("hours_fixed"), F.col("t100_air_hours")).otherwise(F.col("hours"))))

print("Rows changed by the hours fix (rate before -> after):")
(p52h.filter("hours_fixed").filter(F.col("total_cost_usd") > 0)
 .select("carrier_entity", "aircraft_code", "year", "quarter",
         F.round("form41_hours", 0).alias("form41_hours"), F.round("hours", 0).alias("t100_hours_used"),
         F.round(F.col("total_cost_usd") / F.col("form41_hours"), -1).alias("rate_before"),
         F.round(F.col("total_cost_usd") / F.col("hours"), -1).alias("rate_after"))
 .orderBy(F.desc("t100_hours_used")).show(20))

cph = (p52h.filter((F.col("hours") >= MIN_HOURS) & (F.col("total_cost_usd") > 0))
       .withColumn("cost_per_hour", F.col("total_cost_usd") / F.col("hours"))
       .withColumn("fuel_per_hour", F.col("fuel_usd") / F.col("hours"))
       .withColumn("hours_per_aircraft_day", F.when(F.col("aircraft_days") > 0, F.col("hours") / F.col("aircraft_days")))
       .select("carrier_entity", "aircraft_code", "aircraft_type", "year", "quarter", "hours", "form41_hours",
               "hours_fixed", "aircraft_days", *COST_COLS, "cost_per_hour", "fuel_per_hour", "hours_per_aircraft_day"))
cph.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("form41_cost_per_hour")
cph = spark.table("form41_cost_per_hour")

AC_NAME = {"622": "757-200", "626": "767-300", "683": "777F", "691": "A300-600", "692": "A310",
           "715": "DC-10-10", "730": "DC-10-30", "732": "DC-10-40/MD-10", "740": "MD-11",
           "819": "747-400", "821": "747-8", "416": "ATR", "110": "Cessna 208"}
ac_map = F.create_map(*[F.lit(x) for kv in AC_NAME.items() for x in kv])

print("Cost per flight hour by year, DOMESTIC entities (whole-year cost / whole-year hours), $:")
(cph.filter(F.col("carrier_entity").isin(list(KEY_ENT.keys())))
 .withColumn("carrier", F.when(F.col("carrier_entity") == "06910", "UPS").otherwise("FedEx"))
 .withColumn("aircraft", F.coalesce(ac_map[F.col("aircraft_type")], F.col("aircraft_type")))
 .groupBy("carrier", "aircraft").pivot("year", list(range(2018, 2026)))
 .agg(F.round(F.sum("total_cost_usd") / F.sum("hours"), -2))
 .orderBy("carrier", "aircraft").show(30, truncate=False))

print("2025, domestic: where the money goes per hour, $:")
(cph.filter(F.col("carrier_entity").isin(list(KEY_ENT.keys())) & (F.col("year") == 2025))
 .withColumn("carrier", F.when(F.col("carrier_entity") == "06910", "UPS").otherwise("FedEx"))
 .withColumn("aircraft", F.coalesce(ac_map[F.col("aircraft_type")], F.col("aircraft_type")))
 .groupBy("carrier", "aircraft")
 .agg(F.round(F.sum("hours") / 1e3, 1).alias("k_hours"),
      *[F.round(F.sum(c) / F.sum("hours"), -1).alias(c.replace("_usd", "_per_hr"))
        for c in ["fuel_usd", "pilots_usd", "maintenance_usd", "depreciation_usd", "total_cost_usd"]])
 .orderBy("carrier", F.desc("k_hours")).show(30, truncate=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part D - ESTIMATED cost of each UPS/FedEx LAX route
# MAGIC These are **estimates**, not UPS or FedEx accounting totals for LAX: a carrier-wide cost per airborne hour for
# MAGIC each aircraft type, applied to the airborne hours flown on LAX routes. Say "estimated aircraft operating cost".
# MAGIC
# MAGIC For every T-100 segment row (carrier x route x aircraft type x month, service class G/P, touching LAX):
# MAGIC
# MAGIC **estimated cost = T-100 airborne hours on that route x cost per airborne hour (carrier entity + aircraft + quarter)**
# MAGIC
# MAGIC A segment row is **valid** only if (1) a Form 41 rate exists and (2) when the row has flights or cargo, its
# MAGIC airborne time is present and above zero. Missing airborne time is **kept as missing**, never turned into 0
# MAGIC (a 0 would give a fake $0 cost). A route-month is `fully_costed` only if every segment row in it is valid.
# MAGIC Route-months that are not fully costed are left out of every dollar table, and D1 shows how much that removes.
# MAGIC
# MAGIC Per route-month:
# MAGIC - `cost_per_lb` = estimated cost / pounds carried (freight + mail)
# MAGIC - `unused_weight_share` = 1 - pounds carried / weight capacity (payload). This is unused **weight** capacity.
# MAGIC   It does not show physically empty space or empty can positions (a plane can be full by volume before weight).
# MAGIC - `unused_capacity_cost_usd` = estimated cost x unused_weight_share. **Assumption:** every pound of weight
# MAGIC   capacity is assigned the same share of the flying cost. This is an allocation, not lost revenue.
# MAGIC
# MAGIC The supplied Form 41 files end in 2025 Q4, so 2026 months use the **2025 Q4 rate carried forward**
# MAGIC (`rate_source` says so). 2003-2017 have no Form 41 files here, so the cost layer covers 2018 - Jun 2026 only.

# COMMAND ----------

has_activity = (F.coalesce(F.col("departures_performed"), F.lit(0)) > 0) | (F.col("weight") > 0)
lax_seg = (seg_keyed(seg.filter(F.col("carrier").isin("5X", "FX") & F.col("service_class").isin("G", "P")
                                & ((F.col("origin") == "LAX") | (F.col("dest") == "LAX")) & (F.col("year") >= 2018)))
           .withColumn("weight", F.coalesce(F.col("freight_lbs"), F.lit(0)) + F.coalesce(F.col("mail_lbs"), F.lit(0)))
           # Missing airborne time stays NULL on purpose (no coalesce to 0).
           .withColumn("hrs", F.col(T100_MIN_COL) / 60)
           # Cost lookup quarter: real quarter through 2025, then 2025 Q4 for 2026.
           .withColumn("rate_year", F.when(F.col("year") <= 2025, F.col("year")).otherwise(F.lit(2025)))
           .withColumn("rate_quarter", F.when(F.col("year") <= 2025, F.col("quarter")).otherwise(F.lit(4)))
           .withColumn("rate_source", F.when(F.col("year") <= 2025, "same quarter").otherwise("2025 Q4 carried forward")))

rates = cph.select("carrier_entity", "aircraft_code", F.col("year").alias("rate_year"),
                   F.col("quarter").alias("rate_quarter"), "cost_per_hour", "fuel_per_hour", "hours_fixed")
seg_cost = (lax_seg.join(rates, ["carrier_entity", "aircraft_code", "rate_year", "rate_quarter"], "left")
            .withColumn("has_rate", F.col("cost_per_hour").isNotNull())
            .withColumn("bad_air_time", has_activity & (F.col("hrs").isNull() | (F.col("hrs") <= 0)))
            .withColumn("seg_valid", F.col("has_rate") & ~F.col("bad_air_time"))
            .withColumn("exclude_reason",
                        F.when(~F.col("has_rate") & F.col("bad_air_time"), "no rate + bad airborne time")
                         .when(~F.col("has_rate"), "no Form 41 rate")
                         .when(F.col("bad_air_time"), "missing or zero airborne time"))
            .withColumn("cost_usd", F.col("hrs") * F.col("cost_per_hour"))
            .withColumn("fuel_cost_usd", F.col("hrs") * F.col("fuel_per_hour")))

# D1a. Segment rows that are not valid, and why. Biggest by pounds first.
print("Invalid segment rows (left out of dollar tables), by reason:")
(seg_cost.filter(~F.col("seg_valid"))
 .groupBy("carrier", "exclude_reason", "carrier_entity", "aircraft_code", "year")
 .agg(F.count("*").alias("rows"), F.round(F.sum("weight") / M, 2).alias("M_lbs"),
      F.sum("departures_performed").alias("departures"))
 .orderBy(F.desc("M_lbs")).show(30, truncate=False))

# COMMAND ----------

route_cost = (seg_cost
    .withColumn("month_start", F.make_date("year", "month", F.lit(1)))
    .groupBy("carrier", "origin", "dest", "month_start", "year", "rate_source")
    .agg(F.sum("weight").alias("weight_lbs"),
         F.sum("payload_lbs").alias("payload_lbs"),
         F.sum("departures_performed").alias("departures"),
         F.sum("hrs").alias("airborne_hours"),
         F.sum("cost_usd").alias("cost_usd"),
         F.sum("fuel_cost_usd").alias("fuel_cost_usd"),
         # True only if EVERY segment row on the route that month is valid (rate + real airborne time).
         F.min(F.col("seg_valid").cast("int")).cast("boolean").alias("fully_costed"),
         # True if any aircraft's rate that month used T-100 hours (see the HOURS FIX in Part C).
         F.max(F.coalesce(F.col("hours_fixed"), F.lit(False)).cast("int")).cast("boolean").alias("rate_hours_fixed"))
    .withColumn("route", F.concat_ws("-", "origin", "dest"))
    .withColumn("cost_per_lb", F.when(F.col("fully_costed") & (F.col("weight_lbs") > 0),
                                      F.col("cost_usd") / F.col("weight_lbs")))
    .withColumn("cost_per_flight", F.when(F.col("fully_costed") & (F.col("departures") > 0),
                                          F.col("cost_usd") / F.col("departures")))
    .withColumn("unused_weight_share", F.when(F.col("payload_lbs") > 0,
                                              F.greatest(F.lit(0.0), 1 - F.col("weight_lbs") / F.col("payload_lbs"))))
    .withColumn("unused_capacity_cost_usd", F.when(F.col("fully_costed"),
                                                   F.col("cost_usd") * F.col("unused_weight_share")))
    # Cost of 3,000 lbs of weight capacity, next to the coworker rule of thumb ($10k per empty can). Comparison only.
    .withColumn("cost_per_3000lb_capacity", F.when(F.col("fully_costed") & (F.col("payload_lbs") > 0),
                                                   F.col("cost_usd") / F.col("payload_lbs") * 3000)))
route_cost.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("lax_route_cost_month")
rca = spark.table("lax_route_cost_month")
rc = rca.filter("fully_costed")

# COMMAND ----------

# D1b. Coverage AFTER all exclusions, by carrier and year. Every dollar table below covers only the retained part.
carrier_name = F.when(F.col("carrier") == "5X", "UPS").otherwise("FedEx")
retained = F.col("fully_costed")
coverage = (rca.withColumn("c", carrier_name).groupBy("c", "year")
            .agg(F.count("*").alias("route_months"),
                 F.sum(retained.cast("int")).alias("retained_route_months"),
                 F.round(F.sum(F.when(retained, F.col("weight_lbs"))) / F.sum("weight_lbs") * 100, 1).alias("pct_lbs_retained"),
                 F.round(F.sum(F.when(retained, F.col("departures"))) / F.sum("departures") * 100, 1).alias("pct_flights_retained"),
                 F.round(F.sum(F.when(retained, F.col("airborne_hours"))) / F.sum("airborne_hours") * 100, 1)
                  .alias("pct_known_hours_retained"))
            .orderBy("c", "year"))
coverage.show(30)
low = coverage.filter(F.col("pct_lbs_retained") < 95).collect()
if low:
    print("!! WARNING: these carrier-years keep under 95% of pounds after exclusions. Read their totals as covering")
    print("   only the retained activity, and look at D1a for why:", [(r["c"], r["year"], r["pct_lbs_retained"]) for r in low])
else:
    print("every carrier-year keeps at least 95% of LAX pounds after exclusions")

# COMMAND ----------

# D2. By carrier and year (retained route-months only): estimated flying cost, cost per pound, unused weight capacity.
(rc.withColumn("c", carrier_name).groupBy("c", "year")
 .agg(F.round(F.sum("cost_usd") / M, 1).alias("est_cost_M_usd"),
      F.round(F.sum("weight_lbs") / M, 1).alias("weight_M_lbs"),
      F.round(F.sum("cost_usd") / F.sum("weight_lbs"), 3).alias("est_usd_per_lb"),
      F.round((1 - F.sum("weight_lbs") / F.sum("payload_lbs")) * 100, 1).alias("pct_unused_weight_capacity"),
      F.round(F.sum("unused_capacity_cost_usd") / M, 1).alias("est_unused_capacity_cost_M_usd"),
      F.round(F.sum("cost_usd") / F.sum("departures"), -2).alias("est_usd_per_flight"))
 .join(coverage.select("c", "year", "pct_lbs_retained"), ["c", "year"])
 .orderBy("c", "year").show(30))

# COMMAND ----------

# D3. 2025 (retained route-months only): biggest UPS and FedEx LAX routes by estimated cost.
(rc.filter(F.col("year") == 2025).withColumn("c", carrier_name)
 .groupBy("c", "route")
 .agg(F.sum("departures").alias("flights"),
      F.round(F.sum("cost_usd") / M, 1).alias("est_cost_M_usd"),
      F.round(F.sum("cost_usd") / F.sum("departures"), -2).alias("est_usd_per_flight"),
      F.round(F.sum("cost_usd") / F.sum("weight_lbs"), 3).alias("est_usd_per_lb"),
      F.round((1 - F.sum("weight_lbs") / F.sum("payload_lbs")) * 100, 1).alias("pct_unused_weight_capacity"),
      F.round(F.sum("unused_capacity_cost_usd") / M, 1).alias("est_unused_capacity_cost_M_usd"),
      F.round(F.sum("cost_usd") / F.sum("payload_lbs") * 3000, 0).alias("est_usd_per_3000lb_capacity"))
 .withColumn("r", F.row_number().over(Window.partitionBy("c").orderBy(F.desc("est_cost_M_usd"))))
 .filter("r <= 8").drop("r").orderBy("c", F.desc("est_cost_M_usd")).show(20, truncate=False))

# COMMAND ----------

# D4. UPS LAX -> SDF month by month (2023-2026). Months that are not fully costed show blank dollars.
(rca.filter((F.col("carrier") == "5X") & (F.col("route") == "LAX-SDF") & (F.col("year") >= 2023))
 .select("month_start", "rate_source", "fully_costed", "departures",
         F.round(F.col("weight_lbs") / M, 2).alias("M_lbs"),
         F.round(F.when(retained, F.col("cost_usd")) / M, 2).alias("est_cost_M_usd"),
         F.round("cost_per_lb", 3).alias("est_usd_per_lb"),
         F.round(F.col("unused_weight_share") * 100, 1).alias("pct_unused_weight_capacity"))
 .orderBy("month_start").show(48, truncate=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part E - Forecast miss, weighted by estimated cost
# MAGIC The models are scored in pounds (WAPE). Here each pound of miss is also weighted by that route-month's
# MAGIC **estimated** cost per pound (Part D). This is a way to **read** the error in dollars, not a new model and not a
# MAGIC cost forecast: it uses the real month's cost, which a planner wouldn't know ahead of time.
# MAGIC
# MAGIC **This is NOT savings.** A smaller cost-weighted miss does not show that UPS or FedEx would save that money.
# MAGIC Nobody tested what decisions would change if they used the forecast.
# MAGIC
# MAGIC **Scored the same way as notebook 03e:** Random Forest is scored **separately for each seed** (42, 1, 2), then
# MAGIC the scores are averaged, with the best-worst range shown. Predictions are NOT averaged across seeds first
# MAGIC (that would be a 3-model ensemble, a different model).
# MAGIC
# MAGIC Compared against both saved baselines: "same as last month" and "12-month average" (strong in 2026 H1).
# MAGIC Only route-months that are fully costed are scored, so `wape_lbs` here is on that **subset** and can differ a
# MAGIC little from 03e. Both the pound score and the dollar score are shown on the same rows.

# COMMAND ----------

assert spark.catalog.tableExists("t100_lax_predictions"), "run notebook 03e first"
E_MODELS = ["Random Forest", "last_month", "avg_12_months"]
preds = spark.table("t100_lax_predictions").filter(F.col("model").isin(E_MODELS))
print("models and seeds found:")
preds.groupBy("model").agg(F.collect_set("seed").alias("seeds"), F.count("*").alias("rows")).show(truncate=False)

cpl = rc.select("carrier", "origin", "dest", F.col("month_start").alias("label_month"), "cost_per_lb")
pm = preds.join(cpl, ["carrier", "origin", "dest", "label_month"], "left")
print("prediction rows with / without a cost per lb (Random Forest seed 42 only, so rows aren't counted 3 times):")
(pm.filter((F.col("model") == "Random Forest") & (F.col("seed") == 42)).groupBy("split")
 .agg(F.sum(F.col("cost_per_lb").isNotNull().cast("int")).alias("with_cost"),
      F.sum(F.col("cost_per_lb").isNull().cast("int")).alias("without_cost"))
 .orderBy("split").show())

miss = (pm.filter(F.col("cost_per_lb").isNotNull())
        .withColumn("abs_err_lbs", F.abs(F.col("pred") - F.col("label")))
        .withColumn("miss_usd", F.col("abs_err_lbs") * F.col("cost_per_lb"))
        .withColumn("actual_cost_usd", F.col("label") * F.col("cost_per_lb")))
sliced = (miss.withColumn("slice", F.lit("UPS+FedEx LAX"))
          .unionByName(miss.filter("is_ups_lax").withColumn("slice", F.lit("UPS-LAX")))
          .unionByName(miss.filter("is_fedex_lax").withColumn("slice", F.lit("FedEx-LAX"))))

# Step 1: score each model + seed on its own.
per_seed = (sliced.groupBy("split", "slice", "model", "seed")
            .agg(F.count("*").alias("rows"),
                 (F.sum("abs_err_lbs") / F.sum("label")).alias("wape_lbs"),
                 (F.sum("miss_usd") / M).alias("miss_M_usd"),
                 (F.sum("miss_usd") / F.sum("actual_cost_usd") * 100).alias("miss_pct_of_est_cost")))
# Step 2: average the per-seed scores (baselines have one "seed", so this changes nothing for them).
md = (per_seed.groupBy("split", "slice", "model")
      .agg(F.first("rows").alias("rows"), F.count("*").alias("seeds"),
           F.round(F.avg("wape_lbs"), 4).alias("wape_lbs"),
           F.round(F.avg("miss_M_usd"), 2).alias("est_cost_weighted_miss_M_usd"),
           F.round(F.min("miss_M_usd"), 2).alias("miss_M_usd_best_seed"),
           F.round(F.max("miss_M_usd"), 2).alias("miss_M_usd_worst_seed"),
           F.round(F.avg("miss_pct_of_est_cost"), 1).alias("miss_pct_of_est_cost"))
      .orderBy("split", "slice", "model"))
md.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("lax_forecast_miss_dollars")
spark.table("lax_forecast_miss_dollars").show(40, truncate=False)

# COMMAND ----------

# E2. Why do some forecast rows have no cost? (First run: 62 of 354 test rows, 83 of 323 in 2024, 36 of 150 in 2026.)
#     A row can only get a cost per lb if the route actually flew G/P cargo that month with pounds > 0.
#     If most missing rows have no recorded G/P flight and label = 0, the dollar score leaves out those months.
#     Their misses are real in pounds (03e counts them), so say that on the slide. "No recorded G/P flight" is
#     all the data shows: not a permanent closure, and not why it happened.
#     First run (Oct 22): ALL missing rows were this case, label = 0 on every one.
lm = pm.filter(F.col("model") == "last_month")
diag = (lm.join(rca.select("carrier", "origin", "dest", F.col("month_start").alias("label_month"),
                           "fully_costed", F.col("weight_lbs").alias("t100_lbs")),
                ["carrier", "origin", "dest", "label_month"], "left")
        .filter(F.col("cost_per_lb").isNull())
        .withColumn("why", F.when(F.col("fully_costed").isNull(), "no G/P flight that month in T-100")
                            .when(~F.col("fully_costed"), "not fully costed (D1a)")
                            .when(F.col("t100_lbs") <= 0, "flew but carried 0 lbs")
                            .otherwise("other - look")))
(diag.groupBy("split", "why")
 .agg(F.count("*").alias("rows"),
      F.sum((F.col("label") == 0).cast("int")).alias("label_is_0"),
      F.round(F.sum("label") / M, 2).alias("actual_M_lbs"),
      F.round(F.sum(F.abs(F.col("pred") - F.col("label"))) / M, 2).alias("last_month_miss_M_lbs"))
 .orderBy("split", "why").show(truncate=False))

# E3. For rows that DID get a cost: does the forecast's actual (label) equal the route-month freight + mail in the
#     cost table? They come from different notebooks (02 vs 06), so check instead of assuming.
match = (lm.join(rca.select("carrier", "origin", "dest", F.col("month_start").alias("label_month"),
                            "fully_costed", F.col("weight_lbs").alias("t100_lbs")),
                 ["carrier", "origin", "dest", "label_month"], "inner")
         .filter(F.col("fully_costed") & (F.col("t100_lbs") > 0))
         .withColumn("diff_lbs", F.abs(F.col("label") - F.col("t100_lbs"))))
(match.groupBy("split")
 .agg(F.count("*").alias("matched_rows"),
      F.sum((F.col("diff_lbs") > 1).cast("int")).alias("rows_off_by_more_than_1_lb"),
      F.round(F.max("diff_lbs"), 0).alias("biggest_diff_lbs"),
      F.round(F.sum("label") / F.sum("t100_lbs"), 6).alias("label_total_vs_t100_total"))
 .orderBy("split").show())
n_off = match.filter(F.col("diff_lbs") > 1).count()
if n_off:
    print(f"!! {n_off} matched rows have a different weight in 02 vs 06. Biggest first:")
    match.filter(F.col("diff_lbs") > 1).orderBy(F.desc("diff_lbs")) \
         .select("split", "route", "label_month", "label", "t100_lbs", "diff_lbs").show(20, truncate=False)
else:
    print("every matched forecast row: label = route-month freight + mail in lax_route_cost_month")

# COMMAND ----------

# E4. Months with no recorded G/P flight (actual = 0): every predicted pound is an overprediction.
#     RF = average of its 3 per-seed totals. First run (Oct 22), M lbs, RF / last month / 12-mo avg:
#     2024 4.89 / 6.83 / 1.62 | 2025 4.72 / 4.77 / 2.87 | 2026 H1 0.67 / 1.27 / 0.61.
#     The 12-month average beat every RF seed in all three periods (2025: ~39% less overprediction than RF).
stop = (pm.filter(F.col("cost_per_lb").isNull() & (F.col("label") == 0))
        .groupBy("split", "model", "seed").agg(F.count("*").alias("rows"), F.sum("pred").alias("miss_lbs")))
(stop.groupBy("split", "model")
 .agg(F.first("rows").alias("rows"), F.round(F.avg("miss_lbs") / M, 2).alias("avg_miss_M_lbs"),
      F.round(F.min("miss_lbs") / M, 2).alias("best_seed_M_lbs"), F.round(F.max("miss_lbs") / M, 2).alias("worst_seed_M_lbs"))
 .orderBy("split", "model").show(truncate=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Honest limits (put these on the slide)
# MAGIC 1. **Cost to fly, not cost to ship.** P-5.2 covers crew, fuel, maintenance, rent and depreciation. Ramp labor,
# MAGIC    landing fees, hub sorting and overhead are not in it.
# MAGIC 2. **Carrier average per aircraft type.** A UPS 767 hour costs the same on LAX-SDF as on ONT-PHL here. Real
# MAGIC    costs differ by route (fuel price at each airport, landing fees, how full the tanks are).
# MAGIC 3. **Quarterly, not monthly.** Every month in a quarter gets that quarter's cost per hour.
# MAGIC 4. **Unused-capacity cost assumes every pound of weight capacity gets the same share of cost.** The real
# MAGIC    effect of carrying less weight on cost was not measured here.
# MAGIC 5. **The supplied files end in 2025.** 2026 months use the 2025 Q4 rate, carried forward and labeled.
# MAGIC 6. **Part E values the miss at the actual month's cost**, so it is a way to read the error, not a forecast.
# MAGIC 7. **Every dollar here is an ESTIMATE.** Carrier-wide cost per airborne hour x LAX airborne hours. Not UPS or
# MAGIC    FedEx's real LAX accounting.
# MAGIC 8. **Cost-weighted miss is not savings**, and **unused-capacity cost is not lost revenue.** It is a share of
# MAGIC    flying cost assigned to unused weight capacity; nobody showed that capacity could have been sold.
# MAGIC 9. **Unused weight capacity is not empty space.** Planes can fill up by volume before weight.
# MAGIC 10. **Dollar tables cover retained route-months only** (D1b). A route-month is dropped if any aircraft on it
# MAGIC    lacks a rate or real airborne time.
# MAGIC 11. **Part E leaves out months with no recorded G/P flight** (actual = 0): 18-26% of forecast rows. In those
# MAGIC    months the 12-month average overpredicts least (E4). Don't call them route closures; the data only shows no
# MAGIC    recorded flights, not why.
# MAGIC 12. **UPS 2024 Q2 Form 41 hours are under-reported** (T-100 / Form 41 = 1.48; every other quarter 1.00).
# MAGIC    The notebook uses T-100 airborne hours for any domestic quarter outside 0.85-1.15 (`hours_fixed`). Form 41
# MAGIC    hours also include training, test and ferry flights that T-100 does not, so small gaps are expected.
# MAGIC 13. **Units (checked Oct 22).** BTS account list (listp5.pdf): Z650 = Total Airborne Hours, Z810 = Aircraft Days
# MAGIC    Assigned, Z921 = Aircraft Fuels Issued (gallons); 7098.9 = sum of 5199 + 5299 + 7073.9 + 7075.1-5 + 7076.1.
# MAGIC    Dollars: 14 CFR 241.22(e) lets big carriers round to thousands. In these files every FedEx dollar value is a
# MAGIC    multiple of 1,000 (6,777 of 6,777) but written out in full (e.g. 82,625,000), and UPS reports to the dollar.
# MAGIC    Read as thousands, FedEx 767 pilot pay would be $82.6 BILLION for one quarter, so both are in dollars; FedEx
# MAGIC    is rounded to the nearest $1,000 (that is the $2,000 gap in B3). Strongly supported by the data, NOT explicitly
# MAGIC    confirmed by archive-format documentation (the 241.22(e) rounding option covers hardcopy reports only).
