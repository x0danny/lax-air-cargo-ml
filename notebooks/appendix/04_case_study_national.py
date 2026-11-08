# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Case study: UPS and FedEx at LAX (charts, July check, planning equivalents)
# MAGIC
# MAGIC **Input:** tables already saved by notebooks 02, 03, 03b and 03c. Nothing is retrained here. Nothing is overwritten
# MAGIC except the chart image files.
# MAGIC
# MAGIC | Section | What it shows |
# MAGIC |---|---|
# MAGIC | 1 | UPS LAX -> SDF month by month, freight vs mail, with the postal-contract dates |
# MAGIC | 2 | UPS vs FedEx at LAX, total weight per year |
# MAGIC | 3 | LAX -> SDF: forecast vs "same as last month" vs actual, 2024 to July 2026 |
# MAGIC | 4 | Model comparison (2025 test): all 5 models + baselines, with training time |
# MAGIC | 5 | Which clues matter: permutation importance vs tree importance |
# MAGIC | 6 | July 2026 check: June -> forecast -> actual for UPS and FedEx LAX routes |
# MAGIC | 7 | Planning equivalents (weight scenarios, not real can counts) and "how full" scenario |
# MAGIC
# MAGIC Charts are also saved as PNG files to `/Volumes/workspace/default/t100_raw/figures/` for the slides.
# MAGIC
# MAGIC **Scope reminder:** G/P (all-cargo) flights only, so yearly totals here can differ a little from notebook 01's
# MAGIC all-service-class numbers. All pounds = freight + mail.
# MAGIC
# MAGIC **Oct 19 fixes:** shares and the "same as June" miss are now computed before rounding; the yearly table shows
# MAGIC both "average of monthly fullness" and "yearly pounds / yearly capacity"; wording on importance and planning
# MAGIC equivalents tightened.

# COMMAND ----------

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from pyspark.sql import functions as F

FIG_DIR = "/Volumes/workspace/default/t100_raw/figures/"
dbutils.fs.mkdirs(FIG_DIR)
plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "figure.dpi": 110})

UPS, FDX = "#5B3A1E", "#4D148C"     # brown and purple, so UPS and FedEx are easy to tell apart
GRAY, GREEN, RED = "#9A9A9A", "#2E8B57", "#C0392B"

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR + name, dpi=150, bbox_inches="tight")
    plt.show()
    print("saved:", FIG_DIR + name)

rm = spark.table("t100_route_month")
print("tables found:", [t for t in ["t100_route_month", "t100_predictions", "t100_model_scores", "t100_july2026_check",
                                    "t100_perm_importance", "t100_feature_importance", "t100_seed_scores",
                                    "t100_cv_results"] if spark.catalog.tableExists(t)])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. UPS LAX -> SDF, month by month (freight vs mail)
# MAGIC The USPS contract was announced April 1, 2024 and started September 30, 2024. Watch mail (the top part of each
# MAGIC bar) jump in April 2024, months before the start date. The star is July 2026 (from the new BTS file, total only).

# COMMAND ----------

sdf = (rm.filter((F.col("carrier") == "5X") & (F.col("origin") == "LAX") & (F.col("dest") == "SDF")
                 & (F.col("month_start") >= F.to_date(F.lit("2019-01-01"))))
         .select("month_start", "departures", (F.col("freight_lbs") / 1e6).alias("freight_M"),
                 (F.col("mail_lbs") / 1e6).alias("mail_M"), (F.col("weight_lbs") / 1e6).alias("total_M"),
                 (F.col("payload_lbs") / 1e6).alias("capacity_M"),
                 (F.col("weight_lbs") / F.col("payload_lbs") * 100).alias("full_pct"))
         .orderBy("month_start").toPandas())
sdf["month_start"] = pd.to_datetime(sdf["month_start"])
jul = (spark.table("t100_july2026_check").filter((F.col("carrier") == "5X") & (F.col("route") == "LAX-SDF"))
       .select((F.col("label") / 1e6).alias("actual_M")).first())

fig, ax = plt.subplots(figsize=(13, 5.5))
ax.bar(sdf["month_start"], sdf["freight_M"], width=25, color=UPS, label="freight")
ax.bar(sdf["month_start"], sdf["mail_M"], width=25, bottom=sdf["freight_M"], color="#D4A017", label="mail")
if jul and jul["actual_M"] is not None:
    ax.scatter([pd.Timestamp("2026-07-01")], [jul["actual_M"]], marker="*", s=300, color=RED, zorder=5,
               label=f"July 2026 actual ({jul['actual_M']:.2f}M)")
for d, txt in [("2024-04-01", "contract announced\nApr 1, 2024"), ("2024-09-30", "contract starts\nSep 30, 2024")]:
    ax.axvline(pd.Timestamp(d), color="black", ls="--", lw=1)
    ax.text(pd.Timestamp(d), ax.get_ylim()[1] * 0.97, " " + txt, va="top", fontsize=11)
ax.set_title("UPS (5X) LAX -> Louisville (SDF): pounds per month")
ax.set_ylabel("millions of lbs")
ax.legend(loc="upper left")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
save(fig, "01_ups_lax_sdf_monthly.png")

# Sums first, percentages from the unrounded sums, round only at the end (Oct 19 fix).
yr = sdf.assign(year=sdf["month_start"].dt.year).groupby("year").agg(
    months=("total_M", "size"), total_M=("total_M", "sum"), mail_M=("mail_M", "sum"),
    capacity_M=("capacity_M", "sum"), flights=("departures", "sum"), avg_monthly_full_pct=("full_pct", "mean"))
yr["mail_share_pct"] = yr["mail_M"] / yr["total_M"] * 100
yr["yearly_lbs_over_capacity_pct"] = yr["total_M"] / yr["capacity_M"] * 100
print("avg_monthly_full_pct = average of the 12 monthly 'how full' numbers; "
      "yearly_lbs_over_capacity_pct = year's pounds / year's capacity. Busy months weigh more in the second one.")
print(yr.drop(columns="capacity_M").round(1).to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. UPS vs FedEx at LAX, total pounds per year (in + out, G/P)
# MAGIC FedEx is still the bigger operation at LAX, but it has been shrinking while UPS grew after the postal switch.
# MAGIC 2026 is left off because only 6 months are in the data.

# COMMAND ----------

lax = (rm.filter(F.col("carrier").isin("5X", "FX") & ((F.col("origin") == "LAX") | (F.col("dest") == "LAX")))
         .withColumn("year", F.year("month_start"))
         .filter(F.col("year").between(2005, 2025))
         .groupBy("carrier", "year")
         .agg((F.sum("weight_lbs") / 1e6).alias("total_M"), (F.sum("mail_lbs") / 1e6).alias("mail_M"),
              F.sum("departures").alias("flights"))
         .orderBy("carrier", "year").toPandas())

fig, ax = plt.subplots(figsize=(12, 5))
for c, col, name in [("FX", FDX, "FedEx (FX)"), ("5X", UPS, "UPS (5X)")]:
    d = lax[lax["carrier"] == c]
    ax.plot(d["year"], d["total_M"], marker="o", lw=2.5, color=col, label=name)
ax.axvline(2024.75, color="black", ls="--", lw=1)
ax.text(2024.8, ax.get_ylim()[1] * 0.95, " USPS moves\n to UPS", va="top", fontsize=11)
ax.set_title("LAX: total pounds per year, in + out (all-cargo flights)")
ax.set_ylabel("millions of lbs")
ax.legend()
save(fig, "02_ups_vs_fedex_lax_yearly.png")

wide = lax.pivot(index="year", columns="carrier", values=["total_M", "flights"]).round(1)
print(wide.loc[[2005, 2010, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]].to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. LAX -> SDF: Random Forest vs "same as last month" vs actual
# MAGIC 2024 = validate, 2025 = test, Jan-Jun 2026 = demo (from `t100_predictions`), July 2026 = the frozen check
# MAGIC (the Oct 17 frozen forecast, from `t100_july2026_check`). The model starts from last month and adds a predicted
# MAGIC change, so its line usually sits close to the "last month" line and moves a little toward where the route is going.
# MAGIC "Months closer" counts wins; it is not the same as total error (one big miss can outweigh several small wins),
# MAGIC so the total miss per year is printed too.

# COMMAND ----------

p = (spark.table("t100_predictions")
     .filter((F.col("carrier") == "5X") & (F.col("route") == "LAX-SDF") & F.col("model").isin("Random Forest", "last_month"))
     .select("label_month", "model", (F.col("pred") / 1e6).alias("pred_M"), (F.col("label") / 1e6).alias("actual_M"))
     .toPandas())
p["label_month"] = pd.to_datetime(p["label_month"])
wide3 = p.pivot_table(index="label_month", columns="model", values="pred_M").join(
    p.groupby("label_month")["actual_M"].first())
j = (spark.table("t100_july2026_check").filter((F.col("carrier") == "5X") & (F.col("route") == "LAX-SDF"))
     .select((F.col("july_2026_forecast_lbs") / 1e6).alias("rf"), (F.col("june_2026_lbs") / 1e6).alias("lm"),
             (F.col("label") / 1e6).alias("act")).first())
if j:
    wide3.loc[pd.Timestamp("2026-07-01")] = {"Random Forest": j["rf"], "last_month": j["lm"], "actual_M": j["act"]}
wide3 = wide3.sort_index()

fig, ax = plt.subplots(figsize=(13, 5.5))
ax.plot(wide3.index, wide3["actual_M"], color="black", lw=3, marker="o", label="actual")
ax.plot(wide3.index, wide3["last_month"], color=GRAY, lw=2, ls="--", marker="s", label="same as last month")
ax.plot(wide3.index, wide3["Random Forest"], color=GREEN, lw=2, marker="^", label="Random Forest forecast")
for d, txt in [("2025-01-01", "test 2025"), ("2026-01-01", "demo 2026"), ("2026-07-01", "July\ncheck")]:
    ax.axvline(pd.Timestamp(d) - pd.Timedelta(days=15), color="#BBBBBB", lw=1)
    ax.text(pd.Timestamp(d), ax.get_ylim()[0] + 0.1, txt, fontsize=11)
ax.set_title("UPS LAX -> SDF: next-month forecast vs actual")
ax.set_ylabel("millions of lbs")
ax.legend(loc="upper left")
save(fig, "03_lax_sdf_forecast_vs_actual.png")

err = wide3.assign(rf_miss_k=(wide3["Random Forest"] - wide3["actual_M"]) * 1e3,
                   lm_miss_k=(wide3["last_month"] - wide3["actual_M"]) * 1e3)
err["closer"] = (err["rf_miss_k"].abs() < err["lm_miss_k"].abs()).map({True: "RF", False: "last month"})
print(err.round(2).to_string())
print("\nmonths where RF was closer:", (err["closer"] == "RF").sum(), "of", len(err))
tot = err.assign(year=err.index.year).groupby("year")[["rf_miss_k", "lm_miss_k"]].apply(lambda d: d.abs().sum() / 1e3)
tot["rf_vs_lm_pct"] = (1 - tot["rf_miss_k"] / tot["lm_miss_k"]) * 100
print("\nTotal miss per year, millions of lbs (+ = RF had less total miss):")
print(tot.round(3).to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Model comparison, 2025 test (the main results table)
# MAGIC WAPE = total miss / total actual weight (lower is better). `vs_last_month` = how much less error than just copying
# MAGIC last month. Training times are from the full 2003-2023 fit in notebook 03 (Oct 18 run).
# MAGIC 2025 is a chronological backtest that was looked at across several runs, not a fresh test.

# COMMAND ----------

TRAIN_SECONDS = {"Linear Regression": 21.9, "Generalized Linear Regression": 221.7, "Decision Tree": 13.7,
                 "Random Forest": 74.6, "Gradient-Boosted Trees": 96.8}   # notebook 03 output, Oct 18
ORDER = ["last_month", "avg_12_months", "same_month_last_year", "Linear Regression", "Generalized Linear Regression",
         "Decision Tree", "Random Forest", "Gradient-Boosted Trees"]
ms = (spark.table("t100_model_scores").filter(F.col("split") == "test")
      .select("slice", "model", "RMSE_k_lbs", "R2", "WAPE_exact", "vs_last_month").toPandas())

tbl = ms[ms["slice"] == "all routes"].set_index("model").loc[ORDER]
tbl["train_seconds"] = [TRAIN_SECONDS.get(m) for m in tbl.index]
for s in ["UPS-LAX", "FedEx-LAX"]:
    tbl[s + " WAPE"] = ms[ms["slice"] == s].set_index("model").loc[ORDER, "WAPE_exact"]
print("TEST 2025 - all routes (plus UPS-LAX and FedEx-LAX WAPE). GLR = Poisson version (Tweedie failed to run):")
print(tbl.round(4).to_string())

fig, ax = plt.subplots(figsize=(13, 5.5))
slices = ["all routes", "UPS-LAX", "FedEx-LAX"]
w = 0.1
for i, m in enumerate(ORDER):
    vals = [ms[(ms["slice"] == s) & (ms["model"] == m)]["WAPE_exact"].iloc[0] for s in slices]
    color = GRAY if m in ("last_month", "avg_12_months", "same_month_last_year") else None
    ax.bar([k + (i - 3.5) * w for k in range(3)], vals, width=w, label=m, color=color,
           alpha=0.45 if color else 1.0, edgecolor="black" if m == "last_month" else None)
ax.set_xticks(range(3))
ax.set_xticklabels(slices)
ax.set_ylabel("WAPE (lower = better)")
ax.set_title("2025 test: error by model (gray = simple baselines)")
ax.legend(fontsize=10, ncol=2)
save(fig, "04_model_comparison_2025.png")

if spark.catalog.tableExists("t100_seed_scores"):
    print("Random Forest across 5 extra seeds (2025 test). The main run (seed 42) is in the table above; report all 6.")
    (spark.table("t100_seed_scores").filter(F.col("slice").isin("all routes", "UPS-LAX", "FedEx-LAX"))
     .groupBy("slice").agg(F.round(F.min("WAPE_exact"), 4).alias("wape_min"), F.round(F.max("WAPE_exact"), 4).alias("wape_max"))
     .orderBy("slice").show())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Which clues matter most
# MAGIC Left: **permutation importance** (notebook 03c) = how much worse the 2025 forecast gets when one clue is shuffled
# MAGIC after training (one shuffle per clue).
# MAGIC Right: **tree importance** (notebook 03) = how much each clue cut error while the trees were being built
# MAGIC (weighted error reduction, not a count of splits).
# MAGIC Separate mail and market columns showed little extra importance in this fitted model. Clues that overlap (for
# MAGIC example last month vs 3-month average) can hide each other's value, so a small number is not proof of "no value".
# MAGIC Also, last month's weight is still the forecast's starting point even when its clue column is shuffled.

# COMMAND ----------

LABELS = {"wt_lag12": "same month last year", "wt_vs_avg12": "running hot/cold vs normal", "wt_lag1": "last month",
          "label_month_of_year": "month of year", "wt_avg12": "12-month avg", "wt_lag3": "3 months back",
          "freight_lag1": "freight last month", "wt_lag2": "2 months back", "wt_avg3": "3-month avg",
          "dep_lag1": "flights last month", "origin_g": "origin airport", "origin_g_idx": "origin airport",
          "carrier_g": "carrier", "carrier_g_idx": "carrier", "dest_g": "destination airport",
          "dest_g_idx": "destination airport", "main_aircraft_type_g": "aircraft type",
          "main_aircraft_type_g_idx": "aircraft type", "dep_avg12": "flights 12-mo avg",
          "carrier_yoy_growth": "carrier growth vs last year", "payload_per_departure": "capacity per flight"}
name = lambda c: LABELS.get(c, c)

pi = spark.table("t100_perm_importance").toPandas()
pi["pct"] = pi["wape_increase"] / (pi["wape_shuffled"] - pi["wape_increase"]) * 100
pi = pi.sort_values("pct", ascending=False).head(12)
fi = (spark.table("t100_feature_importance").filter(F.col("model") == "Random Forest").toPandas()
      .sort_values("importance", ascending=False).head(12))

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
axes[0].barh([name(c) for c in pi["clue"]][::-1], pi["pct"][::-1], color=GREEN)
axes[0].set_title("Permutation: % more error when shuffled")
axes[0].set_xlabel("% increase in 2025 WAPE")
axes[1].barh([name(c) for c in fi["clue"]][::-1], fi["importance"][::-1], color=GRAY)
axes[1].set_title("Random Forest tree importance")
axes[1].set_xlabel("share of error reduction while training (sums to 1)")
save(fig, "05_feature_importance.png")

print(pi[["clue", "rmse_increase_k", "wape_increase", "pct"]].round(4).to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. July 2026 check (scored in notebook 03b)
# MAGIC Bars: what flew in June, what the frozen Oct 17 model forecast for July, and what July really was.
# MAGIC Only the biggest routes are drawn; the table below has all UPS and FedEx LAX routes.
# MAGIC One month, domestic only; the UPS and FedEx LAX slices are 7 and 19 routes, so read them as a case study.

# COMMAND ----------

chk = (spark.table("t100_july2026_check").filter("is_ups_lax OR is_fedex_lax")
       .select("carrier", "route", "outcome", (F.col("june_2026_lbs") / 1e6).alias("june_M"),
               (F.col("july_2026_forecast_lbs") / 1e6).alias("forecast_M"), (F.col("label") / 1e6).alias("actual_M"))
       .toPandas().sort_values(["carrier", "june_M"], ascending=[True, False]))
chk["model_miss_k"] = (chk["forecast_M"] - chk["actual_M"]) * 1e3
chk["last_month_miss_k"] = (chk["june_M"] - chk["actual_M"]) * 1e3
chk["closer"] = (chk["model_miss_k"].abs() < chk["last_month_miss_k"].abs()).map({True: "model", False: "last month"})

top = pd.concat([chk[chk["carrier"] == "5X"].head(4), chk[chk["carrier"] == "FX"].head(4)])
lbl = [f"{'UPS' if c == '5X' else 'FedEx'}\n{r}" for c, r in zip(top["carrier"], top["route"])]
x = range(len(top))
fig, ax = plt.subplots(figsize=(14, 5.5))
ax.bar([i - 0.27 for i in x], top["june_M"], width=0.27, color=GRAY, label="June (last month)")
ax.bar(list(x), top["forecast_M"], width=0.27, color=GREEN, label="July forecast (frozen Oct 17)")
ax.bar([i + 0.27 for i in x], top["actual_M"], width=0.27, color="black", label="July actual")
ax.set_xticks(list(x))
ax.set_xticklabels(lbl, fontsize=11)
ax.set_ylabel("millions of lbs")
ax.set_title("July 2026: June vs forecast vs actual (biggest UPS and FedEx LAX routes)")
ax.legend()
save(fig, "06_july_2026_check.png")

print(chk.round(2).to_string(index=False))
print("\nJuly scores (from notebook 03b):")
spark.table("t100_july2026_scores").select("slice", "model", "rows", "RMSE_k_lbs", "R2", "WAPE", "vs_last_month") \
     .orderBy("slice", "model").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Planning equivalents and "how full" (UPS LAX routes, July 2026)
# MAGIC **Planning equivalents are weight scenarios we picked, not can counts.** We divide pounds by 2,000, 2,500 and
# MAGIC 3,000 lbs. The crew's rule of thumb is ~3,000 lbs for a loaded can, but we don't know if that includes the can
# MAGIC itself (~470-560 lbs empty), so 2,000-3,000 is our own sensitivity range. The literal math doesn't fit the plane:
# MAGIC ~91,000 lbs / 2,500 = ~37 per flight, but UPS's public 767-300F page lists 24 main-deck + 7 lower-deck positions.
# MAGIC So read these as "how much weight to move", not "how many cans", and not as staffing or labor numbers.
# MAGIC
# MAGIC **Per-flight numbers use June's flight count** (July flights are not in the saved tables), so they are a
# MAGIC "same flights as June" scenario. **"How full" for July = July pounds / June capacity**, also a same-capacity
# MAGIC scenario. A number over 100% only means July's pounds were above June's capacity; it doesn't tell you why
# MAGIC (check July's flights and capacity in the july_check file before explaining it).

# COMMAND ----------

june = (rm.filter((F.col("month_start") == F.to_date(F.lit("2026-06-01"))) & (F.col("carrier") == "5X"))
          .select("carrier", F.concat_ws("-", "origin", "dest").alias("route"),
                  F.col("departures").alias("june_flights"), (F.col("payload_lbs") / 1e6).alias("june_capacity_M"))
          .toPandas())
ups = chk[chk["carrier"] == "5X"].merge(june, on=["carrier", "route"], how="left")

rows = []
for _, r in ups.iterrows():
    for what, m in [("forecast", r["forecast_M"]), ("actual", r["actual_M"])]:
        lbs = m * 1e6
        rows.append({
            "route": r["route"], "july": what, "lbs_M": round(m, 2),
            "equiv_@2000": round(lbs / 2000), "equiv_@2500": round(lbs / 2500), "equiv_@3000": round(lbs / 3000),
            "june_flights": r["june_flights"],
            "lbs_per_flight": round(lbs / r["june_flights"]) if r["june_flights"] else None,
            "equiv_per_flight_@2500": round(lbs / r["june_flights"] / 2500, 1) if r["june_flights"] else None,
            "pct_of_june_capacity": round(m / r["june_capacity_M"] * 100, 1) if r["june_capacity_M"] else None,
        })
plan = pd.DataFrame(rows)
print(plan.to_string(index=False))

# "Off by" numbers computed from unrounded pounds (Oct 19 fix: the 'same as June' figure used rounded pounds).
s = ups[ups["route"] == "LAX-SDF"]
if len(s) == 1:
    s = s.iloc[0]
    fc_lbs, act_lbs, jun_lbs = s["forecast_M"] * 1e6, s["actual_M"] * 1e6, s["june_M"] * 1e6
    print(f"\nLAX-SDF July @2,500 lbs: forecast {fc_lbs/2500:,.0f}, actual {act_lbs/2500:,.0f} equivalents. "
          f"Model off by {abs(act_lbs - fc_lbs)/2500:,.0f}; 'same as June' off by {abs(act_lbs - jun_lbs)/2500:,.0f}.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Summary numbers (for the slides)

# COMMAND ----------

t = ms.set_index(["slice", "model"])
def w(s, m): return t.loc[(s, m), "WAPE_exact"]
js = spark.table("t100_july2026_scores").toPandas().set_index(["slice", "model"])
rf_july = [m for m in js.index.get_level_values("model") if m.startswith("Random Forest")][0]
print(f"2025 backtest, all routes: RF WAPE {w('all routes','Random Forest'):.4f} vs last month {w('all routes','last_month'):.4f} "
      f"({(1 - w('all routes','Random Forest') / w('all routes','last_month')) * 100:.1f}% less error)")
print(f"2025 backtest, UPS-LAX:    RF WAPE {w('UPS-LAX','Random Forest'):.4f} vs last month {w('UPS-LAX','last_month'):.4f} "
      f"({(1 - w('UPS-LAX','Random Forest') / w('UPS-LAX','last_month')) * 100:.1f}% less error)")
print(f"2025 backtest, FedEx-LAX:  RF WAPE {w('FedEx-LAX','Random Forest'):.4f} vs last month {w('FedEx-LAX','last_month'):.4f}")
for s in ["all domestic routes", "UPS-LAX", "FedEx-LAX"]:
    rf_w, lm_w = js.loc[(s, rf_july), "WAPE_exact"], js.loc[(s, "last_month"), "WAPE_exact"]
    rf_r, lm_r = js.loc[(s, rf_july), "RMSE_k_lbs"], js.loc[(s, "last_month"), "RMSE_k_lbs"]
    print(f"July 2026, {s:20s}: RF WAPE {rf_w:.3f} vs last month {lm_w:.3f} ({(1 - rf_w / lm_w) * 100:+.1f}%), "
          f"RMSE {rf_r:.1f}k vs {lm_r:.1f}k ({(1 - rf_r / lm_r) * 100:+.1f}%)")
print("\nChart files:")
for f in dbutils.fs.ls(FIG_DIR):
    print(" ", f.name)
