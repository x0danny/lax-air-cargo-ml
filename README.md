# Forecasting UPS and FedEx Air Cargo at LAX with Spark ML

**CIS 5560 Introduction to Big Data Science, Cal State LA (Dr. Woo), Fall 2026, Team 2:**
Edward Salame, Soliman Wahab, Daniel Ramirez

> **Question:** How many pounds of cargo (freight + mail) will each UPS or FedEx route into or out of LAX carry
> **next month**? And can a Spark ML model beat the simplest guess, "same as last month"?

---

## The short version

| | |
|---|---|
| **Data** | U.S. DOT / BTS **T-100** air carrier statistics, Jan 1990 - Jun 2026. 3 tables, 24 files, **2.58 GB, 22.0 million rows** (proof: [`data/size_report.txt`](data/size_report.txt)) |
| **What we predict** | Next month's cargo weight (freight + mail, lbs) for each UPS (5X) and FedEx (FX) route touching LAX, all-cargo flights only (service classes G/P) |
| **Models (Spark ML)** | Linear Regression, Generalized Linear Regression (Poisson), Decision Tree, Random Forest, Gradient-Boosted Trees |
| **Bar to beat** | 3 simple baselines: same as last month, 12-month average, same month last year |
| **Main result** | **Random Forest had the lowest WAPE: about 8% less error than "same as last month" in the 2025 exploratory backtest**, on Databricks and on the lab cluster. The other 4 models did *worse* than "last month" in 2025. |
| **Across years** | Year-by-year backtest 2010-2023 (each year trained only on earlier years): RF beat "last month" in **all 14 years**, but **Linear Regression did as well or better overall** (lowest of all 8 methods in 9 of 14 years vs RF's 4); RF was lowest in 2020-2023. Run on Databricks (notebook 10). See [`results/rolling_backtest.md`](results/rolling_backtest.md). |
| **Case study** | UPS LAX -> Louisville (SDF): the route went from ~2M to 6-7M lbs/month; mail was ~3/4 of the 2024-25 growth. RF did worse than "last month" over 2024 as a whole (including every month Apr-Oct), then beat it by 23.1% over 2025. |
| **Platforms** | Databricks Free Edition (Spark 4.2.0) for data engineering + models; the CIS 5560 lab cluster (`spark-submit`, YARN, HDFS, Spark 3.5.6) to reproduce the models |

Detailed results: [`results/`](results/). Words we can and can't use: [`docs/WORDING_RULES.md`](docs/WORDING_RULES.md).

**Team: start here ->** [`docs/TEAM_BRIEFING.md`](docs/TEAM_BRIEFING.md) (what we built, how we got here, results to cite, next steps for the paper and slides). Every result as a CSV, by experiment: [`paper_kit/`](paper_kit/).

---

## How the pipeline fits together

```
BTS website (24 zip files, browser download)
   |  scripts/t100_setup.sh  -> sorts files, writes data/size_report.txt (2.576 GB)
   v
Databricks Volume /Volumes/workspace/default/t100_raw/
   |  01_ingest_clean      22.4M raw rows -> 22.0M clean rows (overlap months de-duplicated)
   |  02_features_labels   route-month rows, next-month label, clues, baselines, time split
   |                       -> 1,160,994 prepared rows across ALL splits (not all are training rows)
   |  03_models_national   5 models on all U.S. routes (appendix result + prepares t100_model_prepped)
   |  03e_lax_only_models  ** MAIN: 5 models trained on 6,441 UPS+FedEx LAX route-months **
   |                       + CrossValidator, TrainValidationSplit, permutation importance on the LAX RF
   |  03f_seasonal_baseline  seasonal naive baseline vs RF on 03e's saved predictions (no training)
   |  06_form41_cost       Form 41 cost per airborne hour -> estimated $/lb, unused capacity
   |  08_lax_sdf_walkthrough  ** UPS LAX -> SDF month by month **
   |  09_export_lax_rows   exports the 7,268 LAX rows -> data/lax_rows.parquet
   v
Lab cluster (HDFS /user/<you>/t100/)
   |  spark-submit --master yarn scripts/lax_models_submit.py   (2.4 min)
   v
spark_submit/  run.log, model_scores.csv, predictions.csv
               (data checks match Databricks; scores close, not identical)

Databricks (same t100_lax_rows table)
   |  10_rolling_backtest   year-by-year backtest 2010-2023 (each year trained only on earlier years)
   v
rolling_backtest/  run output, yearly + pooled tables (CSV); chart in figures/
```

**One row in the model** = one carrier x origin x destination x month (e.g. *UPS, LAX -> SDF, March 2024*).
Its **label** is the next month's freight + mail (April 2024). All its clues describe March 2024 or earlier.
We assume those month-end numbers were in hand when forecasting. In reality BTS publishes them months later, so
this is a backtest, not something a planner could have run live.

The data is **monthly totals** (one row = all of a carrier's flights on a route in a month, by aircraft type), not
individual flight records. The domestic **market** table is BTS's on-flight market (where cargo was loaded and
unloaded under one flight number). It does not show a package's full journey or final destination.

---

## Main results (UPS + FedEx LAX, notebook 03e, Databricks)

WAPE = total **absolute** forecast error (sum of |forecast - actual|, so over- and under-predictions don't cancel) /
total actual pounds. **Lower is better.** It is *not* "% accuracy". `(+8.0%)` = 8.0% less error than "same as last
month". Random Forest and GBT = average of 3 seeds, each scored separately. **2025 is an exploratory backtest**: we
looked at it many times while building, so it is not an untouched test.

| Model | 2025 both | 2025 UPS | 2025 FedEx | 2026 H1 both | 2026 H1 UPS | 2026 H1 FedEx |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.1038 (+8.0%)** | **0.1144 (+17.6%)** | **0.1005 (+3.9%)** | **0.0832 (+21.4%)** | 0.0879 (+21.9%) | **0.0817 (+21.2%)** |
| Decision Tree | 0.1288 (-14.2%) | 0.1589 | 0.1194 | 0.1288 | 0.1647 | 0.1170 |
| Gradient-Boosted Trees | 0.1404 (-24.4%) | 0.1743 | 0.1297 | 0.1251 | 0.1280 | 0.1241 |
| Linear Regression | 0.1416 (-25.5%) | 0.1665 | 0.1338 | 0.1020 (+3.7%) | 0.0911 | 0.1055 |
| GLR (Poisson) | 0.1807 (-60.1%) | 0.2772 | 0.1503 | 0.1637 | 0.2439 | 0.1373 |
| *same as last month* | *0.1128* | *0.1389* | *0.1046* | *0.1059* | *0.1125* | *0.1037* |
| *12-month average* | *0.1537* | *0.1540* | *0.1536* | *0.0866* | ***0.0854*** | *0.0870* |
| *same month last year* | *0.2759* | *0.3010* | *0.2680* | *0.1169* | *0.1228* | *0.1150* |

Rows scored: 2024 = 323, 2025 = 354 (UPS 128 / FedEx 226), 2026 H1 = 150 route-months. Training: 6,441 route-months
(Oct 2003 - Dec 2023; UPS 1,323 / FedEx 5,118; 242 routes).

**RF is best by WAPE, not by every measure.** By RMSE (which punishes a few big misses more), "last month" wins
FedEx 2025 and the 12-month average wins all-LAX 2026 and UPS 2026. See [`results/03e_main_models.md`](results/03e_main_models.md).

---

## Repository map

| Folder | What's in it |
|---|---|
| [`notebooks/`](notebooks/) | The notebooks in the presentation. Each one comes two ways: `.py` (Databricks source; import this into Databricks) and `.ipynb` (same code; easy to read on GitHub). |
| [`notebooks/appendix/`](notebooks/appendix/) | Supporting / older work: 03b July 2026 check, **03c CV/TVS/permutation on the national RF** (not the LAX model; label it "national" if shown), 03d training-pool test, 04 national case study, 05 business insights (not run, not presented), 07 route-activity classifier (not presented). |
| [`scripts/`](scripts/) | `t100_setup.sh` (sort + measure raw files), `t100_all.sh` (download attempt + unzip + measure), `lax_models_submit.py` (the spark-submit job), `databricks_to_ipynb.py` (rebuilds the .ipynb files). |
| [`rolling_backtest/`](rolling_backtest/) | Year-by-year backtest 2010-2023 (Databricks, notebook 10): full run output and the result tables as CSV. Write-up: [`results/rolling_backtest.md`](results/rolling_backtest.md). |
| [`spark_submit/`](spark_submit/) | Evidence from the lab cluster run: `run.log`, `model_scores_csv/`, `predictions_csv/`. |
| [`data/`](data/) | `lax_rows.parquet` (the 7,268 model-ready LAX rows, 1.8 MB), `size_report.txt`, and [download directions](data/README.md). Raw BTS data is **not** committed (2.58 GB). |
| [`results/`](results/) | Results write-ups for the paper and slides. |
| [`docs/`](docs/) | `TEAM_BRIEFING.md` (team briefing + next steps), `WORDING_RULES.md` (say this / not this), `RUBRIC_CHECKLIST.md` (what's done, what's left). |
| [`figures/`](figures/) | Charts. Two data charts + the notebook 08 SDF forecast chart are for the main slides; four are from the **national** model (appendix only). See [`figures/README.md`](figures/README.md). |
| [`run_exports/`](run_exports/) | HTML exports of Databricks runs **with printed outputs** (01, 02, 03, 03b, 03c, 04 from Oct 18; 03e, 06, 08, 09, 10 from the final runs). See [`run_exports/README.md`](run_exports/README.md).. Download and open in a browser. |

---

## How to rerun everything

### A. Data engineering + models on Databricks (Free Edition)

1. **Get the data.** Easiest: download the team's exact copies from [Google Drive](https://drive.google.com/drive/folders/1BztwA-x7Ka_CnKX1P8x16fETiZ78XmKj?usp=sharing) (`for_team/t100_raw/`,
   already sorted into the three folders, 351 MB zipped; `for_team/form41_raw/` for notebook 06).
   Or download fresh from BTS: follow [`data/README.md`](data/README.md) (24 zip files, unzip, then
   `bash scripts/t100_setup.sh` sorts them and prints the size report). BTS can revise old data, so a fresh download
   may differ slightly from what we ran.
2. **Set up Databricks (once).** In a new SQL cell or the SQL editor run:
   ```sql
   CREATE VOLUME IF NOT EXISTS workspace.default.t100_raw;
   CREATE VOLUME IF NOT EXISTS workspace.default.form41_raw;
   ```
   (Or in the UI: Catalog > `workspace` > `default` > Create > Volume.) Then upload:
   - the three T-100 folders (`domestic_market/`, `domestic_segment/`, `international_segment/`) into the `t100_raw` volume
   - the four Form 41 `.asc` files into the `form41_raw` volume (only needed for notebook 06)

   The notebooks create their working folders inside `t100_raw` on their own (`figures/` for charts and exports,
   `tmp_ml/` for CV/TVS). All tables are saved to `workspace.default`. Every notebook runs on Serverless compute.
3. **Import** the `.py` notebooks (Workspace > Import > File). Run them **in this order**:

| Order | Notebook | Saves |
|---|---|---|
| 1 | `01_ingest_clean` | `t100_segment`, `t100_market` |
| 2 | `02_features_labels` | `t100_route_month`, `t100_model_rows` (1,160,994 rows, all splits), `t100_baseline_scores` |
| 3 | `03_models_national` | `t100_model_prepped` (needed by every notebook after this), national results |
| 4 | `03e_lax_only_models` | **main results**: `t100_lax_rows`, `t100_lax_predictions`, `t100_lax_model_scores`, plus CV/TVS (Step 6) and permutation importance (Step 7) on the LAX RF (15-30 min) |
| 4b | `03f_seasonal_baseline` | seasonal baseline vs RF (`t100_lax_seasonal_scores`); reads 03e's tables, no training, a few minutes |
| 5 | `06_form41_cost` | cost tables; needs the Form 41 files (see `data/README.md`) |
| 6 | `08_lax_sdf_walkthrough` | SDF month table + chart (no training) |
| 7 | `09_export_lax_rows` | `lax_rows.parquet` for the cluster |
| 8 | `10_rolling_backtest` | year-by-year backtest 2010-2023 (needs `t100_lax_rows`; about 1 h 40 min on Free Edition; re-running skips saved years) |

Optional: `appendix/03c_cv_tvs_permutation_national` runs the same tools on the **national** RF.
Appendix order if you run them: 03b, 03c and 03d after 03; 04 after 03b and 03c; 07 after 03e. 03b also needs the
July 2026 file (see `data/README.md`, section 3) and the table `t100_forecast_jul2026_oct17`, which 03's Step 0 creates
only when an earlier 03 run already exists. On a fresh workspace, run 03 twice to get it. That rerun is no longer a
blind check (July is already public), so the saved Oct 17 result in `run_exports/03b_score_july2026.html` is the one to cite.

Free Edition notes: Serverless has no `.cache()` (notebooks save and re-read tables instead); Spark's CV/TVS need
`SPARKML_TEMP_DFS_PATH` set to a Volume folder (03e and appendix 03c do this).

### B. Reproduce the models on the lab cluster (spark-submit)

You can skip Part A: `data/lax_rows.parquet` is already the exported file.

```bash
# from your laptop: copy the script and the data to the cluster
scp scripts/lax_models_submit.py data/lax_rows.parquet <user>@<cluster-ip>:~

# on the cluster
hdfs dfs -mkdir -p t100
hdfs dfs -put -f lax_rows.parquet t100/
spark-submit --master yarn lax_models_submit.py --input t100/lax_rows.parquet --output t100/out 2>&1 | tee run.log

# bring the results back
hdfs dfs -get t100/out/model_scores_csv t100/out/predictions_csv .
```

Add `--tune` to redo 03e's whole grid search on the cluster (slower). The script stops if the data check fails
(2025 "last month" WAPE must be 0.1128, the same as Databricks).

**What the Nov 7 run showed:** the job ran successfully on YARN (Spark 3.5.6, Python 3.6.8, 2.4 minutes). The reported
data checks match Databricks, and results are broadly similar: Decision Tree and Linear Regression match to 4 decimals,
Random Forest 0.1035 vs 0.1038, GBT and GLR differ more. The causes of the differences were not isolated. Details:
[`results/09_spark_submit.md`](results/09_spark_submit.md).

---

## Limits (say these out loud)

- **Backtest, not a live tool.** Each forecast assumes last month's numbers were already in hand. BTS actually publishes
  months later, and a carrier would not see its competitors' numbers.
- **Monthly totals only.** Nothing here can speak to a single flight, shift, can or night of loading.
- **2025 is an exploratory backtest**: it was looked at many times while building the project, not an untouched test.
  The 2010-2023 year-by-year backtest checks consistency across years, but it was designed after seeing 2024-2025, so
  it is exploratory too, and its years are not independent tests.
- **Only routes that flew the month before can be forecast.** Brand-new and restarting routes were 0.75% of UPS+FedEx
  LAX weight in 2025.
- **Small slices.** 2025 has 128 UPS and 226 FedEx route-months. Per-carrier numbers are hints, not proof.
- **Missing month = 0** is an assumption; a reporting gap can look like zero cargo.
- **Costs (notebook 06) are estimates**: fleet-average cost per airborne hour x hours flown, not UPS's or FedEx's real bill.

## Data source

Bureau of Transportation Statistics, T-100 Data Bank 28DS / 28DM / 28IS (World Area Code versions):
<https://www.bts.gov/airline-data-downloads>. Form 41 Schedule P-5.2 (cost layer): BTS Data Bank 10 archives.
The team's original copies of all files used: <https://drive.google.com/drive/folders/1BztwA-x7Ka_CnKX1P8x16fETiZ78XmKj?usp=sharing>.
No UPS or FedEx internal data is used anywhere in this project.
