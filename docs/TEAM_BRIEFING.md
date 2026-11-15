# Team 2 briefing: LAX air cargo ML - what we built and what's next

For Edward and Soliman (as of Nov 10, 2026). Every number here comes from `results/` and `run_exports/`.
**All results as CSV files, grouped by the 4 experiments: [`paper_kit/`](../paper_kit/README.md).**
Rules for every sentence in the paper and slides: [`WORDING_RULES.md`](WORDING_RULES.md).

## 1. The short version

The modeling is done: data engineering, 5 Spark ML models, every check, and a rerun of the models on the lab cluster
are on `main`. What's left is the **4-5 page paper** and the **slides**. Write the paper and slides from `results/` and follow `docs/WORDING_RULES.md`, because the numbers are easy to overstate.

The one-sentence finding: a Random Forest forecasting next month's UPS/FedEx cargo pounds on LAX routes had about
**8% less error than "same as last month" in 2025**, but "last month" is a very strong baseline and most models did not
beat it.

### Next steps, in order

- [ ] Get Dr. Woo's full grading rubric and the due dates for paper, slides and presentation. We have only seen part of
      the rubric (project instructions + items seen Oct 18).
- [ ] Pick 3 related-work papers. Missing them costs **30 points**. Candidates in section 6.
- [ ] Draft the paper from `results/` (outline in section 6).
- [ ] Build the slides: **28 pt minimum font**, a data URL slide, a hardware/software specs slide (order in section 6).
- [ ] Add `paper/` and `slides/` folders to this repo.
- [ ] Daniel checks every number and claim against `results/` and `WORDING_RULES.md` before anything is submitted.
- [ ] Ask Dr. Woo whether the README's "How to rerun" section counts as the tutorial markdown.
- [ ] Daniel confirms Dr. Woo's approval of the UPS/FedEx LAX focus is on record.

**Suggested split:** Daniel owns the numbers, the review pass, and presenting the results and the
UPS LAX -> SDF case (he works the ramp). Edward and Soliman own the paper and slides; one way to split is one leads the
paper, the other the slides, and each reviews the other's.

## 2. The project in plain words

**Question:** for each UPS or FedEx route into or out of LAX, how many pounds of cargo (freight + mail) will it carry
next month? Can a Spark ML model beat the simple guess "same as last month"?

A ramp lead who plans tonight from last night is usually close, because routes don't change much month to month. The
project asks whether a model can learn *when* that guess goes wrong: peak season, the January drop, a route growing fast.

**What it is not:** no forecast for a night, shift, flight or container. Monthly only. It measures forecast error, not
money saved, and doesn't show UPS or FedEx would plan better with it.

### Data

BTS T-100: monthly traffic reports carriers file with the U.S. DOT. Public; no UPS/FedEx internal data. One row = one
carrier, route, aircraft type and month, added up (e.g. UPS, LAX->SDF, March 2024: 36 departures, 1.89M lbs freight,
0.50M lbs mail).

| Table | Size | Clean rows |
|---|---|---|
| Domestic segment | 1.449 GB | 11,285,548 |
| Domestic market | 0.747 GB | 7,878,931 |
| International segment | 0.380 GB | 2,840,270 |
| **Total (24 files, Jan 1990-Jun 2026)** | **2.576 GB** | **22,004,749** |

| Stage | Rows |
|---|---|
| Raw | 22,420,956 |
| Clean (duplicate overlap months removed) | 22,004,749 |
| Route-month rows, all U.S. carriers, all years (notebook 02) | 1,160,994 |
| UPS + FedEx rows touching LAX | 7,268 |
| Training rows (Oct 2003-Dec 2023) | **6,441** |

The PySpark engineering ran on all 22 million rows; the models train on 6,441 UPS/FedEx LAX route-months. Dr. Woo
approved this focus on Oct 20 and said the PySpark filtering counts as the data engineering.

### How the test works

- **Target:** next month's freight + mail pounds for a route.
- **Clues:** 31 numbers (last month, 12 months ago, averages, departures, aircraft size, how full by weight, season,
  carrier and airport totals) + carrier, origin, destination, aircraft type.
- **Time split:** train Oct 2003-Dec 2023, tune on 2024, score 2025 and Jan-Jun 2026. Never shuffled across time.
- **5 models:** Linear Regression, GLR (Poisson), Decision Tree, Random Forest, Gradient-Boosted Trees.
- **3 baselines:** same as last month, 12-month average, same month last year. "Same as last month" is the bar.
- **Main score:** WAPE = total absolute miss / total actual pounds (lower is better). RMSE, MAE and R2 also reported.

## 3. How we got here

Each change came from a test or a review, not from wanting a better-looking number.

| When | What happened | Why it matters for the paper |
|---|---|---|
| Oct 7 | Settled on T-100 cargo-weight forecasting for UPS vs FedEx at LAX, plus a cost layer | Public data only |
| Oct 13 | Abstract submitted | Original plan trained on all U.S. routes |
| Oct 18 | First full pipeline run on Databricks (01-03, national model) | National result kept as an appendix |
| Oct 19 | Plan locked: forecasting + "when does ML beat a simple baseline" + small Form 41 cost piece | Cost is descriptive, not "savings" |
| Oct 20 | Tested whether all-U.S. training helps LAX (03d). It didn't clearly help, so scope narrowed to UPS + FedEx at LAX. Dr. Woo approved in class | Why 6,441 training rows from 2.58 GB |
| Oct 23-30 | Got OpenSky flight-tracking access; decided **not** to use it | Not in the paper |
| Nov 4 | Dr. Woo asked for spark-submit on the lab cluster (HDFS + YARN) | Led to the cluster rerun |
| Nov 5 | Final scope: UPS LAX -> SDF (Louisville hub) as the one route explained in detail | One case study, not two projects |
| Nov 7 | Models rerun with spark-submit on YARN (2.4 min). Year-by-year backtest 2010-2023 | Not just a 2025 fluke; LR just as strong long-run |
| Nov 7 | Outside review of all wording -> `docs/WORDING_RULES.md` | Paper must follow these |
| Nov 9 | LAWA (LAX airport) cross-check confirmed against LAWA's PDFs; repo audit | Cargo pounds within 1.7% |
| Nov 10 | Dr. Woo's Lab 10: run code with spark-submit / PySpark CLI for the term project | Already done Nov 7 (section 6a) |

**The honest part:** 2025 was looked at many times while the design changed, so we call it an *exploratory backtest*,
not an untouched test. That's why the 2010-2023 backtest was run.

## 4. Results to cite

### Main table (notebook 03e, WAPE; % = vs "same as last month")

| Model | 2025 both | 2025 UPS | 2025 FedEx | Jan-Jun 2026 both |
|---|---|---|---|---|
| **Random Forest** | **0.1038 (+8.0%)** | 0.1144 (+17.6%) | 0.1005 (+3.9%) | 0.0832 (+21.4%) |
| Decision Tree | 0.1288 (-14.2%) | 0.1589 | 0.1194 | 0.1288 |
| Gradient-Boosted Trees | 0.1404 (-24.4%) | 0.1743 | 0.1297 | 0.1251 |
| Linear Regression | 0.1416 (-25.5%) | 0.1665 | 0.1338 | 0.1020 (+3.7%) |
| GLR (Poisson) | 0.1807 (-60.1%) | 0.2772 | 0.1503 | 0.1637 |
| *Same as last month* | 0.1128 | 0.1389 | 0.1046 | 0.1059 |
| *12-month average* | 0.1537 | 0.1540 | 0.1536 | 0.0866 |
| *Same month last year* | 0.2759 | 0.3010 | 0.2680 | 0.1169 |

- RF and GBT: 3 seeds, each scored, then scores averaged. All 3 RF seeds beat last month in 2025.
- 2026 H1: RF is 21.4% better than last month but only ~3.9% better than the 12-month average. Always name the baseline.
- Permutation importance: month of year and same-month-last-year matter most. Seasonality is *plausible*, not proven.
- **Seasonal baseline (notebook 03f, added Nov 14 after review):** "last month x last year's change for that month."
  RF beat it in 2025 (0.1038 vs 0.1268; the seasonal rule was also worse than last month) and 2024; tie in Jan-Jun 2026
  (0.0832 vs 0.0836). Answers "isn't RF just learning the calendar?" Details: `results/03f_seasonal_baseline.md`.

### Year-by-year backtest 2010-2023 (notebook 10)

| Model | Pooled WAPE | vs last month | Years lowest of all 8 |
|---|---|---|---|
| Linear Regression | 0.0894 | +25.2% | 9 of 14 |
| Random Forest | 0.0901 | +24.5% | 4 of 14 (2020-2023) |
| GBT | 0.0970 | +18.8% | 0 |
| Same as last month | 0.1194 | - | 0 |

RF beat last month in all 14 years, **but LR was as good or better overall**. "RF is the best model" is false; "only RF
beat the baseline" is true for 2025 only.

### UPS LAX -> SDF case study (notebook 08)

| | 2024 | 2025 |
|---|---|---|
| Total cargo | 44.93M lbs | 72.33M lbs |
| Departures | 664 (55/mo) | 829 (69/mo) |
| Full by weight | ~83% | ~92% |
| Mail share | ~39% | ~52% |
| WAPE: same as last month | 12.50% | 10.18% |
| WAPE: Random Forest | 13.76% (worse) | 7.83% (better) |

- Mail accounts for about three-quarters of the 2024-25 growth; mail jumped the month UPS won the USPS contract
  (Apr 2024). Don't say the contract *caused* it.
- RF did worse than last month every month Apr-Oct 2024. Its 2025 edge came almost entirely from January and December.

### Cost, cluster, data check

- **Cost (06, Form 41 estimates):** UPS LAX 2025 ~$75.0M, 142.2M lbs, **$0.53/lb**, 26% unused weight capacity.
  LAX->SDF 2025 ~$38,400 per flight, $0.44/lb, 8.1% unused. Allocations, not UPS's bill; exclude ramp labor, landing
  fees, sorting.
- **Cluster (09):** models rerun with spark-submit on YARN, Spark 3.5.6, 2.4 min. RF 2025 0.1035 vs 0.1038 Databricks;
  DT and LR matched to 4 decimals. Say "broadly similar," not "identical."
- **LAWA check:** T-100 cargo pounds within **1.7%** of LAX airport reports for UPS and FedEx, 2021 and 2025. FedEx
  flight counts 3.6-9.2% lower in T-100 (cause not checked; don't guess).

## 5. Our perspective

The story is not "ML wins." It is **"a simple guess is very hard to beat, and here is exactly when ML does and doesn't."**

| Shows | Does not show |
|---|---|
| RF ~8% less error than "last month" in 2025, Databricks and cluster | RF is "the best model" (LR ties or wins 2010-2023) |
| RF beat "last month" in all 14 backtest years | Statistical significance (none tested) |
| DT, GBT, LR, GLR lost to "last month" in 2025 | Why they lost (a guess, not tested) |
| On SDF, RF's 2025 edge came from Jan and Dec | RF "learned seasonality" or would catch the USPS ramp-up |
| Cargo pounds match LAX airport reports within 1.7% | Every one of 22M rows is correct |
| Estimated $/lb and unused weight capacity | Real UPS costs or savings |

**Limits for the paper:** BTS publishes ~2-3 months late (historical skill "assuming timely access to last month's
data," not a live tool) · 2025 is an exploratory backtest · 03e models not refit with 2024 · GLR varies slightly between
runs (0.1807 / 0.1773 / 0.1782, cause unknown, weakest in every run) · small slices (2025: 128 UPS, 226 FedEx
route-months) · 03d found two RF setups with lower combined 2025 WAPE (worse on UPS), so we don't claim ours is optimal;
every version beat "last month."

## 6. What's next

### 6a. Lab 10 (PySpark CLI / spark-submit): already covered

Lab 10 (Nov 10) teaches turning notebook code into a `.py` file, putting the data on HDFS, and running it with
`spark-submit` instead of a notebook, and says this is the method for the term project. We did exactly that on Nov 7:
`scripts/lax_models_submit.py` ran all 5 models with `spark-submit --master yarn`, reading its input from HDFS
(`results/09_spark_submit.md`).

The input on HDFS was the LAX model table (`lax_rows.parquet`, 7,268 rows, 1.7 MB) that the PySpark data engineering
built from the 2.58 GB raw data on Databricks. Dr. Woo approved that big-data-to-small-data step as part of the project
(Oct 20). How to say it in the paper and slides: "Data engineering on the 2.58 GB raw T-100 files ran in PySpark on
Databricks; the 5 models were rerun with spark-submit on YARN with HDFS input on the lab cluster."

Optional insurance, only if Dr. Woo says the raw data itself must be on HDFS: upload the 24 raw `.gz` files (351 MB on
Drive) with `hdfs dfs -put` and screenshot `hdfs dfs -du -h`. No code changes needed for that.

### 6b. Paper outline (4-5 pages)

| Section | Length | Pull from |
|---|---|---|
| 1. Introduction | 1/2 page | Section 1 here |
| 2. Related work (3 papers, required) | 1/2 page | Candidates below |
| 3. Data and data engineering (T-100, 2.58 GB, row funnel, LAWA check) | 3/4 page | `data/README.md`, `results/appendix.md` C |
| 4. Method (target, clues, split, 5 models, 3 baselines, WAPE) | 3/4 page | `results/03e_main_models.md` |
| 5. Results (main table, backtest, SDF) | 1 page | `03e_main_models.md`, `rolling_backtest.md`, `08_ups_lax_sdf.md` |
| 6. Cost layer | 1/4 page | `results/06_cost.md` |
| 7. Platform (Databricks + spark-submit on YARN/HDFS, specs, run time) | 1/4 page | `results/09_spark_submit.md` |
| 8. Limits and conclusion | 1/2 page | Section 5 here |
| References (3 papers, BTS T-100 + Form 41 URLs, LAWA PDFs) | - | `data/README.md`, `results/appendix.md` |

### 6c. Slide order (28 pt minimum)

1. The question, and why it matters on the UPS LAX ramp
2. Data: BTS T-100, 2.58 GB, **data URL slide** (`data/README.md`)
3. Pipeline: PySpark data engineering on 2.58 GB (Databricks 01-03e) -> export -> spark-submit on YARN/HDFS (models)
4. Target, time split, baselines ("same as last month" is the bar) + one line on the seasonal baseline (03f)
5. Main results (RF, best baseline, 2-3 other rows; full table in the paper) + "lowest WAPE, not best on every measure"
6. What the RF relies on (permutation importance)
7. Does it hold across years? `figures/04_rolling_backtest_wape_by_year.png`
8. UPS LAX -> SDF: route table, then forecast chart (`figures/03`)
9. Cost per pound (estimates) + cluster run and **specs slide**
10. Limits

### 6d. Related-work candidates (pick 3)

| Paper | Why it fits |
|---|---|
| Garg, Shukla & Wormer (2024), [Time series forecasting with high stakes: A field study of the air cargo industry](https://arxiv.org/abs/2407.20192), KDD MiLeTS workshop | Air cargo O&D demand forecasting; ML beat statistical baselines at a real carrier |
| Zhang & Jiang (2025), [Game-theoretic SHAP-driven interpretable forecasting of air cargo demand using Bayesian-optimized random forests](https://doi.org/10.3389/fphy.2025.1705687), *Frontiers in Physics* | RF on monthly air cargo data with feature-importance explanations |
| Makridakis, Spiliotis & Assimakopoulos (2022), "M5 accuracy competition: Results, findings, and conclusions," *Int. J. of Forecasting* | Tree models did well, simple baselines stayed hard to beat |
| Hyndman & Koehler (2006), "Another look at measures of forecast accuracy," *Int. J. of Forecasting* | Comparing against a naive forecast; choosing error measures |

The first two: abstracts read; skim the full papers before citing. The last two: cited from memory; confirm on Google
Scholar first.

### 6e. Open questions

- When are the paper, slides and presentation due? Any required paper format (IEEE, APA)?
- Who presents which slides, and how long is the talk?

## 7. Say / don't say (top rules)

| Say | Don't say |
|---|---|
| "RF had the lowest WAPE: about 8% less error than 'same as last month' in the 2025 exploratory backtest." | "RF was the best model." |
| "WAPE 0.10 = total absolute miss was 10% of total pounds." | "90% accurate." |
| "UPS 2025: about 15-18% better than last month." | One fixed UPS number |
| "21.4% less error than last month (2026 H1)." | A % without naming the baseline |
| "1,160,994 prepared route-month rows across all splits." | "Trained on 1.16M rows." |
| "Monthly aggregated records." | "Flight records" |
| "Mail jumped the month UPS won the USPS contract." | "The contract caused the growth." |
| "Estimated allocation from Form 41." | "UPS's cost" / "savings" |
| "Ran successfully on YARN; results broadly similar." | "Identical" / "proves" |

### Questions Dr. Woo is likely to ask

| Question | Short answer |
|---|---|
| 2.58 GB in, only 6,441 rows trained? | PySpark engineering ran on all 22.4M rows and built 1.16M route-months. Woo approved the UPS/FedEx LAX focus. |
| Why only LAX when national helped 4 of 5 models? | Scope was UPS/FedEx at LAX. For RF, national and LAX-only tied (0.1038). National comparison is in the appendix. |
| Did you tune until RF won? | RF was picked on 2024 before 2025 was scored, but the LAX design came after seeing 2025. So 2025 is "exploratory," and the 2010-2023 backtest was run (LR did as well). |
| Is 8% significant? | No test. Seeds, cluster run, 14/14 backtest years agree: consistency, not significance. |
| Why WAPE? | Misses can't cancel, and big routes count by their pounds. RMSE also reported, including where RF loses. |
| Leakage? | Notebook 02 checks every label is next month and every lag is the right month, and stops if not. Splits by time. |
| Could UPS use this? | Not as is: data 2-3 months late, monthly only, dollars are estimates. |

## 8. Where everything lives

| Path | What's in it | Use it for |
|---|---|---|
| `README.md` | Overview, how to rerun | Intro, tutorial question |
| `docs/RUBRIC_CHECKLIST.md` | Done / left, slide order | To-do list |
| `docs/WORDING_RULES.md` | Say / don't-say rules | Checking every sentence |
| `results/03e_main_models.md` | Main table, tuning, CV/TVS, permutation | Results |
| `results/rolling_backtest.md` | 2010-2023 results | Results |
| `results/08_ups_lax_sdf.md` | LAX -> SDF case | Case study |
| `results/06_cost.md` | Form 41 cost per pound | Cost |
| `results/09_spark_submit.md` | Cluster rerun + specs | Platform, specs slide |
| `results/appendix.md` | National model, 03d, LAWA check + PDF links | Data check, limits, references |
| `data/README.md` | BTS + Form 41 links, Drive raw-data link | Data URL slide, references |
| `figures/` | SDF freight vs mail, UPS vs FedEx, SDF forecast, backtest chart | Slides and paper |
| `notebooks/` | Code (01, 02, 03, 03e, 06, 08, 09, 10) as .py + .ipynb | Code screenshots |
| `run_exports/` | Saved notebook outputs (HTML) | Proof every number came from a run |

**Caution:** `spark_submit/run.log` has Daniel's lab username and cluster IPs. Fine while private; don't screenshot it.
