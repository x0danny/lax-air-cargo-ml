# Appendix results (not the main story)

## A. National models (notebook 03, Oct 18, 2026)

Same 5 models trained on **all U.S. all-cargo routes**. Notebook 02 prepared 1,160,994 route-month rows across **all**
splits; the models trained on the Oct 2003 - Dec 2023 part. 2025 (exploratory backtest), all routes:

| Model | WAPE | RMSE (k lbs) | vs last month |
|---|---|---|---|
| Random Forest (depth 10) | **0.1766** | 483.5 | **+10.0%** |
| GLR (Poisson) | 0.1827 | 484.8 | +6.9% |
| GBT (depth 4) | 0.1836 | **481.3** | +6.5% |
| Decision Tree (depth 6) | 0.1844 | 504.3 | +6.1% |
| Linear Regression | 0.1989 | 497.4 | -1.4% |
| same as last month | 0.1963 | 554.2 | - |

RF across 6 fits (seed 42 + seeds 1-5): 10.0-10.3% better than last month on all routes. A seed range is not a
significance test. Full-train fit seconds (training part only): LR 21.9, GLR 221.7, DT 13.7, RF 74.6, GBT 96.8.
Run outputs: [`run_exports/03_models.html`](../run_exports/03_models.html).

**Why the main results use LAX-only training instead:** Dr. Woo approved focusing on UPS and FedEx at LAX. Notebook 03d
(Random Forest only, 5 training pools, 3 seeds each) did not show national training reliably beating LAX-only training
for RF on the LAX rows, so 03e trains on the LAX rows. The national run stays as context. See the national vs LAX-only
table at the end of [`03e_main_models.md`](03e_main_models.md).

## B. July 2026 frozen check (notebook 03b, national model)

The national RF's July 2026 forecast was saved on Oct 17 before the July data was downloaded, then scored once.
Domestic routes only, one month.

| Slice | Rows | Last month WAPE | RF WAPE | 12-mo avg WAPE | RF vs last month |
|---|---|---|---|---|---|
| All domestic | 2,642 | 0.110 | 0.111 | 0.178 | ~1% worse WAPE; RMSE ~2.7% better (near-tie) |
| UPS-LAX | 7 | 0.114 | 0.082 | **0.062** | 28% better (but 12-mo avg 45.5% better) |
| FedEx-LAX | 19 | **0.070** | 0.084 | 0.133 | 21% worse (mostly LAX -> MEM) |

UPS LAX -> SDF July 2026: June 5.70M, forecast 5.99M, actual 6.20M (RF off 211k, "same as June" off 506k).
The UPS and FedEx slices are 7 and 19 routes in one month: a case study, not a stable score.

## C. Outside cross-check: LAWA (LAX airport) reports

| | 2021 | 2025 |
|---|---|---|
| UPS operations, LAWA vs T-100 | 1,424 vs 1,415 | 2,054 vs 2,046 |
| UPS freight + mail, LAWA vs T-100 | 90.93M vs ~91.0M lbs | 139.85M vs 142.2M lbs (+1.7%) |

FedEx cargo is within ~0.7% of LAWA (FedEx flight counts differ ~3.6%). Line for the paper: "Yearly cargo totals match
LAX airport reports within about 2% for UPS and FedEx." That supports the data being plausible, not the forecast being
accurate.

**Evidence status:** the comparison code is notebook 01, cell G (UPS); the numbers above are from the Oct 18 run notes.
The printed output of cell G is **not** in this repo (`run_exports/01_ingest_clean.html` was exported before that cell
was added). Rerun cell G and save its output (and the FedEx comparison) before citing these numbers in the paper.

## D. Not in the presentation

- Notebook 05 (Amazon-linked growth, fullness forecast, ramp workload): written, not run.
- Notebook 07 (classifier for months with no recorded G/P flights): run Oct 23, kept out of scope.
