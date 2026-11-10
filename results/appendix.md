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

## A2. Random Forest: training populations and clue sets (notebook 03d, Oct 20, 2026)

Run output: [`run_exports/03d_broad_vs_local.html`](../run_exports/03d_broad_vs_local.html) (run Oct 20, 12:00-12:21 AM
Pacific). Code: [`notebooks/appendix/03d_broad_vs_local.py`](../notebooks/appendix/03d_broad_vs_local.py).

**Matched setup:** Random Forest only, same clues except where noted, same UPS + FedEx LAX scoring rows for every version
(checked: 323 / 354 / 150 rows), each version tuned on 2024 (depth 6/8/10 x min rows per leaf 10/50), 3 seeds each
(42, 1, 2). **Exploratory:** 2025 had already been looked at.

| Version | What changes vs the main setup (4) | Training rows | 2025 both [best-worst seed] | 2025 UPS | 2025 FedEx | 2026 H1 both |
|---|---|---|---|---|---|---|
| 1 National | Training population | 1,048,094 | 0.1038 [0.1006-0.1065] | 0.1116 | 0.1013 | 0.0765 |
| 2 UPS+FedEx, all airports | Training population | 395,448 | 0.1032 [0.1007-0.1048] | 0.1063 | 0.1022 | 0.0757 |
| 3 All carriers at LAX | Training population | 39,158 | **0.0990** [0.0980-0.0995] | 0.1184 | **0.0929** | 0.0799 |
| **4 UPS+FedEx at LAX (main)** | - | 6,441 | 0.1038 [0.1018-0.1058] | 0.1144 | 0.1005 | 0.0832 |
| 5 Same rows as 4, without 4 wider-total clues | Clue set (not population) | 6,441 | 0.1000 [0.0995-0.1005] | 0.1191 | 0.0940 | **0.0786** |
| same as last month | | | 0.1128 | 0.1389 | 0.1046 | 0.1059 |

Version 5 drops `carrier_wt_lag1`, `carrier_yoy_growth`, `origin_out_wt_lag1` and `dest_in_wt_lag1`. Scoring rows
are 25 UPS and 37 FedEx routes in 2025 (route = carrier + origin + destination, each direction separate).

- **Rule set before running** (2025, both carriers, compared with national only): a version wins only if its worst seed
  beats the other's best seed, else tie. Printed verdicts: national vs 2 **tie**, vs 3 **version 3 wins**, vs 4 **tie**,
  vs 5 **version 5 wins**. Separate seed ranges show the gap held across the 3 seeds tested; they are not a
  significance test.
- **Compared with the main setup (4), applied afterward:** versions 3 and 5 had lower combined and FedEx 2025 WAPE, but
  higher UPS WAPE. This comparison against version 4 was not part of the pre-set verdict, so it is exploratory.
- Removing the four carrier-wide and airport-wide clues (5 vs 4) improved combined (0.1038 -> 0.1000) and FedEx
  (0.1005 -> 0.0940) 2025 WAPE and worsened UPS (0.1144 -> 0.1191). It tests those four clues together, not the two
  airport-total (competitor) clues alone, and the remaining clues still assume last month's data arrives in time.
- Every version beat "same as last month" in 2025 and 2026 H1.
- **Paper line:** "An exploratory Random Forest comparison (notebook 03d) also tried a broader training population (all
  carriers at LAX) and a version without four clues built from carrier-wide and airport-wide totals. Both had lower
  combined 2025 WAPE than our main configuration, though not on the UPS-LAX slice. We therefore do not claim the main
  configuration is optimal. Every version beat 'same as last month.'"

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

Notebook 01 cell G, run Nov 9, 2026. Compares T-100 yearly totals with LAWA's airline market share reports
(arrivals + departures, cargo in + out, all service classes). Saved output:
[`run_exports/01_cell_G_lawa_cross_check.txt`](../run_exports/01_cell_G_lawa_cross_check.txt).

| Carrier | Year | Flights T-100 vs LAWA | Gap | Cargo (M lbs) T-100 vs LAWA | Gap |
|---|---|---|---|---|---|
| UPS | 2021 | 1,415 vs 1,424 | -0.6% | 91.03 vs 90.93 | +0.1% |
| UPS | 2025 | 2,046 vs 2,054 | -0.4% | 142.17 vs 139.85 | +1.7% |
| FedEx | 2021 | 9,183 vs 10,110 | **-9.2%** | 724.23 vs 720.99 | +0.4% |
| FedEx | 2025 | 5,643 vs 5,854 | -3.6% | 449.74 vs 446.41 | +0.7% |

**Line for the paper:** "Yearly cargo totals in T-100 match LAX airport (LAWA) reports within 1.7% for both UPS and
FedEx in 2021 and 2025. UPS flight counts match within 1%; FedEx flight counts are 3.6-9.2% lower in T-100."

- What we predict is cargo weight, and that is the part that matches closely.
- We did not look into why FedEx flight counts are lower in T-100. Don't give a reason as fact.
- This supports the data being plausible. It does not show the forecasts are accurate.
- Only 2 years and 2 carriers were compared, not every row.
- The 8 LAWA numbers typed into cell G were **confirmed against the LAWA PDFs on Nov 9, 2026** (all match):

  | | 2021 report (Jan-Dec) | 2025 report (Jan-Dec) |
  |---|---|---|
  | UPS revenue-related operations | 1,424 | 2,054 |
  | UPS air freight + air mail (tons) | 37,376.2 + 8,086.9 = 45,463.1 (= 90.93M lbs) | 33,317.5 + 36,606.7 = 69,924.2 (= 139.85M lbs) |
  | FedEx revenue-related operations | 10,110 | 5,854 |
  | FedEx air freight (tons); air mail | 360,496.3 (= 720.99M lbs); 0.0 | 223,203.6 (= 446.41M lbs); 0.0 |

  Tons x 2,000 = lbs. Sources: LAWA "LAX Airline Market Share Summary for January 2021 to December 2021"
  (<https://devd.lawa.org/sites/lawa/files/documents/airlshare%202021.pdf>) and "... January 2025 to December 2025"
  (<https://www.lawa.org/sites/lawa/files/2026-01/airlshare.pdf>), both linked from LAWA's market share statistics page.
  Cell G used 223,204 tons for FedEx 2025 (the 223,203.6 figure rounded); the result is 446.41M lbs either way.

## D. Not in the presentation

- Notebook 05 (Amazon-linked growth, fullness forecast, ramp workload): written, not run.
- Notebook 07 (classifier for months with no recorded G/P flights): run Oct 23, kept out of scope.
