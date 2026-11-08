# Case study: UPS LAX -> Louisville (SDF), month by month (notebook 08)

Run Nov 7, 2026 on real data. Code: [`notebooks/08_lax_sdf_walkthrough.py`](../notebooks/08_lax_sdf_walkthrough.py).
**No new training:** it reads the 03e predictions for this one route. Direction is LAX -> SDF only.

Checks passed: 30 months (2024 = 12, 2025 = 12, 2026 = 6), RF and GBT have 3 seeds, the others 1, no duplicates, no
missing months, every model agrees on the actual value. Apr vs May 2026 (6,545,980 vs 6,546,444 lbs) look alike but have
a different freight/mail split, so they are **not** a duplicate.

## What happened on the route (slide table)

"Full" = total weight / total capacity for the period (by **weight**, not by space or can positions).
Freight and mail come from rounded monthly values, so they are approximate.

| UPS LAX -> SDF | Jul-Dec 2023 (before) | 2024 (climb) | 2025 (settled) |
|---|---|---|---|
| Total weight | 11.88M lbs (6 months) | 44.93M | 72.33M |
| Freight | ~10.72M | ~27.59M | ~34.73M |
| Mail | ~1.16M | ~17.35M | ~37.59M |
| Departures | 216 (36/month) | 664 (55/month) | 829 (69/month) |
| lbs per flight | ~55,000 | ~67,700 | ~87,200 |
| Capacity per flight | ~78,900 | ~81,400 | ~95,000 |
| Full by weight | ~70% | ~83.1% | ~91.9% |
| Mail share | ~10% | ~38.6% | ~52.0% |

- **2024 -> 2025: +27.40M lbs, of which ~20.24M was mail = about 74% of the growth.** Freight also grew about 26%.
- **March -> April 2024:** departures 36 -> 51, mail 0.50M -> 1.04M, freight 1.89M -> 1.76M (it fell). The April jump
  was all mail.
- Mail by month: Feb 2024 0.32M, Mar 0.50M, Apr 1.04M. Second step up: Sep 2.09M -> Oct 2.65M -> Dec 2024 3.15M.
- Outside fact: USPS awarded UPS its primary air cargo contract on Apr 1, 2024; it started Sep 30, 2024 (USPS statement).
- The main aircraft type code is 626 every month. **Why capacity per flight rose is not known** from this data.

## How each method did on this route (route WAPE, lower is better)

| Method | 2024 (picks settings) | 2025 test | 2026 Jan-Jun |
|---|---|---|---|
| Same as last month | **12.50%** | 10.18% | 8.00% |
| 12-month average | 36.77% | 15.81% | 6.72% |
| Same month last year | 43.46% | 37.88% | 10.11% |
| Random Forest (3-seed avg; seed range) | 13.76% (13.5-14.0) | **7.83%** (7.5-8.1) | 7.43% (7.3-7.7) |
| Linear Regression | 24.17% | 13.24% | **5.93%** |
| Decision Tree | 12.74% | 13.25% | 16.00% |
| GBT (3-seed avg; seed range) | 13.51% (10.9-15.1) | 15.43% (12.4-17.6) | 12.51% (8.6-15.9) |
| GLR (Poisson) | 29.26% | 29.39% | 28.32% |

**RF vs "same as last month":** -10.1% (2024, worse), **+23.1% (2025, all 3 seeds better)**, +7.1% (2026).
In 2026 both Linear Regression and the 12-month average beat RF on this route.

WAPE example, 2025: the route carried 72.33M lbs. "Last month" missed ~7.36M lbs in total over the 12 monthly guesses;
RF missed ~5.66M. That is ~1.7M lbs less miss.

## Findings (one route, descriptive)

1. **The 2024 climb: RF lost 7 months in a row (Apr - Oct 2024, 0 of 3 seeds each month).** Every month it predicted
   *below* last month's value, as if expecting a pullback that never came. In the 9 months that rose more than 5%,
   RF's average miss was 0.61M vs 0.53M for "last month". **Hypothesis:** the climb was mostly a new mail stream on a
   route that had been about 90% freight, and RF (trained on 2003-2023) had no history like that.
2. **2025: RF's whole edge came from about 2 months, January and December 2025 (peak season).** Jan 2025: RF missed
   0.42M vs 1.41M for "last month". Dec 2025: 0.28M vs 1.05M. The other 10 months were roughly even (~4.9M total miss
   each). This fits 03e's permutation importance (month of year and same month last year matter most), but it is not
   proven for these two months.
3. **Flat months (moved less than 5%): "last month" beats RF in every period.** Average miss in flat months: 2025 RF
   0.15M vs last month 0.05M; 2026 RF 0.22M vs last month 0.09M. Example May 2025: actual 6.635M, last month guessed
   6.628M, RF guessed 6.390M.
4. Seeds: RF is stable (narrow range). GBT moves a lot from seed to seed.
5. Linear Regression was best in 2026 H1 but -93% vs last month in 2024 and -30% in 2025, so it is not consistent, and
   2026 is only 6 months.
6. SDF vs all LAX routes: RF +23% on SDF in 2025 vs ~+8% all-LAX; +7% on SDF in 2026 vs ~+21% all-LAX. Different routes,
   same scoring method, so the numbers are expected to differ.

## Wording rules for these results

- One-month-ahead forecasts, made each month with last month's actual as input (assumes timely data). **Not** 30 months
  predicted in advance from Dec 2023.
- "Fuller" is OK for SDF (capacity was checked), but it means **by weight**, not container positions or space.
- OK: "Mail accounts for about three-quarters of the 2024-25 growth." OK: "Mail jumped the month UPS won the USPS
  contract." **Not OK:** "The USPS contract caused it."
- Error reductions are **forecast error**, not freight or money saved.
- "Majority of RF runs beat last month" counts wins, not size. RF can win most months and still lose the period on one
  big miss.
