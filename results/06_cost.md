# Cost layer: Form 41 estimated cost per pound and unused capacity (notebook 06)

Run Oct 22, 2026. Code: [`notebooks/06_form41_cost.py`](../notebooks/06_form41_cost.py).

**What it is:** UPS and FedEx report to the DOT what each aircraft type costs them to fly (Form 41, Schedule P-5.2:
crew, fuel, maintenance, aircraft rent, depreciation). We turn that into **cost per airborne hour**, then multiply by
the airborne hours flown on each LAX route (from T-100) to get an **estimated** route cost.

**Every dollar here is an estimate**: a fleet-wide average cost per hour applied to LAX hours. It is not UPS's or
FedEx's actual bill for LAX, and it leaves out ramp labor, landing fees, sorting and overhead.

## Cost per airborne hour, 2025, domestic fleet

| Aircraft | UPS | FedEx |
|---|---|---|
| 767 | $11,000 | $10,070 |
| 757 | $12,360 | $19,150 |
| A300 | $13,870 | $21,130 |
| MD-11 | $17,880 | $26,940 |
| 747-8 / 747-400 | $16,150 / $16,120 | - |
| 777F | - | $13,220 |

## LAX, estimated (route-months with a full cost only)

| | 2018 | 2025 | 2026 H1 |
|---|---|---|---|
| UPS est. cost | $35.8M | $75.0M | $37.5M |
| UPS lbs | 75.8M | 142.2M | 71.5M |
| UPS $/lb | $0.472 | $0.528 | $0.525 |
| UPS % unused weight capacity | 35.9% | 26.0% | 24.1% |
| FedEx est. cost | $414.5M | $211.5M | $78.4M |
| FedEx lbs | 807.2M | 449.7M | 217.0M |
| FedEx $/lb | $0.513 | $0.470 | $0.361 |
| FedEx % unused weight capacity | 46.2% | 41.6% | 37.0% |

**2025 routes:** UPS LAX -> SDF: 829 flights, $31.8M, ~$38,400 per flight, $0.44/lb, 8.1% unused weight capacity.
FedEx LAX -> MEM: 1,416 flights, $52.6M, $0.432/lb, 37.8% unused.

## Checks that passed

All 8 UPS/FedEx entity codes in T-100 are in Form 41; all 32 quarters (2018-2025) present for both domestic entities;
aircraft rows add up to the carrier total within $2,000; fuel cost per gallon looks real (UPS $1.39-3.65, FedEx
$1.13-3.30). UPS domestic airborne hours: T-100 / Form 41 = 1.01 on every aircraft type. 100% of pounds kept in every
carrier-year except FedEx 2021 (94.8%).

## One adjustment to know about (UPS, Q2 2024)

In 2024 Q2 the UPS domestic Form 41 hours were 45,166 vs 66,953 in T-100 (ratio 1.48; every other quarter 2023-2025 is
1.00), and fuel per reported hour was unusually high. **Analyst adjustment, not an official BTS correction:** for that
quarter the rate uses T-100 airborne hours as the denominator. With it, LAX -> SDF Apr-Jun 2024 goes from $1.00-1.15/lb
to $0.67-0.78/lb (~$42-44k per flight). UPS 2024 LAX: $70.7M -> $63.4M. **This changes 2024 dollar sizes, not model
rankings.** The cause of the gap is not established. Report both versions.

## Forecast miss weighted by cost (appendix only)

Each pound of forecast miss valued at that route-month's estimated $/lb. This is **not savings**.

| Period / slice | RF | last month | 12-mo avg |
|---|---|---|---|
| 2025 both | $34.39M | $35.31M | $53.42M |
| 2025 UPS | $7.99M | $10.16M | $10.62M |
| 2025 FedEx | $26.40M (seeds 26.04-27.11) | **$25.16M** | $42.80M |
| 2026 H1 both | **$10.86M** | $12.96M | $11.18M |

FedEx 2025: RF beats "last month" in pounds but **loses in estimated dollars** (all 3 seeds).
Months with no recorded G/P flight (actual = 0) have no cost per pound and are left out here; in those months the
12-month average overpredicts least in every period. Don't call those months route closures: the data only shows no
recorded flights.
