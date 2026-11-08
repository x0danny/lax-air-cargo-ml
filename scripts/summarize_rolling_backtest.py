"""
Summarize the year-by-year backtest saved by rolling_backtest_submit.py (pandas + matplotlib, runs on a laptop).

  python scripts/summarize_rolling_backtest.py rolling_backtest   # folder with predictions/year_YYYY/*.csv

Writes into that folder: by_year.csv, pooled.csv, wins.csv, chart_wape_by_year.png, and prints markdown tables.
Scoring rule (same as 03e): RF and GBT are scored per seed, then the seed scores are averaged.
"""
import glob
import os
import sys

import pandas as pd

MODELS = ["Random Forest", "Linear Regression", "Generalized Linear Regression", "Decision Tree",
          "Gradient-Boosted Trees"]
BASES = ["last_month", "avg_12_months", "same_month_last_year"]
SLICES = {"UPS+FedEx LAX": None, "UPS-LAX": "is_ups_lax", "FedEx-LAX": "is_fedex_lax"}
SHORT = {"Random Forest": "RF", "Linear Regression": "LR", "Generalized Linear Regression": "GLR",
         "Decision Tree": "DT", "Gradient-Boosted Trees": "GBT", "last_month": "last month",
         "avg_12_months": "12-mo avg", "same_month_last_year": "same month LY"}


def load(folder):
    files = sorted(glob.glob(os.path.join(folder, "predictions", "year_*", "*.csv")))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for c in ["is_ups_lax", "is_fedex_lax"]:
        df[c] = df[c].astype(str).str.lower() == "true"
    df["abs_err"] = (df["pred"] - df["label"]).abs()
    df["sq_err"] = (df["pred"] - df["label"]) ** 2
    return df


def score(df, by):
    rows = []
    for sl, flag in SLICES.items():
        d = df if flag is None else df[df[flag]]
        g = d.groupby(by + ["model", "seed"]).agg(sae=("abs_err", "sum"), sy=("label", "sum"),
                                                   sse=("sq_err", "sum"), n=("label", "size")).reset_index()
        g["wape"] = g["sae"] / g["sy"]
        g["rmse_k"] = (g["sse"] / g["n"]) ** 0.5 / 1e3
        s = g.groupby(by + ["model"]).agg(wape=("wape", "mean"), wape_best=("wape", "min"),
                                          wape_worst=("wape", "max"), rmse_k=("rmse_k", "mean"),
                                          rows=("n", "first"), seeds=("seed", "nunique")).reset_index()
        s["slice"] = sl
        rows.append(s)
    out = pd.concat(rows, ignore_index=True)
    lm = out[out["model"] == "last_month"][by + ["slice", "wape", "rmse_k"]].rename(
        columns={"wape": "lm_wape", "rmse_k": "lm_rmse_k"})
    out = out.merge(lm, on=by + ["slice"])
    out["vs_last_month_pct"] = (1 - out["wape"] / out["lm_wape"]) * 100
    return out


def main(folder):
    df = load(folder)
    years = sorted(df["eval_year"].unique())
    by_year = score(df, ["eval_year"])
    df["all"] = "pooled"
    pooled = score(df, ["all"])
    by_year.to_csv(os.path.join(folder, "by_year.csv"), index=False)
    pooled.to_csv(os.path.join(folder, "pooled.csv"), index=False)

    # wins: in how many years does each model beat each baseline (by WAPE), per slice; worst-seed version for RF/GBT
    wins = []
    for sl in SLICES:
        y = by_year[by_year["slice"] == sl]
        piv = y.pivot(index="eval_year", columns="model", values="wape")
        worst = y.pivot(index="eval_year", columns="model", values="wape_worst")
        for m in MODELS:
            r = {"slice": sl, "model": m}
            for b in BASES:
                r["beats_" + b] = int((piv[m] < piv[b]).sum())
                r["beats_" + b + "_every_seed"] = int((worst[m] < piv[b]).sum())
            r["years"] = len(piv)
            r["median_yearly_vs_last_month_pct"] = y[y["model"] == m]["vs_last_month_pct"].median()
            r["best_model_years"] = int((piv[MODELS + BASES].idxmin(axis=1) == m).sum())
            wins.append(r)
    wins = pd.DataFrame(wins)
    wins.to_csv(os.path.join(folder, "wins.csv"), index=False)

    # ---- markdown tables
    a = by_year[by_year["slice"] == "UPS+FedEx LAX"].pivot(index="eval_year", columns="model", values="wape")
    a = a[MODELS + BASES]
    print("### WAPE by year, UPS + FedEx LAX (RF/GBT = average of 3 per-seed scores)\n")
    print("| Year | rows | " + " | ".join(SHORT[m] for m in MODELS + BASES) + " | lowest |")
    print("|" + "---|" * (len(MODELS + BASES) + 3))
    nrows = by_year[(by_year["slice"] == "UPS+FedEx LAX") & (by_year["model"] == "last_month")].set_index("eval_year")["rows"]
    for yr, r in a.iterrows():
        best = r.idxmin()
        cells = [("**%.4f**" % r[m]) if m == best else "%.4f" % r[m] for m in MODELS + BASES]
        print("| %d | %d | %s | %s |" % (yr, nrows[yr], " | ".join(cells), SHORT[best]))
    print("\n### Pooled 2010-%d (all evaluation route-months together)\n" % years[-1])
    print("| Model | Both WAPE | vs last month | Both RMSE k | UPS WAPE | UPS vs LM | FedEx WAPE | FedEx vs LM |")
    print("|---|---|---|---|---|---|---|---|")
    for m in MODELS + BASES:
        p = pooled[pooled["model"] == m].set_index("slice")
        print("| %s | %.4f | %+.1f%% | %.1f | %.4f | %+.1f%% | %.4f | %+.1f%% |" % (
            SHORT[m], p.loc["UPS+FedEx LAX", "wape"], p.loc["UPS+FedEx LAX", "vs_last_month_pct"],
            p.loc["UPS+FedEx LAX", "rmse_k"], p.loc["UPS-LAX", "wape"], p.loc["UPS-LAX", "vs_last_month_pct"],
            p.loc["FedEx-LAX", "wape"], p.loc["FedEx-LAX", "vs_last_month_pct"]))
    for sl in SLICES:
        w = wins[wins["slice"] == sl]
        print("\n### Years each model beat the baselines (WAPE), %s, %d years\n" % (sl, len(years)))
        print("| Model | beats last month | (every seed) | beats 12-mo avg | beats same month LY | lowest of all 8 | median yearly % vs last month |")
        print("|---|---|---|---|---|---|---|")
        for _, r in w.iterrows():
            print("| %s | %d | %d | %d | %d | %d | %+.1f%% |" % (
                SHORT[r["model"]], r["beats_last_month"], r["beats_last_month_every_seed"],
                r["beats_avg_12_months"], r["beats_same_month_last_year"], r["best_model_years"],
                r["median_yearly_vs_last_month_pct"]))

    # ---- chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 5.5))
    style = {"Random Forest": dict(color="#2E8B57", lw=3, marker="s"),
             "Linear Regression": dict(color="#1f77b4", lw=1.5, marker="o"),
             "Decision Tree": dict(color="#9467bd", lw=1.2, marker=".", alpha=0.7),
             "Gradient-Boosted Trees": dict(color="#8c564b", lw=1.2, marker=".", alpha=0.7),
             "Generalized Linear Regression": dict(color="#bcbd22", lw=1.2, marker=".", alpha=0.7),
             "last_month": dict(color="black", lw=2.5, ls="--", marker="^"),
             "avg_12_months": dict(color="gray", lw=1.5, ls=":")}
    for m, st in style.items():
        ax.plot(a.index, a[m], label=SHORT[m] if m not in BASES else "baseline: " + SHORT[m], **st)
    ax.set_xticks(list(a.index))
    ax.set_ylabel("WAPE (lower = better)")
    ax.set_title("UPS + FedEx LAX: year-by-year backtest, each year trained only on earlier years")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "chart_wape_by_year.png"), dpi=150)
    print("\nsaved chart:", os.path.join(folder, "chart_wape_by_year.png"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rolling_backtest")
