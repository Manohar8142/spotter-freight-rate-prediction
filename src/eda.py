"""Quick EDA: prints the facts that shaped the model and saves a few plots to reports/figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ROOT, load, rate_outlier_mask

FIG = ROOT / "reports" / "figures"


def daily_level(df):
    # rate level per day with lane/equipment mix taken out: log rpm minus lane-equipment mean
    ok = ~rate_outlier_mask(df)
    d = df[ok].assign(lrpm=np.log(df["posted_rate"] / df["distance"]))
    d["resid"] = d["lrpm"] - d.groupby(["pickup", "delivery", "equipment"])["lrpm"].transform("mean")
    return d.groupby("date").agg(level=("resid", "mean"), market_index=("market_index", "mean"))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    tr = load("train_test.csv")
    va = load("validation.csv")
    rpm = tr["posted_rate"] / tr["distance"]
    lines = []
    say = lambda s: (print(s), lines.append(s))

    say(f"train_test: {len(tr):,} loads, {tr.date.min().date()} to {tr.date.max().date()}")
    say(f"validation: {len(va):,} loads, {va.date.min().date()} to {va.date.max().date()}")
    say(f"equipment: {tr.equipment.value_counts().to_dict()}")
    seen = set(tr.pickup) | set(tr.delivery)
    new = sorted((set(va.pickup) | set(va.delivery)) - seen)
    touch = (~va.pickup.isin(seen) | ~va.delivery.isin(seen)).sum()
    say(f"cities: {len(seen)} in training; {len(new)} new in validation ({', '.join(new)}), "
        f"touching {touch:,} validation loads")
    say(f"missing weight: {tr.weight.isna().sum()}, negative weight: {(tr.weight < 0).sum()}, "
        f"missing market_index: {tr.market_index.isna().sum()}")
    say(f"rate/mile: median {rpm.median():.2f}, 1st pct {rpm.quantile(.01):.2f}, 99th pct {rpm.quantile(.99):.2f}, "
        f"min {rpm.min():.2f}, max {rpm.max():.2f}")
    bad = rate_outlier_mask(tr)
    say(f"rates >25% off their lane's usual rate/mile: {bad.sum()} ({100 * bad.mean():.1f}%)")
    say("rate/mile by equipment (median): " + ", ".join(
        f"{k} {v:.2f}" for k, v in rpm.groupby(tr.equipment).median().items()))

    # 1. bad labels: ratio of each load's rate/mile to its lane median
    key = [tr.pickup, tr.delivery, tr.equipment]
    ratio = (rpm / rpm.groupby(key).transform("median"))[rpm.groupby(key).transform("size") >= 3]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(np.log(ratio), bins=120, color="#3b6e8f")
    ax.set_yscale("log")
    for x in (np.log(0.75), np.log(1.33)):
        ax.axvline(x, color="#c0392b", ls="--", lw=1)
    ax.set_xlabel("log(rate per mile / lane+equipment median)")
    ax.set_ylabel("loads (log scale)")
    ax.set_title("Posted rates: a tight core plus two clusters of bad labels")
    fig.tight_layout()
    fig.savefig(FIG / "rate_outliers.png", dpi=150)
    plt.close(fig)

    # 2. market level over time vs the rate level
    lvl = daily_level(tr)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(lvl.index, 100 * lvl["level"].rolling(7, center=True).mean(), color="#3b6e8f", label="rate level (7-day avg)")
    ax.set_ylabel("rate vs lane average (%)")
    ax2 = ax.twinx()
    ax2.plot(lvl.index, lvl["market_index"].rolling(7, center=True).mean(), color="#d68910", label="market_index (7-day avg)")
    ax2.set_ylabel("market_index")
    for q in ["2025-03-31", "2025-06-30", "2025-09-30"]:
        ax.axvline(pd.Timestamp(q), color="grey", lw=0.8, ls=":")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.93), fontsize=8)
    ax.set_title("Rate level follows market_index plus a slow upward drift; bumps before quarter end")
    fig.tight_layout()
    fig.savefig(FIG / "rate_level_vs_market.png", dpi=150)
    plt.close(fig)

    t = (lvl.index - lvl.index.min()).days.to_numpy() / 30.44
    X = np.column_stack([np.ones(len(lvl)), t, lvl["market_index"]])
    coef, *_ = np.linalg.lstsq(X, lvl["level"], rcond=None)
    say(f"daily rate level ~ {100 * coef[1]:.2f}% per month drift + {coef[2]:.3f} x market_index "
        f"(residual sd {100 * (lvl['level'] - X @ coef).std():.2f}%, raw sd {100 * lvl['level'].std():.2f}%)")

    # 3. quote_signal: its relation to the target flips from month to month
    corr = pd.Series({m: np.corrcoef(g.quote_signal, g.posted_rate / g.distance)[0, 1]
                      for m, g in tr.groupby(tr.date.dt.month)})
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.bar(corr.index, corr.values, color=np.where(corr.values > 0, "#3b6e8f", "#c0392b"))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(corr.index)
    ax.set_xlabel("month of 2025")
    ax.set_ylabel("corr(quote_signal, rate/mile)")
    ax.set_title("quote_signal is not a stable signal")
    fig.tight_layout()
    fig.savefig(FIG / "quote_signal_by_month.png", dpi=150)
    plt.close(fig)
    say("corr(quote_signal, rate/mile) by month: " + ", ".join(f"{m}: {c:+.2f}" for m, c in corr.items()))
    vcorr = {m: np.corrcoef(g.quote_signal, g.distance)[0, 1] for m, g in va.groupby(va.date.dt.month)}
    say("corr(quote_signal, distance) in validation by month: " + ", ".join(f"{m}: {c:+.2f}" for m, c in vcorr.items()))

    # 4. rate per mile vs distance
    fig, ax = plt.subplots(figsize=(7, 3.6))
    sample = tr[~bad].sample(6000, random_state=0)
    for eq, color in zip(["Dry Van", "Reefer", "Flatbed"], ["#3b6e8f", "#16a085", "#d68910"]):
        s = sample[sample.equipment == eq]
        ax.scatter(s.distance, s.posted_rate / s.distance, s=3, alpha=0.35, color=color, label=eq)
    ax.set_xscale("log")
    ax.set_xlabel("distance (miles, log scale)")
    ax.set_ylabel("rate per mile ($)")
    ax.legend(markerscale=4, fontsize=8)
    ax.set_title("Short hauls cost more per mile; reefer > flatbed > dry van")
    fig.tight_layout()
    fig.savefig(FIG / "rate_per_mile_vs_distance.png", dpi=150)
    plt.close(fig)

    (ROOT / "reports" / "eda_summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
