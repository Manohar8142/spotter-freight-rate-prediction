"""Rolling-origin CV. The real task is: train on Jan-Oct, predict Nov-Dec. Each fold
copies that shape - train on everything before a cutoff, score the next two months."""
import numpy as np
import pandas as pd

from .data import ROOT, clean, daily_market_index, load, rate_outlier_mask, weight_medians
from .models import HybridModel, LaneMedian, LinearModel, StarterGBM, TreeModel

FOLDS = [  # scored window [start, end); training is everything before start
    ("2025-03-01", "2025-05-01"),
    ("2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01"),
]

MODELS = {
    "Naive: lane+equipment median rate": lambda: LaneMedian(),
    "Naive: lane median rate/mile x distance": lambda: LaneMedian(per_mile=True),
    "Starter LightGBM (log rate)": StarterGBM,
    "LightGBM, cleaned, no trend": lambda: TreeModel(trend=False),
    "LightGBM, cleaned + trend": TreeModel,
    "LightGBM + lane target encoding": lambda: TreeModel(lane_te=True),
    "LightGBM + quote_signal": lambda: TreeModel(extra=["quote_signal"]),
    "Ridge (log-linear, city one-hots)": LinearModel,
    "Ridge with city one-hots + LightGBM residual": lambda: HybridModel(use_cities=True),
    "Ridge + LightGBM residual (final)": HybridModel,
    "Final model without market_index": lambda: HybridModel(use_market=False),
}


def metrics(y, pred):
    ape = np.abs(pred - y) / y
    return {"mae": np.mean(np.abs(pred - y)), "mape": 100 * ape.mean(), "median_ape": 100 * np.median(ape)}


def fold_data(raw, start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    train_raw = raw[raw["date"] < start]
    test_raw = raw[(raw["date"] >= start) & (raw["date"] < end)]
    # fill values come from the training window; the daily market index is an input
    # feature on the scored rows too, so averaging it per date there is not leakage
    daily_mi = daily_market_index(train_raw, test_raw)
    wfill = weight_medians(train_raw)
    return clean(train_raw, daily_mi, wfill), clean(test_raw, daily_mi, wfill)


def run_cv(models=MODELS, raw=None):
    raw = load("train_test.csv") if raw is None else raw
    bad_label = rate_outlier_mask(raw)
    rows = []
    for start, end in FOLDS:
        train, test = fold_data(raw, start, end)
        ok = ~bad_label.loc[test.index].to_numpy()
        y = test["posted_rate"].to_numpy()
        for name, make in models.items():
            pred = make().fit(train).predict(test)
            row = {"model": name, "fold": f"{start[:7]} to {end[:7]}", "n_train": len(train), "n_test": len(test)}
            row.update(metrics(y, pred))
            row["mae_clean"] = metrics(y[ok], pred[ok])["mae"]
            rows.append(row)
            print(f"{row['fold']}  {name:46s} MAE {row['mae']:6.1f}  MAPE {row['mape']:5.2f}%", flush=True)
    return pd.DataFrame(rows)


def unseen_city_check(raw=None, n_cities=8, seeds=(1, 2, 3)):
    """validation.csv has 8 cities that never appear in training. Simulate that on the
    last fold: hide 8 random cities from training and score only loads touching them."""
    raw = load("train_test.csv") if raw is None else raw
    train_all, test_all = fold_data(raw, *FOLDS[-1])
    names = ["Naive: lane median rate/mile x distance", "LightGBM, cleaned + trend",
             "Ridge with city one-hots + LightGBM residual", "Ridge + LightGBM residual (final)"]
    rows = []
    for seed in seeds:
        cities = pd.Series(sorted(set(raw.pickup) | set(raw.delivery))).sample(n_cities, random_state=seed)
        touches = lambda d: d.pickup.isin(cities) | d.delivery.isin(cities)
        train, test = train_all[~touches(train_all)], test_all[touches(test_all)]
        y = test["posted_rate"].to_numpy()
        for name in names:
            pred = MODELS[name]().fit(train).predict(test)
            rows.append({"seed": seed, "model": name, "n_test": len(test), **metrics(y, pred)})
    return pd.DataFrame(rows)


def main():
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    res = run_cv()
    res.round(3).to_csv(out / "cv_folds.csv", index=False)
    summary = (res.groupby("model", sort=False)[["mae", "mae_clean", "mape", "median_ape"]].mean()
               .join(res.pivot(index="model", columns="fold", values="mae"))
               .round(2))
    summary.to_csv(out / "cv_summary.csv")
    print(summary.to_string())

    unseen = unseen_city_check()
    unseen.round(3).to_csv(out / "unseen_city_check.csv", index=False)
    print("\nLoads touching 8 cities hidden from training (last fold, 3 random draws):")
    print(unseen.groupby("model", sort=False)[["mae", "mape", "median_ape"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
