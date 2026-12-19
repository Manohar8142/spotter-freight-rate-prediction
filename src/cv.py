"""Rolling-origin CV. The real task is: train on Jan-Oct, predict Nov-Dec. Each fold
copies that shape - train on everything before a cutoff, score the next two months."""
import numpy as np
import pandas as pd

from .data import ROOT, clean, daily_market_index, load, rate_outlier_mask, weight_medians
from .models import LaneMedian, StarterGBM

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


if __name__ == "__main__":
    main()
