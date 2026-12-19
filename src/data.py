"""Loading and cleaning. Everything here only touches input columns, never the label,
so it is safe to run on train, validation and the December chart rows alike."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def load(name):
    return pd.read_csv(DATA / name, parse_dates=["date"])


def city_coords(*frames):
    # every city has exactly one (lat, lon) pair, so build a lookup from any file that has them
    parts = []
    for df in frames:
        for side in ("pickup", "delivery"):
            parts.append(df[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def daily_market_index(*frames):
    # market_index is a daily market level plus a little per-load noise,
    # so the mean over all loads on a date is a good stand-in for that date
    mi = pd.concat([df[["date", "market_index"]] for df in frames])
    return mi.groupby("date")["market_index"].mean()


def clean(df, daily_mi, weight_fill):
    df = df.copy()

    # ~0.6% of weights are negative. Their magnitudes look exactly like the normal
    # weight distribution, so this is a sign error, not a different kind of load.
    df["weight_neg"] = (df["weight"] < 0).astype(int)
    df["weight"] = df["weight"].abs()
    df["weight_missing"] = df["weight"].isna().astype(int)
    df["weight"] = df["weight"].fillna(df["equipment"].map(weight_fill))

    df["mi_missing"] = df["market_index"].isna().astype(int)
    df["market_index"] = df["market_index"].fillna(df["date"].map(daily_mi))
    return df


def weight_medians(train):
    return train.assign(weight=train["weight"].abs()).groupby("equipment")["weight"].median()


def rate_outlier_mask(df, low=0.75, high=1.33, min_loads=3):
    """Flag posted rates that are far off their lane's usual rate per mile.

    Used for EDA and for the 'clean rows' column of the CV table only. Training-time
    cleaning is done inside each fold in models.py.
    """
    rpm = df["posted_rate"] / df["distance"]
    keys = [df["pickup"], df["delivery"], df["equipment"]]
    med = rpm.groupby(keys).transform("median")
    n = rpm.groupby(keys).transform("size")
    ratio = rpm / med
    return (n >= min_loads) & ((ratio < low) | (ratio > high))
