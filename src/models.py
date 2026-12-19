import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .features import LinearDesign, add_basic

GBM_PARAMS = dict(
    objective="regression",
    learning_rate=0.03,
    n_estimators=1000,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
    random_state=0,
)
# A posted rate more than ~28% away from what a first-pass linear model expects is
# treated as a bad label. Normal loads sit within about +-10%; the bad ones form two
# separate clusters at roughly 0.2-0.7x and 2-6x the expected rate (see EDA).
OUTLIER_LOG_GAP = 0.25


def log_rpm(df):
    return np.log(df["posted_rate"] / df["distance"]).to_numpy()


def drop_bad_labels(df, use_market=True):
    df = add_basic(df)
    design = LinearDesign(use_market).fit(df)
    X = design.transform(df)
    gap = np.abs(log_rpm(df) - Ridge(alpha=1.0).fit(X, log_rpm(df)).predict(X))
    keep = gap <= OUTLIER_LOG_GAP
    return df[keep], int((~keep).sum())


class LaneMedian:
    """Naive baseline: median posted rate (or rate per mile) of the same lane + equipment."""

    def __init__(self, per_mile=False):
        self.per_mile = per_mile

    def fit(self, df):
        y = df["posted_rate"] / df["distance"] if self.per_mile else df["posted_rate"]
        self.table_ = y.groupby([df["pickup"], df["delivery"], df["equipment"]]).median()
        self.fallback_ = y.groupby(df["equipment"]).median()
        return self

    def predict(self, df):
        idx = pd.MultiIndex.from_frame(df[["pickup", "delivery", "equipment"]])
        pred = self.table_.reindex(idx).to_numpy()
        pred = np.where(np.isnan(pred), df["equipment"].map(self.fallback_), pred)
        return pred * df["distance"].to_numpy() if self.per_mile else pred


class StarterGBM:
    """The starter script's model, kept for comparison: LightGBM on log(rate) with
    city/lane categories, month, day of year and quote_signal, no label cleaning.
    The starter early-stopped on its own holdout at ~85 trees, which leaks; here it
    gets a fixed 100."""

    cats = ["pickup", "delivery", "equipment", "lane"]
    features = cats + ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance",
                       "weight", "market_index", "quote_signal", "dow", "month", "dayofyear"]

    def _prep(self, df):
        df = df.assign(lane=df["pickup"] + "->" + df["delivery"], dow=df["date"].dt.dayofweek,
                       month=df["date"].dt.month, dayofyear=df["date"].dt.dayofyear)
        for c in self.cats:
            df[c] = pd.Categorical(df[c], categories=self.levels_[c]) if hasattr(self, "levels_") else df[c].astype("category")
        return df[self.features]

    def fit(self, df):
        X = self._prep(df)
        self.levels_ = {c: X[c].cat.categories for c in self.cats}
        self.model_ = lgb.LGBMRegressor(learning_rate=0.05, num_leaves=63, n_estimators=100,
                                        verbose=-1).fit(X, np.log(df["posted_rate"]))
        return self

    def predict(self, df):
        return np.exp(self.model_.predict(self._prep(df)))
