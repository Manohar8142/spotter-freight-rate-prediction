import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .features import MARKET_FEATURES, TREE_FEATURES, LaneEncoder, LinearDesign, add_basic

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


class TreeModel:
    """LightGBM alone on log(rate per mile), after dropping bad labels.

    trend=True removes a linear time trend before fitting and adds it back after,
    because trees can't extrapolate past the last month they saw.
    """

    def __init__(self, use_market=True, trend=True, lane_te=False, extra=()):
        self.use_market, self.trend, self.lane_te = use_market, trend, lane_te
        self.features = TREE_FEATURES + (MARKET_FEATURES if use_market else []) + list(extra)

    def _X(self, df, fit=False):
        X = df[self.features]
        if self.lane_te:
            enc = self.encoder_.fit_transform(df) if fit else self.encoder_.transform(df)
            X = X.join(enc)
        return X

    def fit(self, df):
        df, self.n_dropped_ = drop_bad_labels(df, self.use_market)
        y = log_rpm(df)
        self.slope_ = 0.0
        if self.trend:
            # slope on time from the linear model, holding market, distance, weight, city fixed
            design = LinearDesign(self.use_market).fit(df)
            self.slope_ = Ridge(alpha=1.0).fit(design.transform(df), y).coef_[5]  # column 5 is t
        self.encoder_ = LaneEncoder()
        self.gbm_ = lgb.LGBMRegressor(**GBM_PARAMS).fit(self._X(df, fit=True), y - self.slope_ * df["t"])
        return self

    def predict(self, df):
        df = add_basic(df)
        return np.exp(self.gbm_.predict(self._X(df)) + self.slope_ * df["t"].to_numpy()) * df["distance"].to_numpy()


class LinearModel:
    """Ridge on log(rate per mile): distance curve, weight, market index, time trend,
    city one-hots, quarter-end spline."""

    def __init__(self, use_market=True, use_cities=True):
        self.use_market = use_market
        self.use_cities = use_cities

    def fit(self, df):
        df, self.n_dropped_ = drop_bad_labels(df, self.use_market)
        return self.fit_clean(df)

    def fit_clean(self, df):
        self.design_ = LinearDesign(self.use_market, self.use_cities).fit(df)
        self.ridge_ = Ridge(alpha=1.0).fit(self.design_.transform(df), log_rpm(df))
        return self

    def predict_log(self, df):
        return self.ridge_.predict(self.design_.transform(df))

    def predict(self, df):
        df = add_basic(df)
        return np.exp(self.predict_log(df)) * df["distance"].to_numpy()


class HybridModel:
    """Final model: a Ridge for the parts that have to extrapolate (time trend, market
    level, distance curve, weight, quarter-end ramp), then LightGBM on its residuals
    for the non-linear distance / location / weight structure.

    The Ridge gets no city one-hots by default. Location is left to the trees, which see
    coordinates, so the 8 cities that only show up in validation.csv are still placed
    sensibly instead of getting a zero city effect.
    """

    def __init__(self, use_market=True, use_cities=False):
        self.use_market = use_market
        self.use_cities = use_cities

    def fit(self, df):
        clean, self.n_dropped_ = drop_bad_labels(df, self.use_market)
        self.linear_ = LinearModel(self.use_market, self.use_cities).fit_clean(clean)
        resid = log_rpm(clean) - self.linear_.predict_log(clean)
        self.gbm_ = lgb.LGBMRegressor(**GBM_PARAMS).fit(clean[TREE_FEATURES], resid)
        return self

    def predict(self, df):
        df = add_basic(df)
        log_pred = self.linear_.predict_log(df) + self.gbm_.predict(df[TREE_FEATURES])
        return np.exp(log_pred) * df["distance"].to_numpy()
