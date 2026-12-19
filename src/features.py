import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]

# Features for the tree model. Deliberately no city/lane categories: 8 cities in
# validation.csv never appear in training, so the trees work from coordinates instead.
TREE_FEATURES = [
    "distance", "log_distance", "equipment_code",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "d_lat", "d_lon",
    "weight", "weight_missing", "weight_neg", "dow", "days_to_qend",
]
MARKET_FEATURES = ["market_index", "mi_missing"]


def months_since_start(dates):
    return (dates - pd.Timestamp("2025-01-01")).dt.days / 30.44


def add_basic(df):
    df = df.copy()
    df["log_distance"] = np.log(df["distance"])
    df["equipment_code"] = df["equipment"].map({e: i for i, e in enumerate(EQUIPMENT)})
    df["d_lat"] = df["delivery_lat"] - df["pickup_lat"]
    df["d_lon"] = df["delivery_lon"] - df["pickup_lon"]
    df["dow"] = df["date"].dt.dayofweek
    # rates ramp up over the last ~3 weeks of each quarter (Mar, Jun, Sep in the data);
    # counting days to quarter end lets late December reuse what was learned there
    qend = df["date"].dt.to_period("Q").dt.end_time.dt.normalize()
    df["days_to_qend"] = (qend - df["date"]).dt.days
    df["t"] = months_since_start(df["date"])
    return df


class LinearDesign:
    """Design matrix for the log-linear model of rate per mile.

    Market index and the time trend go in linearly on purpose: a linear term
    extrapolates to Nov/Dec, a tree split does not.
    """

    def __init__(self, use_market=True, use_cities=True):
        self.use_market = use_market
        self.cat_cols = (["pickup", "delivery"] if use_cities else []) + ["equipment", "dow"]

    def fit(self, df):
        self.onehot = OneHotEncoder(handle_unknown="ignore").fit(df[self.cat_cols])  # unseen city -> all zeros
        self.qend_spline = SplineTransformer(n_knots=8, degree=3).fit(df[["days_to_qend"]])
        return self

    def transform(self, df):
        ld = df["log_distance"].to_numpy()
        w = df["weight"].to_numpy() / 1e4
        cols = [ld, ld ** 2, ld ** 3, w, df["weight_missing"], df["t"]]
        if self.use_market:
            cols += [df["market_index"], df["mi_missing"]]
        # distance and weight effects differ a bit by equipment type
        for eq in EQUIPMENT[1:]:
            is_eq = (df["equipment"] == eq).to_numpy(float)
            cols += [is_eq * ld, is_eq * w]
        return np.column_stack([
            np.column_stack(cols),
            self.onehot.transform(df[self.cat_cols]).toarray(),
            self.qend_spline.transform(df[["days_to_qend"]]),
        ])


class LaneEncoder:
    """Out-of-fold, smoothed target encoding of pickup / delivery / lane.

    Encodes the residual of log(rate per mile) after a per-equipment curve on
    log(distance), so an unseen lane falls back to 0 rather than a global mean.
    Only used for the 'LightGBM + lane encoding' row of the CV comparison.
    """

    keys = {
        "te_pickup": ["pickup"],
        "te_delivery": ["delivery"],
        "te_lane": ["pickup", "delivery"],
        "te_lane_eq": ["pickup", "delivery", "equipment"],
    }

    def __init__(self, smoothing=10, n_splits=5):
        self.smoothing = smoothing
        self.n_splits = n_splits

    def _base(self, df):
        base = np.zeros(len(df))
        for eq, coef in self.curve_.items():
            m = (df["equipment"] == eq).to_numpy()
            base[m] = np.polyval(coef, df["log_distance"].to_numpy()[m])
        return base

    def _tables(self, df, resid):
        tmp = df[["pickup", "delivery", "equipment"]].assign(r=resid)
        tables = {}
        for name, keys in self.keys.items():
            g = tmp.groupby(keys)["r"].agg(["sum", "count"])
            tables[name] = g["sum"] / (g["count"] + self.smoothing)
        return tables

    def _apply(self, df, tables):
        out = pd.DataFrame(index=df.index)
        for name, keys in self.keys.items():
            idx = pd.MultiIndex.from_frame(df[keys]) if len(keys) > 1 else df[keys[0]]
            out[name] = tables[name].reindex(idx).fillna(0.0).to_numpy()
        return out

    def fit_transform(self, df):
        y = np.log(df["posted_rate"] / df["distance"])
        self.curve_ = {eq: np.polyfit(df.loc[df.equipment == eq, "log_distance"], y[df.equipment == eq], 2)
                       for eq in EQUIPMENT}
        resid = y.to_numpy() - self._base(df)
        self.tables_ = self._tables(df, resid)
        # each training row gets an encoding built without its own label
        out = pd.DataFrame(0.0, index=df.index, columns=list(self.keys))
        for fit_idx, enc_idx in KFold(self.n_splits, shuffle=True, random_state=0).split(df):
            part = self._tables(df.iloc[fit_idx], resid[fit_idx])
            out.iloc[enc_idx] = self._apply(df.iloc[enc_idx], part).to_numpy()
        return out

    def transform(self, df):
        return self._apply(df, self.tables_)
