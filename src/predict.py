"""Train the final model on all of train_test.csv, then predict validation.csv and
fill the December chart rows."""
import numpy as np
import pandas as pd

from .data import DATA, ROOT, city_coords, clean, daily_market_index, load, weight_medians
from .models import HybridModel


def december_inputs(dec, coords, daily_mi):
    """The chart rows only give city names, distance, equipment, weight and date.
    Coordinates come from the city lookup. market_index is not given, but validation.csv
    has loads on every December day, so I use that day's average market_index - the same
    value any real load quoted that day would carry. quote_signal is not used by the model."""
    df = dec.drop(columns="predicted_rate").copy()
    for side in ("pickup", "delivery"):
        df[f"{side}_lat"] = df[side].map(coords["lat"])
        df[f"{side}_lon"] = df[side].map(coords["lon"])
    df["market_index"] = df["date"].map(daily_mi)
    assert df["market_index"].notna().all(), "no market_index for some December date"
    return df


def main():
    train_raw = load("train_test.csv")
    val_raw = load("validation.csv")
    daily_mi = daily_market_index(train_raw, val_raw)
    wfill = weight_medians(train_raw)
    train = clean(train_raw, daily_mi, wfill)
    val = clean(val_raw, daily_mi, wfill)

    model = HybridModel().fit(train)
    print(f"final model: trained on {len(train) - model.n_dropped_:,} loads "
          f"({model.n_dropped_} dropped as bad labels)")

    pred = pd.Series(model.predict(val), index=val["load_id"])
    out = pd.read_csv(DATA / "validation_predictions_template.csv")
    out["predicted_rate"] = out["load_id"].map(pred).round(2)
    assert out["predicted_rate"].notna().all() and len(out) == 12_000
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    print(f"validation_predictions.csv: {len(out):,} rows, mean ${out.predicted_rate.mean():,.0f}, "
          f"range ${out.predicted_rate.min():,.0f} to ${out.predicted_rate.max():,.0f}")

    dec_path = DATA / "december_chart_inputs.csv"
    dec = pd.read_csv(dec_path, parse_dates=["date"])
    dec_in = clean(december_inputs(dec, city_coords(train_raw, val_raw), daily_mi), daily_mi, wfill)
    dec["predicted_rate"] = np.round(model.predict(dec_in), 2)
    dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
    dec.to_csv(dec_path, index=False)
    print(f"december_chart_inputs.csv: ${dec.predicted_rate.min():,.0f} to ${dec.predicted_rate.max():,.0f}")


if __name__ == "__main__":
    main()
