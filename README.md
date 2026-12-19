# Freight rate prediction (Spotter ML take-home)

Predicts the posted rate for a truckload from lane, distance, equipment, weight, date and market index.
Final model: a Ridge regression on log(rate per mile) for the parts that have to extrapolate
(time trend, market index, distance curve, weight, quarter-end ramp) with LightGBM fit on its residuals.

Rolling-origin CV (4 folds, each scoring the two months after the training cutoff):

| model | mean MAE | MAPE | median APE | Sep-Oct MAE |
|---|---|---|---|---|
| Naive lane + equipment median | $368 | 18.8% | 5.6% | $217 |
| Starter LightGBM (log rate) | $156 | 6.8% | 3.5% | $134 |
| **Ridge + LightGBM residual (final)** | **$90** | **4.0%** | **1.4%** | **$90** |

Full table in `reports/cv_summary.csv`, write-up in `reports/report.docx` / `reports/report.pdf`.

## Setup

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

Everything (EDA plots, CV, final fit, predictions, Spotter's scorer) in one go, about a minute:

```bash
python -m src.run_all
```

Or step by step:

```bash
python -m src.eda        # facts + plots -> reports/eda_summary.txt, reports/figures/
python -m src.cv         # rolling CV -> reports/cv_folds.csv, cv_summary.csv, unseen_city_check.csv
python -m src.predict    # final fit -> validation_predictions.csv, fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer writes `scorer_results/candidate_december.png`.

The report source is `reports/report.md`; I built the DOCX and PDF from it with pandoc
(`cd reports && pandoc report.md -o report.pdf`).

## Layout

```
data/                     Spotter's files (train_test, validation, template, December chart rows)
src/data.py               loading, input cleaning (weight sign/missing, market_index fill), bad-label flag
src/features.py           feature building, Ridge design matrix, lane target encoder (CV comparison only)
src/models.py             naive baseline, starter model, LightGBM, Ridge, final Ridge + LightGBM
src/cv.py                 rolling-origin CV and the unseen-city check
src/eda.py                EDA facts and plots
src/predict.py            final fit on all of train_test, writes both prediction files
src/run_all.py            runs all of the above, then score.py
reports/                  CV tables, EDA plots, report
score.py                  Spotter's validator, unchanged
```

## Main decisions

- **Bad labels.** About 1.2-1.4% of posted rates are 0.2-0.7x or 2-6x the lane's normal rate per mile, in two
  clusters well apart from everything else. Inside each training fold I fit a first-pass Ridge and drop rows more
  than 0.25 in log space (about 28%) from it. Scored rows are never cleaned, so the CV numbers include them.
- **Weight.** Negative weights are sign errors (same magnitudes as normal loads), so I take the absolute value.
  Missing weight gets the training median for that equipment plus a flag.
- **market_index.** It is a daily market level. Missing values get that day's average over the other loads.
  The December chart rows have no market_index, so they get the daily average from `validation.csv`, which has
  loads on every December day.
- **quote_signal is dropped.** Its correlation with rate per mile flips between about +0.48 and -0.47 from month to
  month and is near zero in August and in Nov/Dec. Adding it makes CV worse ($128 vs $92 MAE).
- **No city categories.** 8 cities in `validation.csv` never appear in training (1,447 loads). Location goes in as
  coordinates so those loads are still placed sensibly.
- **Trend and quarter end.** Rates drift up about 0.5% a month on top of the market index and climb in the last
  three weeks of each quarter. Trees cannot extrapolate either, so the trend is a linear term and quarter-end is a
  spline on days-to-quarter-end.
