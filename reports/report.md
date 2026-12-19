---
title: "Freight rate prediction - take-home report"
author: "Rayavarapu Manohar"
---

## What I built

A model that predicts the posted rate of a truckload. It is a Ridge regression on log(rate per mile)
followed by LightGBM fit on the Ridge residuals. On rolling-origin CV it averages an MAE of $90
(MAPE 4.0%, median APE 1.4%) against $156 for the starter LightGBM and $368 for a lane median.
Everything runs with `python -m src.run_all`.

## What the data looks like

`train_test.csv` has 48,000 loads from 1 Jan to 31 Oct 2025 across 64 cities and three equipment
types (Dry Van 27,202, Reefer 12,045, Flatbed 8,753). `validation.csv` has 12,000 loads from
1 Nov to 31 Dec. Things that ended up shaping the model:

- Rate is close to multiplicative. Rate per mile falls with distance (about $3/mi under 100 miles,
  $1.8/mi on 3,000-mile hauls), median rate per mile is about 12% higher for Reefer and 8% higher for
  Flatbed than for Dry Van, and every extra 10,000 lb adds about 2.3%. Working in log(rate per mile) makes these effects roughly additive.
- After taking out the lane mix, the daily rate level is explained well by two things: a slow
  upward drift of about 0.5% a month and the market index (about 1.1% per 0.1 of index). Together
  they bring the day-to-day spread from 2.4% down to 0.9%. On top of that, rates climb by about 2%
  over the last three weeks of March, June and September and drop back when the quarter turns.
- `quote_signal` is not usable. Its correlation with rate per mile is about +0.48 in Jan, Feb, Mar,
  Jun and Sep, about -0.47 in Apr, May, Jul and Oct, and zero in August. In validation it is
  uncorrelated with distance, which in training only happens in the "zero" month, so for Nov/Dec it
  looks like noise. A model that uses it does well on months that match its training regime and very
  badly on the others (CV MAE $128 vs $92 without it).
- 8 cities in `validation.csv` (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk,
  San Diego) never appear in training. They touch 1,447 of the 12,000 validation loads, so the model
  cannot lean on city or lane identity.

## Data-quality issues and what I did

| issue | count in train_test | fix |
|----------------------------------|--------------|----------------------------------|
| bad posted rates (0.2-0.7x or 2-6x the lane's normal rate per mile) | ~600-680 (1.2-1.4%) | dropped from training, inside each fold |
| negative weight | 292 | absolute value, plus a flag |
| missing weight | 300 | training median for the equipment type, plus a flag |
| missing market_index | 374 | that day's average market index over other loads, plus a flag |

The rate outliers are the important one. On a log scale the ratio of each load's rate per mile to its
lane median is a tight peak within about +-15%, and then two separate clusters at roughly -0.75 to -1.75
and +0.75 to +1.7 with nothing in between. They look like data-entry errors, not real market moves, so I
drop them from training: inside each fold I fit a first-pass Ridge and remove rows more than 0.25 in log
space (about 28%) from its prediction. The threshold sits in the empty gap, so the exact value barely
matters. I do not clean the scored rows, and these bad labels cost roughly $45 of the $90 MAE; on the
clean rows the final model's MAE is about $44.

Negative weights have the same distribution of magnitudes as normal weights, so I read them as a sign
error. market_index barely varies within a day (sd 0.025) compared with across days, so the daily
average is a good fill.

## How I split and validated

The real task is to train on Jan-Oct and predict the following two months, so a random split would
let the model see the future and would also hide the drift problem. I used rolling-origin CV with an
expanding window: each fold trains on everything before a cutoff and scores the next two months
(Mar-Apr, May-Jun, Jul-Aug, Sep-Oct). Everything learned from labels is fit inside the fold: outlier
removal, Ridge, LightGBM, weight medians and the lane target encoding I tried. The last fold is the
same Sep-Oct holdout as the starter script, so the numbers line up with its $135. I tried a handful of
LightGBM settings (more or fewer leaves, Huber and L1 loss) and they moved the MAE by about $1, so I kept
plain settings rather than tune on the same folds I report.

I also ran an unseen-city check on the last fold: hide 8 random cities from training and score only
the loads that touch them, three times with different cities.

## Results

| model | mean MAE | clean-row MAE | MAPE | median APE | Sep-Oct MAE |
|------------------------------------------|----------|----------|--------|--------|----------|
| Naive: lane + equipment median rate | $368 | $325 | 18.8% | 5.6% | $217 |
| Naive: lane median rate/mile x distance | $186 | $141 | 8.4% | 4.5% | $152 |
| Starter LightGBM (log rate) | $156 | $111 | 6.8% | 3.5% | $134 |
| LightGBM, cleaned, no trend | $119 | $74 | 5.2% | 2.7% | $146 |
| LightGBM, cleaned + linear trend | $92 | $47 | 4.1% | 1.5% | $91 |
| same + lane target encoding | $92 | $46 | 4.1% | 1.5% | $91 |
| same + quote_signal | $128 | $83 | 5.8% | 1.6% | $87 |
| Ridge only (with city one-hots) | $94 | $48 | 4.2% | 1.5% | $96 |
| **Ridge + LightGBM residual (final)** | **$90** | **$44** | **4.0%** | **1.4%** | **$90** |
| final model without market_index | $141 | $96 | 6.2% | 3.8% | $176 |

Mean of 4 folds. "Clean-row MAE" leaves out scored loads whose posted rate is more than 25% off their
lane's median; it is there to show how much of the error is label noise, not as the headline number.

On the Sep-Oct holdout the final model gets $90 MAE and 1.3% median APE, against $134 and 2.6% for
the starter. On loads touching hidden cities it averages $95 MAE, close to the $96 of the tree-only
model, while a Ridge with city one-hots got $111 because it gives an unknown city no effect at all.

## Why this model

The two things that matter most are the time drift and the market index, and both need to
extrapolate: Nov/Dec come after everything in training, and trees just repeat the last level they saw.
Adding a linear trend term to a plain LightGBM cuts its MAE from $119 to $92. A linear model handles both
naturally, so the Ridge carries the trend, the market index, the distance curve, weight, the
quarter-end ramp (a spline on days to quarter end, which December reuses) and equipment. LightGBM then
picks up what is left, mostly location effects from pickup and delivery coordinates and interactions
with distance. I keep city one-hots out of the Ridge so that location is learned from coordinates and
the 8 new cities are handled the same way as known ones.

Lane target encoding (out-of-fold, smoothed, fit inside each fold) only moved the MAE by about $0.40, so the
final model does not use it; coordinates plus distance already pin a lane down.

## December chart

The chart rows only have cities, distance, equipment, weight and date. Coordinates come from the city
lookup. They have no market_index, and the model needs it: without it CV MAE goes from $90 to $141, and
to $176-203 in the folds where the market moved. Rather than forecast it, I used the daily average
market index from `validation.csv`, which has around 200 loads on every December day. That is the same
input a real load quoted that day would carry. quote_signal is not used, so it needs no fill.

![](../scorer_results/candidate_december.png){ width=100% }

The prediction stays between $829 and $876, in line with the 21 Dry Van loads on this lane in training
(average $823). The weekly wave comes from the December market index, which itself cycles weekly
between about 0.83 and 1.04. The rise into late December is the quarter-end effect plus the trend.

## Limitations and next steps

- Only ten months of history, so the trend and quarter-end effects are each estimated from very few
  cycles. Year-end may behave differently from the three quarter-ends I saw, and holiday weeks are
  not modelled.
- The model depends on market_index being available at prediction time. If it were not, I would need a
  real forecast of it; the no-market model is clearly worse.
- Bad labels in the scored data put a floor on MAE. If Spotter scores with MAE, nothing in the inputs
  predicts which loads are corrupted, so I predict the normal rate.
- Next I would try per-equipment or per-region trends, a quantile model for price ranges, and a small
  hyperparameter search with an inner time split.
