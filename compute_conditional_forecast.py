"""Conditional-forecast and coverage results for Figure 4 (top row).

Extracted from figure4_part1.ipynb so the 1000-trajectory simulation and the
PGF conditional-quantile sweep run outside the notebook. Both PGF surrogates
(lognormal t=-10 and normal) are evaluated on the same simulated trajectories.
Two CSVs are written:

  dat/conditional_forecast_example.csv
      The example trajectory (trajectory 0) and its 95% conditional prediction
      interval -- columns: surrogate, day, cases, pi_low, pi_high. pi_low/pi_high
      are NaN over the calibration window and hold the 2.5%/97.5% PGF quantiles
      over the out-of-sample horizon. One block of rows per surrogate.
  dat/conditional_coverage.csv
      Empirical vs nominal coverage of the conditional prediction intervals,
      across all trajectories, at selected out-of-sample times -- columns:
      surrogate, data_type, horizon, nominal_pi, coverage.

Reproducibility: trajectories are generated with np.random.default_rng(59) plus
a global np.random.seed(46) -- both needed because get_initial_conditions draws
from the global stream. Run this script clean.
"""

from datetime import datetime, timedelta

import jax.numpy as jnp
import numpy as np
import pandas as pd
from fastprogress import progress_bar

import epydemix
from SLIR import *  # epgf, get_initial_conditions, load_sim_model,
                    # load_pgf_model, initial_infections, ...

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
T = 42                  # total horizon (days)
Tcal = 28               # calibration window (days)
asc_prob = 0.2          # case ascertainment probability
nb_sim = 1000           # number of synthetic trajectories

assert T % 7 == 0 and Tcal % 7 == 0, "T and Tcal must be whole weeks"
nb_week = T // 7
Wcal = Tcal // 7

start_date = datetime(2024, 9, 28)
end_date = start_date + timedelta(days=T - 1)

DATA_RNG_SEED = 59      # seeds the np.random.Generator
GLOBAL_SEED = 46        # seeds the global np.random stream (initial conditions)

t_sel = np.array([30, 40])   # out-of-sample days  for daily coverage
w_sel = np.array([5, 6])     # out-of-sample weeks for weekly coverage

QLIST = jnp.arange(0.025, 1, 0.025)   # 39 quantile levels

FORECAST_CSV = "dat/conditional_forecast_example.csv"
COVERAGE_CSV = "dat/conditional_coverage.csv"

# PGF surrogate configurations: (label, surrogate name, surrogate_kwargs)
SURROGATE_CONFIGS = [
    ("lognormal", "lognormal", {"translation": -10}),
    ("normal",    "normal",    {}),
]


# --------------------------------------------------------------------------
# Synthetic data -- 1000 trajectories, daily and weekly aggregates
# --------------------------------------------------------------------------
sim_model = load_sim_model()

rng = np.random.default_rng(DATA_RNG_SEED)
np.random.seed(GLOBAL_SEED)

daily_cases = np.empty((nb_sim, T), dtype=np.int64)
weekly_cases = np.empty((nb_sim, nb_week), dtype=np.int64)
for i in range(nb_sim):
    ic = get_initial_conditions(initial_infections)
    res = epydemix.simulate(
        epimodel=sim_model,
        start_date=start_date,
        end_date=end_date,
        initial_conditions_dict=ic,
        rng=rng,
    )
    daily_infections = np.asarray(res.transitions['L_to_I_total'], dtype=int)
    daily_cases[i] = np.random.binomial(daily_infections, asc_prob)
    weekly_cases[i] = daily_cases[i].reshape(-1, 7).sum(axis=1)


# --------------------------------------------------------------------------
# PGF conditional forecast quantiles -- one observable per day / per week.
# predict.quantile(data=...) returns quantiles over the forecast horizon
# (T - Tcal days, nb_week - Wcal weeks). Same data, one quantile sweep per
# surrogate; results are tagged with a `surrogate` column.
# --------------------------------------------------------------------------
PI = np.asarray(QLIST[:-20:-1] - QLIST[:19])   # 19 nominal coverage levels


def coverage(cases, q_cond, sel, cal):
    """Empirical coverage of the central PIs at out-of-sample times `sel`."""
    ind = sel - 1
    y = cases[:, None, ind]
    q_pred = q_cond[:, :, ind - cal]
    lower = q_pred[:, :19, :]
    upper = q_pred[:, :-20:-1, :]
    hits = ((lower <= y) & (y <= upper)).T   # (len(sel), 19, nb_sim)
    return np.asarray(hits.mean(axis=2))     # (len(sel), 19)


# build the daily + weekly observable models once, reuse across surrogates
model_daily = load_pgf_model()
for t in jnp.arange(1, T + 1):
    model_daily.add_observable('new_infectious', [t],
                               func=lambda y, params: 1 - asc_prob + asc_prob * y)
model_weekly = load_pgf_model()
for w in range(nb_week):
    model_weekly.add_observable('new_infectious',
                                jnp.arange(1 + w * 7, 1 + (w + 1) * 7),
                                func=lambda y, params: 1 - asc_prob + asc_prob * y)

forecast_rows = []
coverage_rows = []
for label, surrogate, surrogate_kwargs in SURROGATE_CONFIGS:
    print(f"=== surrogate = {label} ===", flush=True)

    predict = epgf.Predict(model_daily, surrogate=surrogate,
                           surrogate_kwargs=surrogate_kwargs)
    print(f"PGF daily conditional quantiles for {nb_sim} trajectories...", flush=True)
    pgf_quantiles_cond_daily = jnp.array([
        predict.quantile(q=QLIST, data=jnp.array(daily_cases[i, :Tcal]))
        for i in progress_bar(range(nb_sim))
    ])

    predict_week = epgf.Predict(model_weekly, surrogate=surrogate,
                                surrogate_kwargs=surrogate_kwargs)
    print(f"PGF weekly conditional quantiles for {nb_sim} trajectories...", flush=True)
    pgf_quantiles_cond_weekly = jnp.array([
        predict_week.quantile(q=QLIST, data=jnp.array(weekly_cases[i, :Wcal]))
        for i in progress_bar(range(nb_sim))
    ])

    # example trajectory (trajectory 0) + its 95% conditional prediction interval
    band = np.asarray(pgf_quantiles_cond_daily[0])   # (39 quantiles, T - Tcal days)
    assert band.shape == (len(QLIST), T - Tcal)
    pi_low = np.full(T, np.nan)
    pi_high = np.full(T, np.nan)
    pi_low[Tcal:] = band[0]      # 2.5%  quantile over the forecast horizon
    pi_high[Tcal:] = band[-1]    # 97.5% quantile
    for d, c, lo, hi in zip(np.arange(1, T + 1), daily_cases[0], pi_low, pi_high):
        forecast_rows.append({'surrogate': label, 'day': int(d), 'cases': int(c),
                              'pi_low': float(lo), 'pi_high': float(hi)})

    # coverage at the selected out-of-sample times
    coverage_daily = coverage(daily_cases, pgf_quantiles_cond_daily, t_sel, Tcal)
    coverage_weekly = coverage(weekly_cases, pgf_quantiles_cond_weekly, w_sel, Wcal)
    for cov, sel, dtype in [(coverage_daily, t_sel, 'daily'),
                            (coverage_weekly, w_sel, 'weekly')]:
        for k, h in enumerate(sel):
            for pi_val, cov_val in zip(PI, cov[k]):
                coverage_rows.append({
                    'surrogate': label, 'data_type': dtype, 'horizon': int(h),
                    'nominal_pi': float(pi_val), 'coverage': float(cov_val),
                })

    # incremental writes after each surrogate so partial results stay inspectable
    pd.DataFrame(forecast_rows).to_csv(FORECAST_CSV, index=False)
    pd.DataFrame(coverage_rows).to_csv(COVERAGE_CSV, index=False)
    print(f"Saved partial {FORECAST_CSV} and {COVERAGE_CSV}", flush=True)

print(f"\nSaved {FORECAST_CSV} ({len(forecast_rows)} rows) and "
      f"{COVERAGE_CSV} ({len(coverage_rows)} rows)", flush=True)
