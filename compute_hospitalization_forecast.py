"""Compute PGF hospitalization inference + forecast for a US state.

Loads the FluSight weekly-hospital-admissions time series for the given state at
a chosen as-of snapshot, runs HMC on the SLIhHR PGF model (priors centered on
the location's state-dependent beta), and draws posterior-predictive
trajectories for both the calibration window and a multi-week forecast horizon.

Three CSVs are written to --out-dir, keyed by a lowercased / underscored
location name (e.g. 'california', 'new_york'):
  * hospitalization_inference_<location_key>.csv -- one row per HMC sample
    (log_beta, log_n, beta, n, R, location).
  * hospitalization_forecast_<location_key>.csv  -- long-format posterior
    trajectories; one row per (trajectory_id, forecast_week): target_end_date,
    hospitalizations, location.
  * hospitalization_observed_<location_key>.csv  -- the calibration
    observations plus the same number of forecast weeks pulled from the
    newest as-of in the FluSight file (matches figure5's reference markers).
"""

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

import epgf
from SLIhHR import (
    asym_factor,
    load_population,
    load_pgf_model,
    mu,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--location', default='California',
                   help='US state name as it appears in the FluSight location_name column.')
    p.add_argument('--as-of', default='2024-11-16',
                   help='FluSight snapshot date and end of calibration window (YYYY-MM-DD).')
    p.add_argument('--cal-start', default='2024-09-29',
                   help='First retained target_end_date (exclusive lower bound).')
    p.add_argument('--forecast-weeks', type=int, default=4)
    p.add_argument('--num-warmup', type=int, default=1000)
    p.add_argument('--num-samples', type=int, default=1000)
    p.add_argument('--num-traj-per-sample', type=int, default=10)
    p.add_argument('--hmc-seed', type=int, default=56)
    p.add_argument('--predict-seed', type=int, default=103)
    p.add_argument('--flusight-csv',
                   default='./dat/time-series_flusight_2026-05-04.csv')
    p.add_argument('--out-dir', default='./dat/hospitalization')
    p.add_argument('--surrogate', default='lognormal')
    p.add_argument('--surrogate-translation', type=float, default=-10.0)
    return p.parse_args()


def main():
    args = parse_args()

    as_of = pd.Timestamp(args.as_of)
    cal_start = pd.Timestamp(args.cal_start)
    location_key = args.location.lower().replace(' ', '_')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Population + model ----------------------------------------------------
    pop = load_population(args.location)
    print(f"location={args.location} key={location_key} rho={pop.rho:.4f} "
          f"beta={pop.beta:.5f} n0={pop.initial_infections:.1f}", flush=True)
    model = load_pgf_model(args.location)

    # --- Load and filter the FluSight time series ------------------------------
    raw = pd.read_csv(args.flusight_csv, parse_dates=['as_of', 'target_end_date'])

    cal = raw[(raw['location_name'] == args.location)
              & (raw['target'] == 'wk inc flu hosp')
              & (raw['as_of'] == as_of)
              & (raw['target_end_date'] > cal_start)].copy()
    cal = cal.sort_values('target_end_date').reset_index(drop=True)
    if cal.empty:
        raise SystemExit(f"No FluSight rows for location={args.location} as_of={args.as_of}; "
                         "check spelling and snapshot availability.")

    # Drop leading NaN weeks (some states have no reported admissions for the
    # first weeks of the season). A NaN in the middle of the kept window would
    # corrupt the likelihood, so we error out in that case.
    first_valid = cal['observation'].first_valid_index()
    if first_valid is None:
        raise SystemExit(f"All calibration observations are NaN for {args.location}.")
    if first_valid > 0:
        print(f"dropping {first_valid} leading NaN week(s) "
              f"(through {cal['target_end_date'].iloc[first_valid - 1].date()})",
              flush=True)
        cal = cal.iloc[first_valid:].reset_index(drop=True)
    if cal['observation'].isna().any():
        bad = cal.loc[cal['observation'].isna(), 'target_end_date'].tolist()
        raise SystemExit(f"NaN observation(s) inside calibration window for "
                         f"{args.location}: {bad}")

    observed_data = cal['observation'].values
    num_weeks_cal = len(cal)
    print(f"calibration: {num_weeks_cal} weeks "
          f"({cal['target_end_date'].min().date()} → {cal['target_end_date'].max().date()})",
          flush=True)

    cal_end_date = cal['target_end_date'].max()
    forecast_dates = [cal_end_date + timedelta(weeks=i) for i in range(1, args.forecast_weeks + 1)]

    # --- Add weekly observables for the calibration window --------------------
    T = 7 * num_weeks_cal
    tobs = jnp.arange(7, T + 1, 7)
    for t in tobs:
        model.add_observable('new_hospitalized', jnp.arange(int(t) - 7 + 1, int(t) + 1))

    # --- Priors, likelihood, posterior ----------------------------------------
    logprior_beta = epgf.LogGammaLogDensity('log_beta', shape=3, scale=pop.beta / 3)
    logprior_n = epgf.LogGammaLogDensity('log_n', shape=3., scale=pop.initial_infections / 3)
    loglikelihood = epgf.LogLikelihood(
        model,
        variate=observed_data,
        surrogate=args.surrogate,
        surrogate_kwargs={'translation': args.surrogate_translation},
    )
    logposterior = epgf.LogPosterior(model, loglikelihood, logprior_beta, logprior_n)

    # --- HMC inference ---------------------------------------------------------
    print(f"HMC: warmup={args.num_warmup} samples={args.num_samples} seed={args.hmc_seed}",
          flush=True)
    infer_params_init = model.infer_params_defaults
    samples, infos = epgf.hmc_sampling(
        logposterior,
        infer_params_init,
        warmup_steps=args.num_warmup,
        num_samples=args.num_samples,
        seed=args.hmc_seed,
    )

    res_pgf = pd.concat(
        [pd.DataFrame(samples), pd.DataFrame(model.untransform(samples))],
        axis=1,
    )
    res_pgf['R'] = asym_factor * pop.rho * res_pgf['beta'] / mu
    res_pgf['location'] = args.location

    inference_path = out_dir / f"hospitalization_inference_{location_key}.csv"
    res_pgf.to_csv(inference_path, index=False)
    print(f"wrote {inference_path} ({len(res_pgf)} samples)", flush=True)

    # --- Add forecast-horizon observables before building Predict -------------
    tobs_supp = [int(tobs.max()) + 7 * i for i in range(1, args.forecast_weeks + 1)]
    for t in tobs_supp:
        model.add_observable('new_hospitalized', jnp.arange(int(t) - 7 + 1, int(t) + 1))

    # --- Posterior-predictive trajectories ------------------------------------
    predict = epgf.Predict(
        model,
        surrogate=args.surrogate,
        surrogate_kwargs={'translation': args.surrogate_translation},
    )
    key = jax.random.key(seed=args.predict_seed)
    keys = jax.random.split(key, num=len(res_pgf))

    trajs = []
    for i, params in res_pgf[['log_beta', 'log_n']].iterrows():
        trajs.append(predict.sample(
            key=keys[i],
            num_samples=args.num_traj_per_sample,
            data=observed_data,
            infer_params=dict(params),
        ))
    post_traj = np.asarray(jnp.concatenate(trajs))
    print(f"trajectories: shape={post_traj.shape}", flush=True)

    n_traj, n_weeks = post_traj.shape
    if n_weeks != args.forecast_weeks:
        raise SystemExit(f"Predict returned {n_weeks} weeks but forecast horizon is "
                         f"{args.forecast_weeks}; check observable / data alignment.")
    forecast_long = pd.DataFrame({
        'trajectory_id': np.repeat(np.arange(n_traj), n_weeks),
        'forecast_week': np.tile(np.arange(1, n_weeks + 1), n_traj),
        'target_end_date': np.tile([d.strftime('%Y-%m-%d') for d in forecast_dates], n_traj),
        'hospitalizations': post_traj.reshape(-1),
    })
    forecast_long['location'] = args.location

    forecast_path = out_dir / f"hospitalization_forecast_{location_key}.csv"
    forecast_long.to_csv(forecast_path, index=False)
    print(f"wrote {forecast_path} ({len(forecast_long)} rows; "
          f"{n_traj} trajectories × {n_weeks} weeks)", flush=True)

    # --- Observed reference series (current + newest as_of) -------------------
    newest_as_of = raw['as_of'].max()
    end_window = cal_end_date + timedelta(weeks=args.forecast_weeks)
    ref = raw[(raw['location_name'] == args.location)
              & (raw['target'] == 'wk inc flu hosp')
              & (raw['as_of'].isin([as_of, newest_as_of]))
              & (raw['target_end_date'] > cal_start)
              & (raw['target_end_date'] <= end_window)].copy()
    ref = ref.sort_values(['as_of', 'target_end_date']).reset_index(drop=True)
    ref['in_calibration_window'] = ref['target_end_date'] <= cal_end_date
    ref['snapshot'] = np.where(ref['as_of'] == as_of, 'calibration', 'reference')
    ref_out = ref[['snapshot', 'as_of', 'target_end_date', 'observation',
                   'in_calibration_window']].copy()
    ref_out['location'] = args.location

    observed_path = out_dir / f"hospitalization_observed_{location_key}.csv"
    ref_out.to_csv(observed_path, index=False)
    print(f"wrote {observed_path} ({len(ref_out)} rows; "
          f"as_of snapshots: {as_of.date()}, {newest_as_of.date()})", flush=True)


if __name__ == "__main__":
    main()
