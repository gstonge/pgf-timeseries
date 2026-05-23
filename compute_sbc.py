"""Simulation-based calibration (SBC) of the PGF posterior.

Extracted from figure4_part2.ipynb (cells under '### Simulation-based
calibration') so the slow sweep can run outside the notebook. Uses the rank-
statistic diagnostic of Talts et al. (2018, arXiv:1804.06788):

  1. draw a planted parameter from the prior and simulate synthetic data;
  2. evaluate the PGF posterior on a grid and draw L posterior samples;
  3. record the rank of the planted parameter among the sorted samples.

If the posterior is well calibrated the rank statistic is uniform on
{0, ..., L}.

The sweep covers daily- and weekly-case calibration, two lower prior bounds
Rmin in {0.5, 1.0} (Rmax fixed at 3.0), two posterior-sample sizes
L in {10, 20}, and both PGF surrogates (lognormal t=-10 and normal). Results ->
dat/sbc_results.csv (long format, includes a `surrogate` column).

Reproducibility: planted parameters are drawn with a dedicated Generator so the
global np.random stream stays clean for data generation; data generation is
re-seeded (np.random.default_rng(59) + global np.random.seed(46)) before each
Rmin block. Within a Rmin block the daily trajectories are generated once and
reused for both daily and weekly calibration (a clean nested comparison).
"""

from datetime import datetime, timedelta

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from fastprogress import progress_bar
from scipy import stats

import epydemix
from SLIR import *  # epgf, beta, rho, R, infectious_period, initial_infections,
                    # get_initial_conditions, load_sim_model, load_pgf_model, ...

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
Tcal = 28               # calibration window (days); must be a multiple of 7
asc_prob = 0.2          # case ascertainment probability

assert Tcal % 7 == 0, "Tcal must be a whole number of weeks"
Wcal = Tcal // 7        # calibration window (weeks)

Rmax = 3.0              # upper bound of the uniform prior on R
RMIN_VALUES = [0.5, 1.0]   # lower bounds of the uniform prior on R
L_VALUES = [10, 20]        # number of posterior samples drawn per replicate
num_samples = 5000      # SBC replicates per Rmin
resolution = 200        # posterior grid points (beta)

# PGF surrogate configurations: (label, surrogate name, surrogate_kwargs)
SURROGATE_CONFIGS = [
    ("lognormal", "lognormal", {"translation": -10}),
    ("normal",    "normal",    {}),
]

start_date = datetime(2024, 9, 28)
end_date = start_date + timedelta(days=Tcal - 1)

DATA_RNG_SEED = 59      # seeds the np.random.Generator (epydemix noise)
GLOBAL_SEED = 46        # seeds the global np.random stream (initial conditions)
PLANTED_SEED = 100      # base seed for drawing planted parameters
JAX_KEY_SEED = 103      # base key for posterior resampling

OUTPUT_CSV = "dat/sbc_results.csv"


# --------------------------------------------------------------------------
# Simulation wrapper -- generates one synthetic daily trajectory for a given
# beta. Closes over the module-global `rng`, as in figure4_part2.ipynb; `rng`
# is rebound at the start of each Rmin block (see below).
# --------------------------------------------------------------------------
sim_model = load_sim_model()
rng = np.random.default_rng(DATA_RNG_SEED)


def simulate_wrapper(params):
    initial_conditions_dict = get_initial_conditions(initial_infections)
    results = epydemix.simulate(
        epimodel=sim_model,
        start_date=start_date,
        end_date=end_date,
        initial_conditions_dict=initial_conditions_dict,
        beta=params["beta"],
        rng=rng,
    )
    daily_infections = np.asarray(results.transitions['L_to_I_total'], dtype=int)
    return {"data": np.random.binomial(daily_infections, asc_prob)}


# --------------------------------------------------------------------------
# PGF model builder -- one observable per day (daily) or per week (weekly),
# plus a runtime `data` parameter so the posterior can be scanned over the
# synthetic datasets without rebuilding the model.
# --------------------------------------------------------------------------
def build_pgf_model(weekly):
    model = load_pgf_model()
    if weekly:
        for w in range(Wcal):
            model.add_observable('new_infectious',
                                 jnp.arange(1 + w * 7, 1 + (w + 1) * 7),
                                 func=lambda y, params: 1 - asc_prob + asc_prob * y)
        length = Wcal
    else:
        for t in jnp.arange(1, Tcal + 1):
            model.add_observable('new_infectious', [t],
                                 func=lambda y, params: 1 - asc_prob + asc_prob * y)
        length = Tcal
    model.add_param('data', jnp.ones(length), param_type='runtime')
    return model


# --------------------------------------------------------------------------
# SBC sweep
# --------------------------------------------------------------------------
records = []
for i_rmin, Rmin in enumerate(RMIN_VALUES):
    print(f"=== Rmin = {Rmin} (Rmax = {Rmax}) ===", flush=True)

    # planted parameters: uniform on R -> beta. A dedicated Generator keeps the
    # global np.random stream untouched for reproducible data generation.
    prior = stats.uniform(loc=Rmin, scale=Rmax - Rmin)
    planted_R = prior.rvs(num_samples,
                          random_state=np.random.default_rng(PLANTED_SEED + i_rmin))
    planted_beta = planted_R / (infectious_period * rho)

    # synthetic daily trajectories -- re-seed both streams for reproducibility
    rng = np.random.default_rng(DATA_RNG_SEED)
    np.random.seed(GLOBAL_SEED)
    print(f"Simulating {num_samples} datasets...", flush=True)
    simulated_daily = np.array([simulate_wrapper({'beta': b})['data']
                                for b in progress_bar(planted_beta)])
    simulated_weekly = simulated_daily.reshape(num_samples, Wcal, 7).sum(axis=2)

    # per-replicate jax keys (split once per L value inside the loop)
    keys = jax.random.split(jax.random.key(JAX_KEY_SEED), num=num_samples)

    for data_type in ("daily", "weekly"):
        data = simulated_daily if data_type == "daily" else simulated_weekly

        model = build_pgf_model(data_type == "weekly")
        grid = jnp.linspace(Rmin / (infectious_period * rho),
                            Rmax / (infectious_period * rho), resolution)
        params_batch = {'log_beta': jnp.log(grid)}
        beta_support = grid

        for surrogate_label, surrogate, surrogate_kwargs in SURROGATE_CONFIGS:
            print(f"--- {data_type} posteriors ({surrogate_label} surrogate) ---",
                  flush=True)
            loglikelihood = epgf.LogLikelihood(model, variate='data',
                                               surrogate=surrogate,
                                               surrogate_kwargs=surrogate_kwargs)
            logposterior = epgf.LogPosterior(model, loglikelihood)  # uniform prior
            logposterior_batched = jax.vmap(logposterior, in_axes=(0, None))

            for i in progress_bar(range(num_samples)):
                # No 1/beta Jacobian here: the posterior holds only the
                # likelihood (an implicit flat prior on beta). A uniform-on-R
                # prior is also uniform-on-beta, and planted_beta is drawn from
                # exactly that, so `post` over the uniform-beta grid is already
                # the correct posterior.
                log_post = logposterior_batched(params_batch, {'data': data[i]})
                post = jnp.exp(log_post - log_post.max())
                post = post / post.sum()
                # posterior evaluation is L-independent; resample for each L
                subkeys = jax.random.split(keys[i], num=len(L_VALUES))
                for L, subkey in zip(L_VALUES, subkeys):
                    s = jax.random.choice(subkey, beta_support, shape=(L,), p=post)
                    rank = int(jnp.searchsorted(jnp.sort(s), planted_beta[i]))
                    records.append({
                        "surrogate": surrogate_label,
                        "data_type": data_type,
                        "Rmin": Rmin,
                        "Rmax": Rmax,
                        "L": L,
                        "replicate": i,
                        "planted_R": float(planted_R[i]),
                        "planted_beta": float(planted_beta[i]),
                        "rank_statistic": rank,
                    })

            # write after each (Rmin, data_type, surrogate) block so a long run
            # is resumable
            pd.DataFrame(records).to_csv(OUTPUT_CSV, index=False)

df = pd.DataFrame(records)
print(f"\nSaved {len(df)} rows to {OUTPUT_CSV}")
print(df.groupby(["surrogate", "data_type", "Rmin", "L"])["rank_statistic"]
        .agg(["mean", "count"]))
