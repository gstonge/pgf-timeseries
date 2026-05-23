"""Compute energy scores (PGF vs ABC-SMC) for weekly-case calibration.

Companion to compute_energy_score_daily_cases.py: same model and seeds, but the
daily reported cases are aggregated into 7-day bins before inference, giving
larger per-bin counts. With Tcal and seeds matched to the daily-case script the
underlying daily trajectories are identical -- a clean nested comparison.
Results -> dat/energy_scores_weekly_cases.csv (long format).

The weekly PGF model uses one observable per week spanning 7 days, so its dummy
variable is conjugate to the weekly reported-case sum (cf. figure4_part1.ipynb).

Reproducibility: trajectories are generated with np.random.default_rng(59) plus
a global np.random.seed(46) -- both needed because get_initial_conditions draws
from the global stream. Run this script clean (no other np.random consumers
before the data-gen block).
"""

from datetime import datetime, timedelta

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import stats

import epydemix
from SLIR import *  # epgf, ABCSampler, beta, rho, R, infectious_period,
                    # initial_infections, get_initial_conditions, load_sim_model,
                    # load_pgf_model, ...

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
Tcal = 28               # calibration window (days); must be a multiple of 7
asc_prob = 0.2          # case ascertainment probability
nb_sim = 10             # number of synthetic data trajectories ("runs")
num_particles = 1000    # ABC-SMC particles
num_generations = 8     # ABC-SMC generations (ES recorded after each)

assert Tcal % 7 == 0, "Tcal must be a whole number of weeks"
Wcal = Tcal // 7        # calibration window (weeks)

start_date = datetime(2024, 9, 28)
end_date = start_date + timedelta(days=Tcal - 1)

DATA_RNG_SEED = 59      # seeds the np.random.Generator
GLOBAL_SEED = 46        # seeds the global np.random stream (initial conditions)

PGF_GRID = jnp.linspace(0.01, 0.075, 1000)  # beta grid
OUTPUT_CSV = "dat/energy_scores_weekly_cases.csv"

# PGF surrogate configurations: normal, plus a lognormal translation scan.
# Each entry is (method label, surrogate name, surrogate_kwargs).
PGF_CONFIGS = [("PGF-normal", "normal", {})]
for _tr in (-0.5, -2, -5, -10, -20, -50, -100):
    PGF_CONFIGS.append((f"PGF-lognormal-t{_tr:g}", "lognormal", {"translation": _tr}))


# --------------------------------------------------------------------------
# Energy score helpers -- CRPS of a forecast against the scalar truth.
# energy_score_from_pdf scores the PGF posterior pdf; the *_weighted_samples
# variant scores the importance-weighted ABC-SMC particle set.
# --------------------------------------------------------------------------
def energy_score_from_pdf(pdf, x, y):
    F = jnp.cumsum(pdf)
    dx = jnp.diff(x)
    E = jnp.sum(pdf * jnp.abs(x - y)) - jnp.sum(dx * F[:-1] * (1 - F[:-1]))
    return E


def energy_score_from_weighted_samples(xs, y, weights):
    """CRPS for an importance-weighted sample (weights need not be normalised)."""
    w = weights / jnp.sum(weights)
    order = jnp.argsort(xs)
    x_sorted = xs[order]
    w_sorted = w[order]
    W_below = jnp.cumsum(w_sorted) - w_sorted  # weight strictly below each point
    term1 = jnp.sum(w * jnp.abs(xs - y))
    term2 = jnp.sum(w_sorted * x_sorted * (2 * W_below + w_sorted - 1))
    return term1 - term2


# --------------------------------------------------------------------------
# Synthetic data -- daily cases generated as in figure4_part2.ipynb, then
# aggregated into 7-day bins.
# --------------------------------------------------------------------------
sim_model = load_sim_model()

rng = np.random.default_rng(DATA_RNG_SEED)
np.random.seed(GLOBAL_SEED)

daily_cases = np.empty((nb_sim, Tcal), dtype=np.int64)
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

weekly_cases = daily_cases.reshape(nb_sim, Wcal, 7).sum(axis=2)


# --------------------------------------------------------------------------
# ABC simulation wrapper (closes over the module-global `rng`, as in the notebook)
# Daily simulated cases are aggregated into 7-day bins to match the observed data.
# --------------------------------------------------------------------------
def simulate_wrapper(params):
    initial_conditions_dict = get_initial_conditions(initial_infections)
    results = epydemix.simulate(
        epimodel=params["epimodel"],
        start_date=params["start_date"],
        end_date=params["end_date"],
        initial_conditions_dict=initial_conditions_dict,
        beta=params["beta"],
        rng=rng,
    )
    daily_infections = np.asarray(results.transitions['L_to_I_total'], dtype=int)
    daily = np.random.binomial(daily_infections, asc_prob)
    weekly = daily.reshape(-1, 7).sum(axis=1)
    return {"data": weekly}


# --------------------------------------------------------------------------
# PGF model -- one observable per week, spanning 7 days, so the dummy variable
# is conjugate to the weekly reported-case sum.
# --------------------------------------------------------------------------
model = load_pgf_model()
for w in range(Wcal):
    model.add_observable('new_infectious', jnp.arange(1 + w * 7, 1 + (w + 1) * 7),
                         func=lambda y, params: 1 - asc_prob + asc_prob * y)

logp_beta = epgf.LogGammaLogDensity(variate='log_beta', shape=3, scale=beta / 3)

# PGF inference grid (fixed across trajectories)
params_batch = {'log_beta': jnp.log(PGF_GRID)}
Rvec = infectious_period * rho * jnp.exp(params_batch['log_beta'])
print(f"PGF R grid spans [{float(Rvec.min()):.3f}, {float(Rvec.max()):.3f}] "
      f"(truth R = {R})", flush=True)


# --------------------------------------------------------------------------
# Inference loop
# --------------------------------------------------------------------------
records = []
for it, data in enumerate(weekly_cases):
    print(f"Data sample {it + 1}/{nb_sim}", flush=True)

    # ---- ABC-SMC: energy score recorded after each generation ----
    sampler = ABCSampler(
        simulation_function=simulate_wrapper,
        priors={"beta": stats.gamma(a=3, scale=beta / 3)},
        parameters={
            "epimodel": sim_model,
            "start_date": start_date,
            "end_date": end_date,
        },
        observed_data=data,
    )
    abc_results = sampler.calibrate(
        strategy="smc", num_particles=num_particles, num_generations=num_generations,
    )
    for gen in range(num_generations):
        abc_R = jnp.array(
            abc_results.posterior_distributions[gen]['beta'].to_numpy()
            * infectious_period * rho
        )
        # ABC-SMC particles carry importance weights (uniform only at gen 0)
        abc_w = jnp.array(abc_results.weights[gen], dtype=abc_R.dtype)
        abc_w = abc_w / abc_w.sum()
        w_mean = float(jnp.sum(abc_w * abc_R))
        w_std = float(jnp.sqrt(jnp.sum(abc_w * (abc_R - w_mean) ** 2)))
        records.append({
            "data_sample": it,
            "method": "ABC",
            "num_generations": gen + 1,
            "energy_score": float(energy_score_from_weighted_samples(abc_R, R, abc_w)),
            "post_mean": w_mean,
            "post_std": w_std,
        })

    # ---- PGF: energy score from the posterior pdf on R; normal + lognormal scan ----
    for method_name, surrogate, surrogate_kwargs in PGF_CONFIGS:
        loglikelihood = epgf.LogLikelihood(model, variate=data, surrogate=surrogate,
                                           surrogate_kwargs=surrogate_kwargs)
        logposterior = epgf.LogPosterior(model, loglikelihood, logp_beta)
        lp_batch = jax.vmap(logposterior)(params_batch)
        # apply the 1/beta Jacobian to correct the density
        log_post = lp_batch - params_batch['log_beta']
        post = jnp.exp(log_post - log_post.max())
        post /= post.sum()
        es = float(energy_score_from_pdf(post, Rvec, R))
        post_mean = float(jnp.sum(post * Rvec))
        post_std = float(jnp.sqrt(jnp.sum(post * (Rvec - post_mean) ** 2)))
        records.append({
            "data_sample": it,
            "method": method_name,
            "num_generations": pd.NA,  # PGF has no generation concept
            "energy_score": es,
            "post_mean": post_mean,
            "post_std": post_std,
        })

    # write after each trajectory so a long run can be resumed / inspected early
    pd.DataFrame(records).to_csv(OUTPUT_CSV, index=False)

df = pd.DataFrame(records)
print(f"\nSaved {len(df)} rows to {OUTPUT_CSV}")
print(df.groupby(["method", "num_generations"], dropna=False)[
    ["energy_score", "post_mean", "post_std"]].mean())
