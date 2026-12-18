"""Wall-clock timing of PGF vs ABC-SMC inference for weekly-case calibration.

Reruns the pipeline of compute_energy_score_weekly_cases.py (same model, seeds,
prior, 1000 particles / 8 generations, PGF lognormal surrogate with translation
-10 on a 1000-point beta grid) on the first NB_TIMED trajectories, timing each
inference. Results -> dat/timing_weekly_cases.csv (one row per trajectory and
method/variant).

Proof of equivalence: all 10 trajectories are generated exactly as in the
energy-score script and the ABC / PGF runs are interleaved in the same order
(PGF draws no numpy random numbers), so the ABC runs here are bit-identical to
the ones in the energy-score script. The energy score of every timed run is
compared against dat/energy_scores_weekly_cases.csv and printed.

PGF timing variants (all on the same grid, results blocked until ready):
  * 'PGF (as run)'      -- what the energy-score script does: build likelihood
                           and posterior, eager jax.vmap over the grid, normalise.
                           Includes any tracing on that call.
  * 'PGF (eager, warm)' -- median of repeated eager vmap calls on the same objects.
  * 'PGF (jit, compile)'-- first call of jax.jit(jax.vmap(...)), incl. compilation.
  * 'PGF (jit, warm)'   -- median of repeated calls of the compiled function.

Run clean (no other np.random consumers before the data-gen block).
"""

import platform
import subprocess
import time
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
# Configuration -- identical to compute_energy_score_weekly_cases.py
# --------------------------------------------------------------------------
Tcal = 28
asc_prob = 0.2
nb_sim = 10             # trajectories generated (to reproduce the RNG streams)
NB_TIMED = 3            # trajectories actually timed
num_particles = 1000
num_generations = 8
Wcal = Tcal // 7

start_date = datetime(2024, 9, 28)
end_date = start_date + timedelta(days=Tcal - 1)

DATA_RNG_SEED = 59
GLOBAL_SEED = 46

PGF_GRID = jnp.linspace(0.01, 0.075, 1000)
SURROGATE, SURROGATE_KWARGS = "lognormal", {"translation": -10}
NB_REPEATS = 10         # repeats for the warm PGF timings

OUTPUT_CSV = "dat/timing_weekly_cases.csv"
REFERENCE_CSV = "dat/energy_scores_weekly_cases.csv"


# energy-score helpers (copied from compute_energy_score_weekly_cases.py)
def energy_score_from_pdf(pdf, x, y):
    F = jnp.cumsum(pdf)
    dx = jnp.diff(x)
    return jnp.sum(pdf * jnp.abs(x - y)) - jnp.sum(dx * F[:-1] * (1 - F[:-1]))


def energy_score_from_weighted_samples(xs, y, weights):
    w = weights / jnp.sum(weights)
    order = jnp.argsort(xs)
    x_sorted = xs[order]
    w_sorted = w[order]
    W_below = jnp.cumsum(w_sorted) - w_sorted
    term1 = jnp.sum(w * jnp.abs(xs - y))
    term2 = jnp.sum(w_sorted * x_sorted * (2 * W_below + w_sorted - 1))
    return term1 - term2


# --------------------------------------------------------------------------
# Synthetic data -- identical to the energy-score script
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

num_simulations = 0  # counts ABC forward simulations


def simulate_wrapper(params):
    global num_simulations
    num_simulations += 1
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
    return {"data": daily.reshape(-1, 7).sum(axis=1)}


model = load_pgf_model()
for w in range(Wcal):
    model.add_observable('new_infectious', jnp.arange(1 + w * 7, 1 + (w + 1) * 7),
                         func=lambda y, params: 1 - asc_prob + asc_prob * y)

logp_beta = epgf.LogGammaLogDensity(variate='log_beta', shape=3, scale=beta / 3)
params_batch = {'log_beta': jnp.log(PGF_GRID)}
Rvec = infectious_period * rho * PGF_GRID

reference = pd.read_csv(REFERENCE_CSV)


def reference_es(it, method, gen=None):
    rows = reference[(reference['data_sample'] == it) & (reference['method'] == method)]
    if gen is not None:
        rows = rows[rows['num_generations'] == gen]
    return float(rows['energy_score'].iloc[0])


def normalised_posterior(lp_batch):
    log_post = lp_batch - params_batch['log_beta']
    post = jnp.exp(log_post - log_post.max())
    return post / post.sum()


# --------------------------------------------------------------------------
# Timing loop -- ABC then PGF per trajectory, in the energy-score script's order
# --------------------------------------------------------------------------
records = []
for it, data in enumerate(weekly_cases[:NB_TIMED]):
    print(f"=== Trajectory {it + 1}/{NB_TIMED} ===", flush=True)

    # ---- ABC-SMC ----
    sampler = ABCSampler(
        simulation_function=simulate_wrapper,
        priors={"beta": stats.gamma(a=3, scale=beta / 3)},
        parameters={"epimodel": sim_model, "start_date": start_date,
                    "end_date": end_date},
        observed_data=data,
    )
    num_simulations = 0
    t0 = time.perf_counter()
    abc_results = sampler.calibrate(strategy="smc", num_particles=num_particles,
                                    num_generations=num_generations)
    abc_seconds = time.perf_counter() - t0

    gen = num_generations - 1
    abc_R = jnp.array(abc_results.posterior_distributions[gen]['beta'].to_numpy()
                      * infectious_period * rho)
    abc_w = jnp.array(abc_results.weights[gen], dtype=abc_R.dtype)
    es = float(energy_score_from_weighted_samples(abc_R, R, abc_w / abc_w.sum()))
    records.append({"data_sample": it, "method": "ABC-SMC", "seconds": abc_seconds,
                    "num_simulations": num_simulations, "energy_score": es,
                    "reference_energy_score": reference_es(it, "ABC", num_generations)})

    # ---- PGF, as run in the energy-score script ----
    t0 = time.perf_counter()
    loglikelihood = epgf.LogLikelihood(model, variate=data, surrogate=SURROGATE,
                                       surrogate_kwargs=SURROGATE_KWARGS)
    logposterior = epgf.LogPosterior(model, loglikelihood, logp_beta)
    post = normalised_posterior(jax.vmap(logposterior)(params_batch)).block_until_ready()
    pgf_seconds = time.perf_counter() - t0
    es = float(energy_score_from_pdf(post, Rvec, R))
    ref = reference_es(it, "PGF-lognormal-t-10")
    records.append({"data_sample": it, "method": "PGF (as run)", "seconds": pgf_seconds,
                    "energy_score": es, "reference_energy_score": ref})

    # ---- PGF, eager, warm ----
    times = []
    for _ in range(NB_REPEATS):
        t0 = time.perf_counter()
        normalised_posterior(jax.vmap(logposterior)(params_batch)).block_until_ready()
        times.append(time.perf_counter() - t0)
    records.append({"data_sample": it, "method": "PGF (eager, warm)",
                    "seconds": float(np.median(times))})

    # ---- PGF, jit ----
    posterior_fn = jax.jit(lambda p: normalised_posterior(jax.vmap(logposterior)(p)))
    t0 = time.perf_counter()
    post_jit = posterior_fn(params_batch).block_until_ready()
    records.append({"data_sample": it, "method": "PGF (jit, compile)",
                    "seconds": time.perf_counter() - t0,
                    "energy_score": float(energy_score_from_pdf(post_jit, Rvec, R)),
                    "reference_energy_score": ref})
    times = []
    for _ in range(NB_REPEATS):
        t0 = time.perf_counter()
        posterior_fn(params_batch).block_until_ready()
        times.append(time.perf_counter() - t0)
    records.append({"data_sample": it, "method": "PGF (jit, warm)",
                    "seconds": float(np.median(times))})

    pd.DataFrame(records).to_csv(OUTPUT_CSV, index=False)

# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                     capture_output=True, text=True).stdout.strip() or platform.processor()
df = pd.DataFrame(records)
df["machine"] = f"{cpu}; {platform.platform()}; jax {jax.__version__} {jax.devices()[0]}"
df["timestamp"] = datetime.now().isoformat(timespec="seconds")
df.to_csv(OUTPUT_CSV, index=False)

pd.set_option("display.width", 200)
print(f"\nMachine: {df['machine'].iloc[0]}")
print(df[["data_sample", "method", "seconds", "num_simulations", "energy_score",
          "reference_energy_score"]].to_string(index=False))
print("\nMedian seconds per method:")
print(df.groupby("method", sort=False)["seconds"].median())
print(f"\nSaved {len(df)} rows to {OUTPUT_CSV}")
