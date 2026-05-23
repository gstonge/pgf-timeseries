"""Compute the PGF vs ABC-SMC posterior comparison on a single synthetic trajectory.

Extracted from figure4_part2.ipynb (cells under '## ABC inference' and
'## PGF inference') so the inference can run outside the notebook. The
comparison is run for both daily-case and weekly-case calibration and the two
posteriors are written to dat/inference_comparison.csv (long format).

For each data type:
  * ABC-SMC -> importance-weighted posterior particles on R.
  * PGF     -> posterior density on R (lognormal t=-10 and normal surrogates),
               evaluated on a fixed beta grid.

Reproducibility: the single synthetic trajectory is the *first* trajectory of
the notebook's data-generation loop -- generated with np.random.default_rng(59)
plus a global np.random.seed(46) (both needed because get_initial_conditions
draws from the global stream). Generating only the first trajectory is
bit-identical to taking daily_cases[0] in the notebook. Run this script clean
(no other np.random consumers before the data-gen block).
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
num_particles = 1000    # ABC-SMC particles
num_generations = 8     # ABC-SMC generations

assert Tcal % 7 == 0, "Tcal must be a whole number of weeks"
Wcal = Tcal // 7        # calibration window (weeks)

start_date = datetime(2024, 9, 28)
end_date = start_date + timedelta(days=Tcal - 1)

DATA_RNG_SEED = 59      # seeds the np.random.Generator
GLOBAL_SEED = 46        # seeds the global np.random stream (initial conditions)

PGF_GRID = jnp.linspace(0.01, 0.075, 500)  # beta grid for the PGF posterior
OUTPUT_CSV = "dat/inference_comparison.csv"

# PGF surrogate configurations: (method label, surrogate name, surrogate_kwargs)
PGF_CONFIGS = [
    ("PGF-lognormal", "lognormal", {"translation": -10}),
    ("PGF-normal", "normal", {}),
]


# --------------------------------------------------------------------------
# Synthetic data -- the first trajectory of the notebook's data-gen loop.
# Generating only this one trajectory is bit-identical to daily_cases[0].
# --------------------------------------------------------------------------
sim_model = load_sim_model()

rng = np.random.default_rng(DATA_RNG_SEED)
np.random.seed(GLOBAL_SEED)

ic = get_initial_conditions(initial_infections)
res = epydemix.simulate(
    epimodel=sim_model,
    start_date=start_date,
    end_date=end_date,
    initial_conditions_dict=ic,
    rng=rng,
)
daily_infections = np.asarray(res.transitions['L_to_I_total'], dtype=int)
daily_cases_sel = np.random.binomial(daily_infections, asc_prob)
weekly_cases_sel = daily_cases_sel.reshape(Wcal, 7).sum(axis=1)


# --------------------------------------------------------------------------
# ABC simulation wrapper (closes over the module-global `rng`, as in the
# notebook). For weekly calibration the daily simulated cases are aggregated
# into 7-day bins so the output matches the observed weekly data.
# --------------------------------------------------------------------------
def make_simulate_wrapper(weekly):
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
        if weekly:
            return {"data": daily.reshape(-1, 7).sum(axis=1)}
        return {"data": daily}
    return simulate_wrapper


# --------------------------------------------------------------------------
# PGF model builder -- one observable per day (daily) or per week (weekly),
# each linking the dummy variable to the reported-case ascertainment transform.
# --------------------------------------------------------------------------
def build_pgf_model(weekly):
    model = load_pgf_model()
    if weekly:
        for w in range(Wcal):
            model.add_observable('new_infectious',
                                 jnp.arange(1 + w * 7, 1 + (w + 1) * 7),
                                 func=lambda y, params: 1 - asc_prob + asc_prob * y)
    else:
        for t in jnp.arange(1, Tcal + 1):
            model.add_observable('new_infectious', [t],
                                 func=lambda y, params: 1 - asc_prob + asc_prob * y)
    return model


# --------------------------------------------------------------------------
# Inference -- ABC-SMC and PGF posteriors for daily and weekly calibration.
# --------------------------------------------------------------------------
logp_beta = epgf.LogGammaLogDensity(variate='log_beta', shape=3, scale=beta / 3)
params_batch = {'log_beta': jnp.log(PGF_GRID)}
Rvec = infectious_period * rho * PGF_GRID
print(f"PGF R grid spans [{float(Rvec.min()):.3f}, {float(Rvec.max()):.3f}] "
      f"(truth R = {R})", flush=True)

records = []
for data_type, observed in (("daily", daily_cases_sel),
                            ("weekly", weekly_cases_sel)):
    print(f"=== {data_type} calibration ===", flush=True)

    # ---- ABC-SMC: importance-weighted posterior particles on R ----
    sampler = ABCSampler(
        simulation_function=make_simulate_wrapper(data_type == "weekly"),
        priors={"beta": stats.gamma(a=3, scale=beta / 3)},
        parameters={
            "epimodel": sim_model,
            "start_date": start_date,
            "end_date": end_date,
        },
        observed_data=observed,
    )
    abc_results = sampler.calibrate(
        strategy="smc", num_particles=num_particles, num_generations=num_generations,
    )
    abc_R = (abc_results.posterior_distributions[num_generations - 1]['beta'].to_numpy()
             * infectious_period * rho)
    abc_w = np.asarray(abc_results.weights[num_generations - 1], dtype=float)
    abc_w = abc_w / abc_w.sum()
    for r, w in zip(abc_R, abc_w):
        records.append({"data_type": data_type, "method": "ABC",
                        "R": float(r), "weight": float(w)})

    # ---- PGF: posterior density on R; lognormal (t=-10) and normal surrogates ----
    model = build_pgf_model(data_type == "weekly")
    for method_name, surrogate, surrogate_kwargs in PGF_CONFIGS:
        loglikelihood = epgf.LogLikelihood(model, variate=observed, surrogate=surrogate,
                                           surrogate_kwargs=surrogate_kwargs)
        logposterior = epgf.LogPosterior(model, loglikelihood, logp_beta)
        lp_batch = jax.vmap(logposterior)(params_batch)
        # 1/beta Jacobian: the Gamma prior is a density in log-beta space, so the
        # log-posterior must be mapped to beta space before normalising on the grid.
        log_post = lp_batch - params_batch['log_beta']
        post = jnp.exp(log_post - log_post.max())
        post = post / post.sum()
        for r, p in zip(np.asarray(Rvec), np.asarray(post)):
            records.append({"data_type": data_type, "method": method_name,
                            "R": float(r), "weight": float(p)})

    # write after each data type so partial results are inspectable
    pd.DataFrame(records).to_csv(OUTPUT_CSV, index=False)

df = pd.DataFrame(records)
print(f"\nSaved {len(df)} rows to {OUTPUT_CSV}")
print(df.groupby(["data_type", "method"])["weight"].sum())
