"""
Compare the distribution of weekly hospital admissions ~10 days in the future,
using the SLIhHR model, between epydemix (Monte Carlo) and epgf (PGF + FFT).

Convention: "weekly hospitalization 10 days in the future" = total new hospital
admissions over the 7-day window ending at day 10 (days 4..10 inclusive, with
day 0 being initial conditions). To shift the window, change WINDOW_END below.
"""

import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

import epydemix
import epgf

from SLIhHR import load_sim_model, load_pgf_model, load_population, get_initial_conditions

sim_model = load_sim_model()
model = load_pgf_model()
beta = load_population().beta

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
WINDOW_END = 49                      # last day in the 7-day window (inclusive)
WINDOW_START = WINDOW_END - 6        # first day in the window (inclusive)
INITIAL_INFECTIONS = 2000             # mean initial infectious count
N_SIMS = 5000                       # number of epydemix Monte Carlo runs
N_FFT = 1024                         # FFT grid size for PGF inversion
START_DATE = datetime(2024, 9, 28)   # arbitrary; only the duration matters

# ---------------------------------------------------------------------------
# 1. Epydemix: empirical distribution from many stochastic simulations
# ---------------------------------------------------------------------------
end_date = START_DATE + timedelta(days=WINDOW_END)
rng = np.random.default_rng(57)

weekly_samples = np.empty(N_SIMS, dtype=np.int64)
for i in range(N_SIMS):
    ic = get_initial_conditions(INITIAL_INFECTIONS)
    res = epydemix.simulate(
        epimodel=sim_model,
        start_date=START_DATE,
        end_date=end_date,
        initial_conditions_dict=ic,
        beta=float(beta),
        rng=rng,
    )
    daily_hosp = np.asarray(res.transitions['h_to_H_total'])
    # daily_hosp[0] t corresponds to index t = 1.
    weekly_samples[i] = int(daily_hosp[WINDOW_START-1:WINDOW_END].sum())
print(WINDOW_START,WINDOW_END)

# ---------------------------------------------------------------------------
# 2. epgf: single observable + FFT inversion of the marginal PGF
# ---------------------------------------------------------------------------
# Reset any pre-existing observables to keep things clean, then add ours.
model.observables = []
model.T = 0
model.add_observable('new_hospitalized', jnp.arange(WINDOW_START, WINDOW_END + 1))
model._rebuild()

num_obs = len(model.observables)
# Override the inferred-param default for n (initial infections) to match the simulator.
infer_params = dict(model.infer_params_defaults)
infer_params['log_n'] = jnp.log(jnp.array(float(INITIAL_INFECTIONS)))

def pgf_fn(y):
    return model.pgf(y, infer_params=infer_params)

def marginal_pmf(pgf_fn, obs_index, num_obs, N):
    roots = jnp.exp(2j * jnp.pi * jnp.arange(N) / N)

    def eval_at_root(root):
        y = jnp.ones(num_obs, dtype=complex)
        y = y.at[obs_index].set(root)
        return pgf_fn(y)

    pgf_vals = jax.vmap(eval_at_root)(roots)
    pmf = jnp.fft.fft(pgf_vals).real / N
    return pmf

pmf = np.asarray(marginal_pmf(pgf_fn, obs_index=0, num_obs=num_obs, N=N_FFT))

# ---------------------------------------------------------------------------
# 3. Compare
# ---------------------------------------------------------------------------
ns = np.arange(N_FFT)
# Clip tiny FFT-roundoff negatives before computing moments, otherwise n^2 * pmf
# amplifies noise in the far tail and the variance can come out negative.
pmf_clipped = np.clip(pmf, 0.0, None)
pmf_clipped = pmf_clipped / pmf_clipped.sum()
mean_pgf = float((ns * pmf_clipped).sum())
var_pgf = float((ns**2 * pmf_clipped).sum() - mean_pgf**2)
mean_sim = float(weekly_samples.mean())
var_sim = float(weekly_samples.var())

print(f"Window: days {WINDOW_START}..{WINDOW_END}  (7-day total of new hospitalizations)")
print(f"PMF normalization (raw FFT sum): {pmf.sum():.6f}")
print(f"epydemix  ({N_SIMS} sims):  mean = {mean_sim:8.2f}   var = {var_sim:10.2f}")
print(f"epgf      (PGF + FFT):    mean = {mean_pgf:8.2f}   var = {var_pgf:10.2f}")

# Trim plotting range to where there is mass.
upper = max(int(np.quantile(weekly_samples, 0.999)) + 5,
            int(np.where(pmf > 1e-5)[0].max()) + 5 if (pmf > 1e-5).any() else 50)

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(weekly_samples, bins=np.arange(0, upper + 1) - 0.5,
        density=True, alpha=0.5, color='C1', label=f'epydemix ({N_SIMS} sims)')
ax.bar(ns[:upper], pmf[:upper], width=1.0,
       color='none', edgecolor='C0', linewidth=1.2,
       label='epgf (PGF + FFT)')
ax.set_xlim(-0.5, upper)
ax.set_xlabel(f'Weekly new hospitalizations (days {WINDOW_START}-{WINDOW_END})')
ax.set_ylabel('Probability')
ax.set_title('Distribution of weekly hospital admissions, 10-day forecast')
ax.legend(frameon=False)
fig.tight_layout()
# fig.savefig('compare_hosp_distribution.png', dpi=150)
plt.show()
