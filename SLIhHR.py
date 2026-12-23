import epgf
import jax.numpy as jnp
import numpy as np
import epydemix
from epydemix.calibration import ABCSampler
import pandas as pd
from types import SimpleNamespace


# conversion between probability and rates for epydemix
def convert_to_rate(p, dt=1):
    return -jnp.log(1 - p) / dt


def convert_to_rate_fork(p1, p2, dt=1):
    # move to next stage with prob p1, then choose first option with prob p2
    rate1 = -p2 * jnp.log(1 - p1) / dt
    rate2 = rate1 * (1 / p2 - 1)
    return rate1, rate2


# fixed and inferred parameters default values (state-independent)
latent_period = 1.5
infectious_period = 1.5
home_period = np.array([1.26, 1.21, 1.91, 2.03, 1.5])
hosp_period = 5.  # could be age-dependent but does not impact hospital admissions

gamma = 1 / latent_period   # L to I
mu = 1 / infectious_period  # I to home
delta = 1 / home_period     # home to hosp (pre-hospitalized)
xi = 1 / hosp_period        # hosp to rec

p_a = 0.45
red_a = 0.5  # reduction of infection for asymptomatic
p_h = np.array([0.007, 0.0027, 0.0056, 0.0110, 0.0909])

# Asymptomatics transmit at a reduced rate, so the mean number of secondary
# infections is rescaled by this factor relative to the SLIR model. It relates
# the reproduction number to the contact matrix: R = asym_factor * rho * beta / mu.
asym_factor = 1 - p_a * (1 - red_a)

R = 1.3  # default value (state-independent target reproduction number)

# Default seeding intensity for the "initial infections" prior: per-state mean
# initial infections is INITIAL_INFECTIONS_FRACTION * total state population.
# Calibrated so California (pop ~3.9e7) gets ~2000, the historical default.
INITIAL_INFECTIONS_FRACTION = 5e-5

# ---------------
# convert to rates for epydemix
# ---------------
L_to_Ia, L_to_Is = convert_to_rate_fork(gamma, p_a)
Is_to_h, Is_to_R = convert_to_rate_fork(mu, p_h)
Ia_to_R = convert_to_rate(mu)
h_to_H = convert_to_rate(delta)
H_to_R = convert_to_rate(xi)


def _epydemix_name(state: str) -> str:
    """Map a FluSight-style location name to the epydemix population key."""
    return f"United_States__{state.replace(' ', '_')}"


def load_population(state: str = "California"):
    """Load population + contact matrix for a US state.

    Returns a SimpleNamespace with: population, C_sym, Nk, pk, n_groups, rho, beta.

    epydemix reads C[i,j] as the contacts of a susceptible i with group j, whereas
    epgf reads it as the contacts an infectious i makes with group j. The two agree
    only if contacts are reciprocal, C[i,j] * Nk[i] = C[j,i] * Nk[j]. The matrix
    loaded by epydemix is not, so it is symmetrized here and both models use C_sym.
    """
    population = epydemix.population.load_epydemix_population(
        _epydemix_name(state), layers=['all']
    )

    C = np.asarray(population.contact_matrices['all'], dtype=np.float64)
    Nk = np.asarray(population.Nk, dtype=np.float64)

    # symmetrize total contacts, then re-divide by group size
    A = C * Nk[:, None]            # A[i,j] = total i→j contacts per day
    A_sym = 0.5 * (A + A.T)
    C_sym = A_sym / Nk[:, None]

    population.add_contact_matrix(C_sym, layer_name='all')

    rho = float(np.abs(np.linalg.eigvals(C_sym)).max())  # LEV of symmetrized matrix
    pk = Nk / Nk.sum()
    n_groups = population.num_groups
    beta = R * mu / (asym_factor * rho)
    initial_infections = INITIAL_INFECTIONS_FRACTION * float(Nk.sum())

    return SimpleNamespace(
        population=population,
        C_sym=C_sym,
        Nk=Nk,
        pk=pk,
        n_groups=n_groups,
        rho=rho,
        beta=beta,
        initial_infections=initial_infections,
    )


def get_initial_conditions(mean_num_infections, state: str = "California"):
    """Stochastic initial conditions for the epydemix simulator."""
    p = load_population(state)
    initial_conditions_dict = {
        "S": p.population.Nk.copy(),
        "L": np.zeros(p.n_groups),
        "Ia": np.zeros(p.n_groups),
        "Is": np.zeros(p.n_groups),
        "h": np.zeros(p.n_groups),
        "H": np.zeros(p.n_groups),
        "R": np.zeros(p.n_groups),
    }

    num_infections = np.random.poisson(mean_num_infections)
    num_infectious = np.random.binomial(num_infections, 0.5)
    num_latent = num_infections - num_infectious
    L = np.random.multinomial(num_latent, p.pk)
    I = np.random.multinomial(num_infectious, p.pk)
    Ia = np.random.binomial(I, p_a)

    initial_conditions_dict["L"] = L
    initial_conditions_dict["Ia"] = Ia
    initial_conditions_dict["Is"] = I - Ia
    initial_conditions_dict["S"] -= I + L
    return initial_conditions_dict


# ===============
# Epydemix model
# ===============
def load_sim_model(state: str = "California"):
    p = load_population(state)
    sim_model = epydemix.EpiModel(
        name='SLIhHR Model',
        compartments=['S', 'L', 'Ia', 'Is', 'h', 'H', 'R'],
        parameters={
            "beta": float(p.beta),
            "L_to_Ia": float(L_to_Ia),
            "L_to_Is": float(L_to_Is),
            "Is_to_h": np.array([Is_to_h]),
            "Is_to_R": np.array([Is_to_R]),
            "Ia_to_R": float(Ia_to_R),
            "h_to_H": np.array([h_to_H]),
            "H_to_R": float(H_to_R),
            "red_a": red_a,
        },
    )
    sim_model.set_population(p.population)

    sim_model.add_transition(source='L', target='Ia', params="L_to_Ia", kind='spontaneous')
    sim_model.add_transition(source='L', target='Is', params="L_to_Is", kind='spontaneous')
    sim_model.add_transition(source='Is', target='h', params="Is_to_h", kind='spontaneous')
    sim_model.add_transition(source='Is', target='R', params="Is_to_R", kind='spontaneous')
    sim_model.add_transition(source='Ia', target='R', params="Ia_to_R", kind='spontaneous')
    sim_model.add_transition(source='h', target='H', params="h_to_H", kind='spontaneous')
    sim_model.add_transition(source='H', target='R', params="H_to_R", kind='spontaneous')
    sim_model.add_transition(source='S', target='L', params=("beta", "Is"), kind='mediated')
    sim_model.add_transition(source='S', target='L', params=("beta*red_a", "Ia"), kind='mediated')

    return sim_model


# ======================
# PGF model
# ======================
def load_pgf_model(state: str = "California"):
    p = load_population(state)
    pk = p.pk  # captured by the @initial_condition closure below

    model = epgf.EpiModel(
        states=['latent', 'infectious_a', 'infectious_s', 'home', 'hospitalized', 'recovered'],
        num_categories=p.n_groups,
    )
    model.add_param('red_a', red_a, param_type='fixed')
    model.add_param('contact_matrix', jnp.array(p.C_sym), param_type='fixed')

    model.add_param('beta', p.beta, param_type='infer', transform='log')
    model.add_param('n', p.initial_infections, param_type='infer', transform='log')

    @model.virtual_param()
    def beta_a(params):
        return params['beta'] * params['red_a']

    @model.transition()
    def progression_latent(x, params):
        x['latent'] = (1 - gamma) * x['latent'] + gamma * (
            p_a * x['infectious_a'] * x['new_infectious_a']
            + (1 - p_a) * x['infectious_s'] * x['new_infectious_s']
        )

    @model.transition()
    def progress_infectious_asymptomatic(x, params):
        x['infectious_a'] = (1 - mu) * x['infectious_a'] + mu * x['recovered'] * x['new_recovered']

    @model.transition()
    def progress_infectious_symptomatic(x, params):
        x['infectious_s'] = (1 - mu) * x['infectious_s'] + mu * (
            (1 - p_h) * x['recovered'] * x['new_recovered']
            + p_h * x['home'] * x['new_home']
        )

    @model.transition()
    def progress_home(x, params):
        x['home'] = (1 - delta) * x['home'] + delta * x['hospitalized'] * x['new_hospitalized']

    @model.transition()
    def progress_hospitalized(x, params):
        x['hospitalized'] = (1 - xi) * x['hospitalized'] + xi * x['recovered'] * x['new_recovered']

    model.add_contagion(source='infectious_s', target='latent',
                        transmission_prob='beta', contact_matrix='contact_matrix')
    model.add_contagion(source='infectious_a', target='latent',
                        transmission_prob='beta_a', contact_matrix='contact_matrix')

    @model.initial_condition()
    def init(x, params):
        return jnp.exp(params['n'] * (
            0.5 * jnp.sum(pk * x['latent'])
            + 0.5 * (
                p_a * jnp.sum(pk * x['infectious_a'])
                + (1 - p_a) * jnp.sum(pk * x['infectious_s'])
            )
            - 1
        ))

    return model
