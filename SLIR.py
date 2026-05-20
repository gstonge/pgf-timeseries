import epgf
import jax.numpy as jnp
import numpy as np
import epydemix
from epydemix.calibration import ABCSampler
import pandas as pd

# Define population (California age structure)
population = epydemix.population.load_epydemix_population("United_States__California",layers=['all'])

C = np.asarray(population.contact_matrices['all'], dtype=np.float64)
Nk = np.asarray(population.Nk, dtype=np.float64)

# symmetrize total contacts, then re-divide by group size
A = C * Nk[:, None]          # A[i,j] = total i→j contacts per day
A_sym  = 0.5 * (A + A.T)
C_sym  = A_sym / Nk[:, None]

population.add_contact_matrix(C_sym, layer_name='all')

rho = float(np.abs(np.linalg.eigvals(C_sym)).max())  # LEV of symmetrized matrix

n_groups = population.num_groups
pk = np.array(population.Nk).astype(np.float64)
pk /= np.sum(pk)


# conversion between probability and rates for epydemix
def convert_to_rate(p,dt=1):
    return -jnp.log(1-p)/dt


# fixed and inferred parameters default values
latent_period = 2.
infectious_period = 3.


gamma = 1/latent_period #L to I
mu = 1/infectious_period #I to home


R = 1.5 #default value
beta = R*mu/rho

initial_infections = 100 #default value
GT = pd.DataFrame({'n':[initial_infections],'R':[rho*beta/mu]}) #ground truth if useful

#---------------
#convert to rates for epydemix
#---------------
L_to_I = convert_to_rate(gamma)
I_to_R = convert_to_rate(mu)


#===============
# Epydemix model
#===============

# Create custom initial conditions with Poisson mean
def get_initial_conditions(mean_num_infections):
    initial_conditions_dict = {
        "S": population.Nk.copy(),  # Start with full population
        "L": np.zeros(n_groups),
        "I": np.zeros(n_groups),
        "R": np.zeros(n_groups)
    }

    num_infections = np.random.poisson(mean_num_infections)
    inf = np.random.multinomial(num_infections,pk) #temp
    L = np.random.binomial(inf,0.5) #half latent
    I = inf - L

    initial_conditions_dict["I"] = I
    initial_conditions_dict["L"] = L
    initial_conditions_dict["S"] -= I + L
    return initial_conditions_dict

def load_sim_model():
    sim_model = epydemix.EpiModel(
        name='SLIhHR Model',
        compartments=['S', 'L', 'I', 'R'],  # Susceptible, Latent, Infected, Recovered
        parameters={
            "beta": float(beta),
            "L_to_I": float(L_to_I),
            "I_to_R": float(I_to_R),
        }
    )
    sim_model.set_population(population)

    # Defining the transitions
    sim_model.add_transition(source='L', target='I', params="L_to_I", kind='spontaneous')
    sim_model.add_transition(source='I', target='R', params="I_to_R", kind='spontaneous')
    sim_model.add_transition(source='S', target='L', params=("beta", "I"), kind='mediated')
    return sim_model



#======================
# PGF model
#======================

def load_pgf_model():
    model = epgf.EpiModel(states=['latent', 'infectious', 'recovered'],num_categories=n_groups)
    model.add_param('contact_matrix', jnp.array(C_sym), param_type='fixed')
    model.add_param('beta', beta, param_type='infer', transform='log')
    model.add_param('n', initial_infections, param_type='fixed')


    # Add transition
    @model.transition()
    def progression_latent(x,params):
        x['latent'] = (1-gamma)*x['latent'] + gamma*x['infectious']*x['new_infectious']
    @model.transition()
    def progress_infectious(x,params):
        x['infectious'] = (1-mu)*x['infectious'] + mu*x['recovered']*x['new_recovered']

    # Add contagion
    model.add_contagion(source='infectious', target='latent',transmission_prob='beta',contact_matrix='contact_matrix')

    # Specify initial condition
    @model.initial_condition()
    def init(x, params):
        return jnp.exp(params['n']*(0.5*jnp.sum(pk*x['infectious']) + 0.5*jnp.sum(pk*x['latent']) -1))
    return model
