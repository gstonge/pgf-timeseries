import epgf
import jax.numpy as jnp
import numpy as np
import epydemix
from epydemix.calibration import ABCSampler
import pandas as pd
from datetime import datetime,timedelta

# Define population (California age structure)
population = epydemix.population.load_epydemix_population("United_States_California",layers=['all'])
rho = np.amax(np.linalg.eigvals(population.contact_matrices['all'])) #LEV contact matrix


# conversion between probability and rates for epydemix
def convert_to_rate(p,dt=1):
    return -jnp.log(1-p)/dt

def convert_to_rate_fork(p1,p2,dt=1):
    #move to next stage with prob p1, then choose first option with prob p2
    rate1 = -p2*jnp.log(1-p1)/dt
    rate2 = rate1*(1/p2-1)
    return rate1,rate2


# fixed and inferred parameters default values
latent_period = 1.5
infectious_period = 1.5
home_period = np.array([1.26,1.21,1.91,2.03,1.5])
hosp_period = 5. #could be age-dependent but do not have impact on hospital admissions

gamma = 1/latent_period #L to I
mu = 1/infectious_period #I to home
delta = 1/home_period #home to hosp
xi = 1/hosp_period #hosp to rec

p_a = 0.45
red_a = 0.5 #reduction of infection for asymptomatic
p_h = np.array([0.007,0.0027,0.0056,0.0110,0.0909])

R = 1.5 #default value
beta0 = R*mu/rho

initial_infections = 2000 #default value
GT = pd.DataFrame({'n':[initial_infections],'R':[rho*beta0/mu]})

# Seasonality factor
s_max = 1
s_min = 0.5 # default
t_max = (datetime(2025,1,15) - datetime(2024,9,30)).days #day where seasonal factor is max t = 0 on sept. 30

#---------------
#convert to rates for epydemix
#---------------
L_to_Ia,L_to_Is = convert_to_rate_fork(gamma,p_a)
Is_to_h,Is_to_R = convert_to_rate_fork(mu,p_h)
Ia_to_R = convert_to_rate(mu)
h_to_H = convert_to_rate(delta)
H_to_R = convert_to_rate(xi)


#===============
# Epydemix model
#===============
sim_model = epydemix.EpiModel(
    name='SLIhHR Model',
    compartments=['S', 'L', 'Ia', 'Is', 'h', 'H', 'R'],  # Susceptible, Infected, Recovered
    parameters={
        "beta0": float(beta0),   # Will be overwritten by calibration
        "L_to_Ia": float(L_to_Ia),
        "L_to_Is": float(L_to_Is),
        "Is_to_h": np.array([Is_to_h]),
        "Is_to_R": np.array([Is_to_R]),
        "Ia_to_R": float(Ia_to_R),
        "h_to_H":np.array([h_to_H]),
        "H_to_R": float(H_to_R),
        "red_a": red_a
    }
)
sim_model.set_population(population)

# Defining the transitions
sim_model.add_transition(source='L', target='Ia', params="L_to_Ia", kind='spontaneous')
sim_model.add_transition(source='L', target='Is', params="L_to_Is", kind='spontaneous')
sim_model.add_transition(source='Is', target='h', params="Is_to_h", kind='spontaneous')
sim_model.add_transition(source='Is', target='R', params="Is_to_R", kind='spontaneous')
sim_model.add_transition(source='Ia', target='R', params="Ia_to_R", kind='spontaneous')
sim_model.add_transition(source='h', target='H', params="h_to_H", kind='spontaneous')
sim_model.add_transition(source='H', target='R', params="H_to_R", kind='spontaneous')
sim_model.add_transition(source='S', target='L', params=("beta0", "Is"), kind='mediated')
sim_model.add_transition(source='S', target='L', params=("beta0*red_a", "Ia"), kind='mediated')

# Create custom initial conditions with Poisson mean
n_groups = sim_model.population.num_groups
pk = np.array(sim_model.population.Nk).astype(np.float64)
pk /= np.sum(pk)

def get_initial_conditions(mean_num_infections):
    initial_conditions_dict = {
        "S": sim_model.population.Nk.copy(),  # Start with full population
        "L": np.zeros(n_groups),
        "Ia": np.zeros(n_groups),
        "Is": np.zeros(n_groups),
        "h": np.zeros(n_groups),
        "H": np.zeros(n_groups),
        "R": np.zeros(n_groups)
    }

    num_infections = np.random.poisson(mean_num_infections)
    I = np.random.multinomial(num_infections,pk)
    Ia = np.random.binomial(I,p_a)

    initial_conditions_dict["Ia"] = Ia
    initial_conditions_dict["Is"] = I-Ia
    initial_conditions_dict["S"] -= I
    return initial_conditions_dict


#======================
# PGF model
#======================
model = epgf.EpiModel(states=['latent', 'infectious_a', 'infectious_s', 'home', 'hospitalized','recovered'],num_categories=n_groups)
model.add_param('red_a', red_a, param_type='fixed')
model.add_param('contact_matrix', jnp.array(population.contact_matrices['all']), param_type='fixed')
model.add_param('beta0', beta0, param_type='infer', transform='log') #scaling factor
model.add_param('s_min', s_min, param_type='infer', transform='logit')
model.add_param('s_max', s_max, param_type='fixed')
model.add_param('t_max', t_max, param_type='fixed')
model.add_param('t', jnp.arange(180), time_varying=True, param_type='fixed') #time
model.add_param('n', initial_infections, param_type='infer', transform='log') #mean initial infections (here latent + infectious)

@model.virtual_param(time_varying=True)
def seasonality(params):
    s_min = params['s_min']
    s_max = params['s_max']
    t_max = params['t_max']
    t = params['t']
    return 0.5 * ((1 - s_min/s_max) * jnp.cos(2*jnp.pi/365 * (t - t_max)) + 1 + s_min/s_max)
    # return 0.5 * ((1 - 0.99/s_max) * jnp.cos(2*jnp.pi/365 * (t - t_max)) + 1 + 0.99/s_max)


@model.virtual_param(time_varying=True)
def beta(params):
    return params['beta0']*params['seasonality']

@model.virtual_param(time_varying=True)
def beta_a(params):
    return params['beta']*params['red_a']

# Add transition
@model.transition()
def progression_latent(x,params):
    x['latent'] = (1-gamma)*x['latent'] + gamma*(p_a*x['infectious_a']*x['new_infectious_a']+(1-p_a)*x['infectious_s']*x['new_infectious_s'])
@model.transition()
def progress_infectious_asymptomatic(x,params):
    x['infectious_a'] = (1-mu)*x['infectious_a'] + mu*x['recovered']*x['new_recovered']
@model.transition()
def progress_infectious_symptomatic(x,params):
    x['infectious_s'] = (1-mu)*x['infectious_s'] + mu*((1-p_h)*x['recovered']*x['new_recovered']+p_h*x['home']*x['new_home'])
@model.transition()
def progress_home(x,params):
    x['home'] = (1-delta)*x['home'] + delta*x['hospitalized']*x['new_hospitalized']
@model.transition()
def progress_hospitalized(x,params):
    x['hospitalized'] = (1-xi)*x['hospitalized'] + xi*x['recovered']*x['new_recovered']

# Add contagion
model.add_contagion(source='infectious_s', target='latent',transmission_prob='beta',contact_matrix='contact_matrix')
model.add_contagion(source='infectious_a', target='latent',transmission_prob='beta_a',contact_matrix='contact_matrix')

# Specify initial condition
@model.initial_condition()
def init(x, params):
    return jnp.exp(params['n']*(p_a*jnp.sum(pk*x['infectious_a']) + (1-p_a)*jnp.sum(pk*x['infectious_s']) -1 ))
