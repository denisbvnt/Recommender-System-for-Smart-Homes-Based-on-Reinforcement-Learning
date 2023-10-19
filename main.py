import os

from experiment import experiment
from parameters import INTERVAL_TIME_MINUTES, SINCOS, DECAY_EVERY, EPSILON_DECAY, EPSILON_INIT, EPSILON_MIN, \
    SECS_TO_REC
from action_select import EpsilonGreedySelector, SoftmaxSelector
from agent import DQNAgent
from environment import Environment
import pandas as pd

from data_treatment import DataTreatment

sensor_types = pd.read_csv('../SSEDG/dados/dados-12-10-2023_23-27-21.csv')
actuators_list = sensor_types[sensor_types['sensorType'] == 'atuador']['device'].unique().tolist()
sensors_list = sensor_types[sensor_types['sensorType'] == 'sensor']['device'].unique().tolist()
del sensor_types

historic = pd.read_csv('../SSEDG/dados/dados-12-10-2023_23-27-21-transformed.csv', parse_dates=['timestamp'])
historic = DataTreatment.create_dt_variables(data=historic, dt_column='timestamp', drop=False,
                                             timestep_minutes=INTERVAL_TIME_MINUTES)

if SINCOS:
    historic = DataTreatment.sincos_transformation(historic,
                                                   ['week_day', f'time_{INTERVAL_TIME_MINUTES}m', 'day_shift'],
                                                   drop=True)

# Auxiliar variables
actuators_action_space = {actuator: historic[actuator].unique().tolist()
                          for actuator in historic[actuators_list].columns}


env = Environment()

state_size = historic.drop('timestamp', axis=1).shape[1]
agents = {
    actuator: DQNAgent(
        state_size=state_size, action_size=len(action_space), seed=0,
        action_selector=EpsilonGreedySelector(action_size=len(action_space), decay_every=DECAY_EVERY,
                                              epsilon_init=EPSILON_INIT, epsilon_decay=EPSILON_DECAY,
                                              epsilon_min=EPSILON_MIN)
    )
    for actuator, action_space in actuators_action_space.items()
}

# Run Experiment
agents_selections, rewards = experiment(historic, env, agents, SECS_TO_REC)

df_to_csv = pd.DataFrame()
df_to_csv['actions'] = agents_selections
df_to_csv['rewards'] = rewards

if 'result' not in os.listdir():
    os.mkdir('result')

df_to_csv.to_csv('result/result.csv')