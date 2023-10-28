import os

from experiment import experiment
from metrics import reward_per_day, average_trend_states, accuracy_per_day, cumulative_average_reward, \
                     cumulative_average_accuracy
from parameters import INTERVAL_TIME_MINUTES, SINCOS, DECAY_EVERY, EPSILON_DECAY, EPSILON_INIT, EPSILON_MIN, \
    SECS_TO_REC
from action_select import EpsilonGreedySelector, SoftmaxSelector
from agent import DQNAgent
from environment import Environment
import pandas as pd
from datetime import datetime
from data_treatment import DataTreatment

sensor_types = pd.read_csv('../SSEDG/dados/dados-12-10-2023_23-27-21.csv')
actuators_list = sensor_types[sensor_types['sensorType'] == 'atuador']['device'].unique().tolist()
sensors_list = sensor_types[sensor_types['sensorType'] == 'sensor']['device'].unique().tolist()
rooms_actuators_dict = sensor_types.query("sensorType == 'atuador'")[['device', 'space']].drop_duplicates().groupby('space').agg(list)\
    .T.to_dict('records')[0]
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
recommended_states, real_states, rewards = experiment(historic, env, agents, SECS_TO_REC)

path = 'results'
if path not in os.listdir():
    os.mkdir(path)

now = str(datetime.now())
if now not in os.listdir(path):
    path = path + '/' + now
    os.mkdir(path)

if 'result_data' not in os.listdir(path):
    os.mkdir(path + '/result_data')

if 'graphs' not in os.listdir(path):
    os.mkdir(path + '/graphs')

recommended_states.to_csv(f'{path}/result_data/recommended_states.csv', index=0)
real_states.to_csv(f'{path}/result_data/real_states.csv', index=0)
rewards.to_csv(f'{path}/result_data/rewards.csv', index=0)

# Graphs
fig1 = reward_per_day(rewards, rooms_actuators_dict, mode='sum')
fig1.savefig(f'{path}/graphs/reward_sum_per_day.png')
fig2 = reward_per_day(rewards, rooms_actuators_dict, mode='mean')
fig2.savefig(f'{path}/graphs/reward_mean_per_day.png')
fig3 = average_trend_states(real_states, recommended_states, rooms_actuators_dict, 30)
fig3.savefig(f'{path}/graphs/average_trend_states.png')
fig4 = accuracy_per_day(real_states, recommended_states, rooms_actuators_dict)
fig4.savefig(f'{path}/graphs/accuracy_per_day.png')
fig5 = cumulative_average_accuracy(real_states, recommended_states, rooms_actuators_dict)
fig5.savefig(f'{path}/graphs/cumulative_average_accuracy.png')
fig6 = cumulative_average_reward(rewards, rooms_actuators_dict)
fig6.savefig(f'{path}/graphs/cumulative_average_reward.png')

# Parameters
f = open('parameters.py', 'r')
param_text = f.read()
f.close()
f = open(path + '/parameters.txt', 'w')
f.write(param_text)
f.close()
