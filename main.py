import os

from experiment import experiment
from metrics import reward_per_day, average_trend_states, accuracy_per_day, cumulative_average_reward, \
                     cumulative_average_accuracy
from parameters import INTERVAL_TIME_MINUTES, SINCOS, SECS_TO_REC, ACTION_SELECTOR
from action_select import get_action_selector
from agent import DQNAgent
from environment import Environment
import pandas as pd
from datetime import datetime
from data_treatment import DataTreatment

# Data load and treatment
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
agents = {
    actuator: DQNAgent(
        state_size=historic.drop('timestamp', axis=1).shape[1], action_size=len(action_space), seed=0,
        action_selector=get_action_selector(ACTION_SELECTOR, len(action_space))
    )
    for actuator, action_space in actuators_action_space.items()
}

# Run Experiment
recommended_states, real_states, rewards = experiment(historic, env, agents, SECS_TO_REC)

# Create dirs and files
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


# Graphs and Metrics
fig1, result_df1 = reward_per_day(rewards, rooms_actuators_dict, mode='sum')
fig1.savefig(f'{path}/graphs/reward_sum_per_day.png')
result_df1.to_csv(f'{path}/result_data/reward_sum_per_day.csv', index=0)

fig2, result_df2 = reward_per_day(rewards, rooms_actuators_dict, mode='mean')
fig2.savefig(f'{path}/graphs/reward_mean_per_day.png')
result_df2.to_csv(f'{path}/result_data/reward_mean_per_day.csv', index=0)

fig3 = average_trend_states(real_states, recommended_states, rooms_actuators_dict, 30)
fig3.savefig(f'{path}/graphs/average_trend_states.png')

fig4, result_df3 = accuracy_per_day(real_states, recommended_states, rooms_actuators_dict)
fig4.savefig(f'{path}/graphs/accuracy_per_day.png')
result_df3.to_csv(f'{path}/result_data/accuracy_per_day.csv', index=0)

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
