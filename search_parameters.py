import itertools
import os
import pandas as pd
from datetime import datetime
from agent import create_agents
from data_treatment import multiple_to_single_state
from environment import Environment
from experiment import experiment
from metrics import reward_per_day, average_trend_states, accuracy_per_day, cumulative_average_accuracy, \
    cumulative_average_reward, general_average, cumulative_sum_reward, daily_user_interaction
from parameters import SECS_TO_REC, ACTION_SELECTORS, ALGORITHMS, EXPERIENCE_TYPES, UPDATE_MODE, N, LEARNING_RATE, \
    DISCOUNT, STATE_TYPES
from joblib import Parallel, delayed
from tqdm import tqdm

def parameters_searcher(data, sensors_list, rooms_actuators_dict, dataset_name, experiment_path):
    start_time = datetime.now()
    actuators_list = [actuator for key in rooms_actuators_dict for actuator in rooms_actuators_dict[key]]
    device_list = actuators_list + sensors_list

    params_combinations = []
    for algorithm in ALGORITHMS:
        if algorithm == 'DQN':
            params = {
                'algorithm': [algorithm],
                'state_type': STATE_TYPES,
                'experience_type': EXPERIENCE_TYPES,
                'update_mode': UPDATE_MODE,
                'action_selector_name': ACTION_SELECTORS,
                'seed': [0],
                'lr': LEARNING_RATE,
                'discount': DISCOUNT
            }
        elif algorithm == 'Differential Semi-gradient n-step SARSA':
            params = {
                'algorithm': [algorithm],
                'state_type': STATE_TYPES,
                'n': N,
                'action_selector_name': ACTION_SELECTORS,
                'seed': [0],
                'lr': LEARNING_RATE
            }
        params_combinations += [dict(zip(params, params_combination))
                               for params_combination in list(itertools.product(*params.values()))]
    total_experiments = len(params_combinations)

    print('\n')
    print('=' * 150)
    print(f'Experiments to be performed = {total_experiments}')
    print('=' * 150)

    list(Parallel(n_jobs=-1)(delayed(run_experiment)(
        historic=data.copy(), device_list=device_list, rooms_actuators_dict=rooms_actuators_dict,
        params=param_combination, experiment_path=experiment_path, dataset_name=dataset_name
    ) for param_combination in tqdm(params_combinations)))

    end_time = datetime.now()
    print(f'\nTime to run all experiments: {(end_time-start_time).total_seconds()} seconds')

def run_experiment(historic, device_list, rooms_actuators_dict, params, experiment_path, dataset_name):
    start_time = datetime.now()
    actuators_list = [actuator for key in rooms_actuators_dict for actuator in rooms_actuators_dict[key]]
    algorithm = params.pop('algorithm')
    state_type = params.pop('state_type')
    if state_type == 'single':
        historic = multiple_to_single_state(data=historic.copy(), device_list=device_list)

    env = Environment()
    agents = create_agents(alg_name=algorithm, state_size=historic.drop('timestamp', axis=1).shape[1],
                           actuators_list=actuators_list, **params)

    (daily_accuracy, rewards, user_interaction_reduction) = experiment(historic, env, agents, device_list, SECS_TO_REC)

    # Create dirs and files
    path = 'results'
    if path not in os.listdir():
        os.mkdir(path)

    principal_path = path + '/' + experiment_path
    if experiment_path not in os.listdir(path):
        os.mkdir(principal_path)

    if dataset_name not in os.listdir(principal_path):
        os.mkdir('/'.join([principal_path, dataset_name]))
    principal_path = '/'.join([principal_path, dataset_name])

    if state_type not in os.listdir(principal_path):
        os.mkdir('/'.join([principal_path, state_type]))
    principal_path = '/'.join([principal_path, state_type])

    # if 'experiment_general_results' not in os.listdir(principal_path):
    #     os.mkdir(principal_path + '/experiment_general_results')

    if algorithm not in os.listdir(principal_path):
        os.mkdir(principal_path + f'/{algorithm}')

    i = len(os.listdir(principal_path + f'/{algorithm}')) + 1

    sub_dir_name = 'parameter_combination_' + str(i)
    run_path = '/'.join([principal_path, algorithm, sub_dir_name])
    if sub_dir_name not in os.listdir(principal_path):
        os.mkdir(run_path)

    if 'result_data' not in os.listdir(run_path):
        os.mkdir(run_path + '/result_data')

    if 'graphs' not in os.listdir(run_path):
        os.mkdir(run_path + '/graphs')

    # Graphs and Metrics
    # print(rewards)
    # print(rooms_actuators_dict)
    fig1, result_df1 = reward_per_day(rewards, rooms_actuators_dict, 'sum')
    fig1.savefig(f'{run_path}/graphs/reward_sum_per_day.png')
    result_df1.to_csv(f'{run_path}/result_data/reward_sum_per_day.csv', index=0)

    fig2, result_df2 = reward_per_day(rewards, rooms_actuators_dict, 'mean')
    fig2.savefig(f'{run_path}/graphs/reward_mean_per_day.png')
    result_df2.to_csv(f'{run_path}/result_data/reward_mean_per_day.csv', index=0)

    # fig3, real_data, rec_data = average_trend_states(real_states, recommended_states, rooms_actuators_dict, 30)
    # fig3.savefig(f'{run_path}/graphs/average_trend_states.png')
    # real_data.to_csv(f'{run_path}/result_data/real_data.csv', index=0)
    # rec_data.to_csv(f'{run_path}/result_data/rec_data.csv', index=0)
    #
    fig4, result_df3 = accuracy_per_day(daily_accuracy, rooms_actuators_dict)
    fig4.savefig(f'{run_path}/graphs/accuracy_per_day.png')
    result_df3.to_csv(f'{run_path}/result_data/accuracy_per_day.csv', index=0)
    #
    # fig5, result_df4 = cumulative_average_accuracy(real_states, recommended_states, rooms_actuators_dict, routine_change_day)
    # fig5.savefig(f'{run_path}/graphs/cumulative_average_accuracy.png')
    #
    # fig6, result_df5 = cumulative_average_reward(rewards, rooms_actuators_dict)
    # fig6.savefig(f'{run_path}/graphs/cumulative_average_reward.png')
    #
    # fig7, result_df6 = cumulative_sum_reward(rewards, rooms_actuators_dict)
    # fig7.savefig(f'{run_path}/graphs/cumulative_sum_reward.png')
    #
    user_interaction_reduction.to_csv(f'{run_path}/result_data/user_interaction_reduction.csv', index=0)
    # fig8 = daily_user_interaction(user_interaction_reduction, rooms_actuators_dict)
    #
    #
    # fig8.savefig(f'{run_path}/graphs/daily_user_interactions.png')

    # Parameters
    info = {'algorithm': algorithm,
            'state_type': state_type,
            'params': params,
            'status': 'OK!',
            'runtime': str((datetime.now() - start_time).total_seconds()) + ' seconds'}
    f = open(run_path + '/info.txt', 'w')
    f.write(str(info))
    f.close()
    # print(f'|{algorithm}|{state_type}| Experiment {i} succesfully!')
    # print(info)
    # print('-' * 150)