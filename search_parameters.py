import itertools
import os
import pandas as pd
from datetime import datetime
from agent import create_agents
from data_treatment import multiple_to_single_state
from environment import Environment
from experiment import experiment
from metrics import reward_per_day, average_trend_states, accuracy_per_day, cumulative_average_accuracy, \
    cumulative_average_reward, general_average, cumulative_sum_reward, dayli_user_interaction
from parameters import SECS_TO_REC, ACTION_SELECTORS, ALGORITHMS, EXPERIENCE_TYPES, UPDATE_MODE, N, LEARNING_RATE, \
    DISCOUNT


def parameters_searcher(data, state_type, actuators_list, sensors_list, rooms_actuators_dict, dataset_name, experiment_path):
    general_accuracy_dict = {}
    general_sum_reward_dict = {}
    general_mean_reward_dict = {}
    general_user_interaction_mean_per_day_dict = {}
    general_user_interaction_mean_per_actuator_dict = {}
    general_user_interaction_sum_per_day_dict = {}
    general_user_interaction_sum_per_actuator_dict = {}
    experiment_info_list = []
    general_cumulative_mean_reward_dict = {}
    general_cumulative_accuracy_dict = {}
    general_cumulative_reward_dict = {}

    device_list = actuators_list + sensors_list

    if state_type == 'single':
        historic = multiple_to_single_state(data=data.copy(), device_list=device_list)
    else:
        historic = data.copy()

    for algorithm in ALGORITHMS:
        if algorithm == 'DQN':
            params = {
                'experience_type': EXPERIENCE_TYPES,
                'update_mode': UPDATE_MODE,
                'action_selector_name': ACTION_SELECTORS,
                'seed': [0],
                'lr': LEARNING_RATE,
                'discount': DISCOUNT
            }
        elif algorithm == 'Differential Semi-gradient n-step SARSA':
            params = {
                'n': N,
                'action_selector_name': ACTION_SELECTORS,
                'seed': [0],
                'lr': LEARNING_RATE
            }
        params_combinations = list(itertools.product(*params.values()))
        total_experiments = len(params_combinations)
        i = 0
        for param_combination in params_combinations:
            current_params = {key: value for key, value in zip(params.keys(), param_combination)}
            start_time_run = datetime.now()
            print('=' * 150)
            print(f'({dataset_name}|{state_type}|{algorithm}) Experiment {i+1}/{total_experiments}')
            print('-' * 150)
            i += 1
            info = str(f'{algorithm}:\n{current_params}')
            print(info)

            env = Environment()
            agents = create_agents(alg_name=algorithm, state_size=historic.drop('timestamp', axis=1).shape[1],
                                   actuators_list=actuators_list, **current_params)

            # Run Experiment
            (recommended_states, real_states, rewards, routine_change_day,
             user_interaction_counter_df) = experiment(historic, env, agents, device_list, SECS_TO_REC)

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

            if 'experiment_general_results' not in os.listdir(principal_path):
                os.mkdir(principal_path + '/experiment_general_results')

            if algorithm not in os.listdir(principal_path):
                os.mkdir(principal_path + f'/{algorithm}')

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
            fig1, result_df1 = reward_per_day(rewards, rooms_actuators_dict, 'sum', routine_change_day)
            fig1.savefig(f'{run_path}/graphs/reward_sum_per_day.png')
            result_df1.to_csv(f'{run_path}/result_data/reward_sum_per_day.csv', index=0)

            fig2, result_df2 = reward_per_day(rewards, rooms_actuators_dict, 'mean', routine_change_day)
            fig2.savefig(f'{run_path}/graphs/reward_mean_per_day.png')
            result_df2.to_csv(f'{run_path}/result_data/reward_mean_per_day.csv', index=0)

            # fig3, real_data, rec_data = average_trend_states(real_states, recommended_states, rooms_actuators_dict, 30)
            # fig3.savefig(f'{run_path}/graphs/average_trend_states.png')
            # real_data.to_csv(f'{run_path}/result_data/real_data.csv', index=0)
            # rec_data.to_csv(f'{run_path}/result_data/rec_data.csv', index=0)
            #
            # fig4, result_df3 = accuracy_per_day(real_states, recommended_states, rooms_actuators_dict, routine_change_day)
            # fig4.savefig(f'{run_path}/graphs/accuracy_per_day.png')
            # result_df3.to_csv(f'{run_path}/result_data/accuracy_per_day.csv', index=0)
            #
            # fig5, result_df4 = cumulative_average_accuracy(real_states, recommended_states, rooms_actuators_dict, routine_change_day)
            # fig5.savefig(f'{run_path}/graphs/cumulative_average_accuracy.png')
            #
            # fig6, result_df5 = cumulative_average_reward(rewards, rooms_actuators_dict, routine_change_day)
            # fig6.savefig(f'{run_path}/graphs/cumulative_average_reward.png')
            #
            # fig7, result_df6 = cumulative_sum_reward(rewards, rooms_actuators_dict, routine_change_day)
            # fig7.savefig(f'{run_path}/graphs/cumulative_sum_reward.png')
            #
            # user_interaction_counter_df.to_csv(f'{run_path}/result_data/dayli_user_interactions.csv', index=0)
            # fig8 = dayli_user_interaction(user_interaction_counter_df, rooms_actuators_dict, routine_change_day)
            # fig8.savefig(f'{run_path}/graphs/dayli_user_interactions.png')

            # experiment_info = '|'.join([f'alg:{algorithm}'] + [str(f'{key}:{value}') for key, value in current_params.items()])
            experiment_info_key = len(general_sum_reward_dict) + 1
            experiment_info_list.append({**{'id': experiment_info_key}, **current_params})
            general_sum_reward_dict[experiment_info_key] = general_average(result_df1, general_sum_reward_dict)
            general_mean_reward_dict[experiment_info_key] = general_average(result_df2, general_mean_reward_dict)

            general_user_interaction_mean_per_day_dict[experiment_info_key] = user_interaction_counter_df.set_index('experiment_day').mean(axis=1)
            general_user_interaction_sum_per_day_dict[experiment_info_key] = user_interaction_counter_df.set_index('experiment_day').sum(axis=1)
            general_user_interaction_mean_per_actuator_dict[experiment_info_key] = user_interaction_counter_df.set_index('experiment_day').mean(axis=0)
            general_user_interaction_sum_per_actuator_dict[experiment_info_key] = user_interaction_counter_df.set_index('experiment_day').sum(axis=0)
            # general_accuracy_dict = general_average(experiment_info, result_df3, general_accuracy_dict)
            # general_cumulative_mean_reward_dict = general_average(experiment_info, result_df5,
            #                                                       general_cumulative_mean_reward_dict)
            # general_cumulative_accuracy_dict = general_average(experiment_info, result_df4,
            #                                                    general_cumulative_accuracy_dict)
            # general_cumulative_reward_dict = general_average(experiment_info, result_df6,
            #                                                    general_cumulative_reward_dict)

            # Parameters
            info += (f'\nINFOS\n'
                     f'RUNTIME: {(datetime.now() - start_time_run).total_seconds()} seconds')
            f = open(run_path + '/info.txt', 'w')
            f.write(info)
            f.close()
    pd.DataFrame(general_sum_reward_dict).to_csv(
        f'{principal_path}/experiment_general_results/general_sum_reward.csv', index=0)
    pd.DataFrame(general_mean_reward_dict).to_csv(
        f'{principal_path}/experiment_general_results/general_mean_reward.csv', index=0)
    pd.DataFrame(experiment_info_list).set_index('id').to_csv(
        f'{principal_path}/experiment_general_results/experiment_info.csv')

    pd.DataFrame(general_user_interaction_mean_per_day_dict).to_csv(
        f'{principal_path}/experiment_general_results/general_user_interaction_mean_per_day.csv')
    pd.DataFrame(general_user_interaction_mean_per_actuator_dict).to_csv(
        f'{principal_path}/experiment_general_results/general_user_interaction_mean_per_actuator.csv')
    pd.DataFrame(general_user_interaction_sum_per_day_dict).to_csv(
        f'{principal_path}/experiment_general_results/general_user_interaction_sum_per_day.csv')
    pd.DataFrame(general_user_interaction_sum_per_actuator_dict).to_csv(
        f'{principal_path}/experiment_general_results/general_user_interaction_sum_per_actuator.csv')
    # pd.DataFrame(general_accuracy_dict).to_csv(
    #     f'{principal_path}/experiment_general_results/general_accuracy.csv', index=0)
    # pd.DataFrame(general_cumulative_mean_reward_dict).to_csv(
    #     f'{principal_path}/experiment_general_results/general_cumulative_mean_reward.csv', index=0)
    # pd.DataFrame(general_cumulative_accuracy_dict).to_csv(
    #     f'{principal_path}/experiment_general_results/general_cumulative_accuracy.csv', index=0)
    # pd.DataFrame(general_cumulative_reward_dict).to_csv(
    #     f'{principal_path}/experiment_general_results/general_cumulative_reward.csv', index=0)