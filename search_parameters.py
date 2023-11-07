import os
import pandas as pd
from datetime import datetime
from agent import create_agents
from environment import Environment
from experiment import experiment
from metrics import reward_per_day, average_trend_states, accuracy_per_day, cumulative_average_accuracy, \
    cumulative_average_reward, general_average, cumulative_sum_reward
from parameters import SECS_TO_REC, ACTION_SELECTORS, ALGORITHMS, EXPERIENCE_TYPES, UPDATE_MODE


def parameters_searcher(historic, actuators_list, rooms_actuators_dict):
    start_time_experiment = datetime.now()
    general_accuracy_dict = {}
    general_sum_reward_dict = {}
    general_mean_reward_dict = {}
    general_cumulative_mean_reward_dict = {}
    general_cumulative_accuracy_dict = {}
    general_cumulative_reward_dict = {}
    actuators_action_space = {actuator: historic[actuator].unique().tolist()
                              for actuator in historic[actuators_list].columns}
    i = 0
    total_experiments = len(ALGORITHMS) * len(SECS_TO_REC) * len(ACTION_SELECTORS) * len(EXPERIENCE_TYPES) *\
        len(UPDATE_MODE)
    for algorithm in ALGORITHMS:
        for secs_to_rec in SECS_TO_REC:
            for action_selector_name in ACTION_SELECTORS:
                for experience_type in EXPERIENCE_TYPES:
                    for update_mode in UPDATE_MODE:
                        # TODO: Iterar sobre SEEDS diferentes e tirar a média de todas as métricas
                        start_time_run = datetime.now()
                        print('=' * 150)
                        print(f'Experiment {i+1}/{total_experiments}')
                        print('-' * 150)
                        i += 1
                        info = (f'PARAMETERS\n'
                                f'ALGORITHM: {algorithm}\n'
                                f'SECS_TO_REC: {secs_to_rec}\n'
                                f'ACTION_SELECTOR: {action_selector_name}\n'
                                f'EXPERIENCE_TYPE: {experience_type}\n'
                                f'UPDATE_MODE: {update_mode}')
                        print(info)

                        env = Environment()
                        agents = create_agents(alg_name=algorithm, action_selector_name=action_selector_name,
                                               state_size=historic.drop('timestamp', axis=1).shape[1],
                                               actuators_action_space=actuators_action_space,
                                               experience_type=experience_type, update_mode=update_mode)
                        # Run Experiment
                        recommended_states, real_states, rewards, routine_change_day = experiment(historic, env, agents, secs_to_rec)

                        # Create dirs and files
                        path = 'results'
                        if path not in os.listdir():
                            os.mkdir(path)

                        dir_name = str(start_time_experiment)
                        if dir_name not in os.listdir(path):
                            experiment_path = path + '/' + dir_name
                            os.mkdir(experiment_path)

                        if 'experiment_general_results' not in os.listdir(experiment_path):
                            os.mkdir(experiment_path + '/experiment_general_results')

                        sub_dir_name = 'parameter_combination_' + str(i)
                        if sub_dir_name not in os.listdir(experiment_path):
                            run_path = experiment_path + '/' + sub_dir_name
                            os.mkdir(run_path)

                        if 'result_data' not in os.listdir(run_path):
                            os.mkdir(run_path + '/result_data')

                        if 'graphs' not in os.listdir(run_path):
                            os.mkdir(run_path + '/graphs')

                        # Graphs and Metrics
                        fig1, result_df1 = reward_per_day(rewards, rooms_actuators_dict, 'sum', routine_change_day)
                        fig1.savefig(f'{run_path}/graphs/reward_sum_per_day.png')
                        result_df1.to_csv(f'{run_path}/result_data/reward_sum_per_day.csv', index=0)

                        fig2, result_df2 = reward_per_day(rewards, rooms_actuators_dict, 'mean', routine_change_day)
                        fig2.savefig(f'{run_path}/graphs/reward_mean_per_day.png')
                        result_df2.to_csv(f'{run_path}/result_data/reward_mean_per_day.csv', index=0)

                        fig3 = average_trend_states(real_states, recommended_states, rooms_actuators_dict, 30)
                        fig3.savefig(f'{run_path}/graphs/average_trend_states.png')

                        fig4, result_df3 = accuracy_per_day(real_states, recommended_states, rooms_actuators_dict, routine_change_day)
                        fig4.savefig(f'{run_path}/graphs/accuracy_per_day.png')
                        result_df3.to_csv(f'{run_path}/result_data/accuracy_per_day.csv', index=0)

                        fig5, result_df4 = cumulative_average_accuracy(real_states, recommended_states, rooms_actuators_dict, routine_change_day)
                        fig5.savefig(f'{run_path}/graphs/cumulative_average_accuracy.png')

                        fig6, result_df5 = cumulative_average_reward(rewards, rooms_actuators_dict, routine_change_day)
                        fig6.savefig(f'{run_path}/graphs/cumulative_average_reward.png')

                        fig7, result_df6 = cumulative_sum_reward(rewards, rooms_actuators_dict, routine_change_day)
                        fig7.savefig(f'{run_path}/graphs/cumulative_sum_reward.png')

                        experiment_info = ' | '.join(info.split('PARAMETERS')[-1].split('\n'))
                        general_sum_reward_dict = general_average(experiment_info, result_df1, general_sum_reward_dict)
                        general_mean_reward_dict = general_average(experiment_info, result_df2, general_mean_reward_dict)
                        general_accuracy_dict = general_average(experiment_info, result_df3, general_accuracy_dict)
                        general_cumulative_mean_reward_dict = general_average(experiment_info, result_df5,
                                                                              general_cumulative_mean_reward_dict)
                        general_cumulative_accuracy_dict = general_average(experiment_info, result_df4,
                                                                           general_cumulative_accuracy_dict)
                        general_cumulative_reward_dict = general_average(experiment_info, result_df6,
                                                                           general_cumulative_reward_dict)

                        # Parameters
                        info += (f'\nINFOS\n'
                                 f'RUNTIME: {(datetime.now() - start_time_run).total_seconds()} seconds')
                        f = open(run_path + '/info.txt', 'w')
                        f.write(info)
                        f.close()
    pd.DataFrame(general_sum_reward_dict).to_csv(
        f'{experiment_path}/experiment_general_results/general_sum_reward.csv', index=0)
    pd.DataFrame(general_mean_reward_dict).to_csv(
        f'{experiment_path}/experiment_general_results/general_mean_reward.csv', index=0)
    pd.DataFrame(general_accuracy_dict).to_csv(
        f'{experiment_path}/experiment_general_results/general_accuracy.csv', index=0)
    pd.DataFrame(general_cumulative_mean_reward_dict).to_csv(
        f'{experiment_path}/experiment_general_results/general_cumulative_mean_reward.csv', index=0)
    pd.DataFrame(general_cumulative_accuracy_dict).to_csv(
        f'{experiment_path}/experiment_general_results/general_cumulative_accuracy.csv', index=0)
    pd.DataFrame(general_cumulative_reward_dict).to_csv(
        f'{experiment_path}/experiment_general_results/general_cumulative_reward.csv', index=0)