import os
from datetime import datetime

from action_select import get_action_selector
from agent import create_agents
from environment import Environment
from experiment import experiment
from metrics import reward_per_day, average_trend_states, accuracy_per_day, cumulative_average_accuracy, \
    cumulative_average_reward
from parameters import SECS_TO_REC, ACTION_SELECTORS, ALGORITHMS


def search_parameters(historic, actuators_list, rooms_actuators_dict):
    actuators_action_space = {actuator: historic[actuator].unique().tolist()
                              for actuator in historic[actuators_list].columns}
    i = 0
    total_experiments = len(ALGORITHMS) * len(SECS_TO_REC) * len(ACTION_SELECTORS)
    for algorithm in ALGORITHMS:
        for secs_to_rec in SECS_TO_REC:
            buffer_size = 1000 if secs_to_rec is None else 7 * 86400 // secs_to_rec
            update_every = 10 if secs_to_rec is None else 3600 // secs_to_rec
            batch_size = 60 if secs_to_rec is None else 24 * 3600 // secs_to_rec

            for action_selector_name in ACTION_SELECTORS:
                # TODO: Iterar sobre SEEDS diferentes e tirar a média de todas as métricas
                start_time = datetime.now()
                print('=' * 150)
                print(f'Experiment {i+1}/{total_experiments}')
                print('-' * 150)
                i += 1
                info = (f'PARAMETERS\n'
                        f'{"=" * 50}\n'
                        f'ALGORITHM: {algorithm}\n'
                        f'SECS_TO_REC: {secs_to_rec}\n'
                        f'ACTION_SELECTOR: {action_selector_name}\n')
                print(info)

                env = Environment()
                agents = create_agents(alg_name=algorithm, action_selector_name=action_selector_name,
                                       state_size=historic.drop('timestamp', axis=1).shape[1],
                                       actuators_action_space=actuators_action_space, buffer_size=buffer_size,
                                       batch_size=batch_size, update_every=update_every)
                # Run Experiment
                recommended_states, real_states, rewards = experiment(historic, env, agents, secs_to_rec)

                # Create dirs and files
                path = 'results'
                if path not in os.listdir():
                    os.mkdir(path)

                dir_name = str(start_time)
                if dir_name not in os.listdir(path):
                    path = path + '/' + dir_name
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
                info += (f'\nINFOS\n'
                         f'RUNTIME: {(start_time - datetime.now()).total_seconds()} seconds')
                f = open(path + '/info.txt', 'w')
                f.write(info)
                f.close()
