import copy
from datetime import datetime, timedelta, time

import numpy as np
import pandas as pd

from parameters import ROUTINE_CHANGE_IN_DAY, AGGREGATION_DAYS, USE_DEVICE_AGGREGATION, MAX_ACTUATORS
from tools import StateEncoder, CorrelationClustering


# TODO: Verificar tudo que está comentado com "Q:"
def experiment(historic, environment, agents, device_list, secs_to_rec=None):
    # Define the day of the experiment that the routine is changed
    routine_change_dt = pd.Timestamp(historic['timestamp'].dt.date.unique()[ROUTINE_CHANGE_IN_DAY])
    routine_change_dt = historic[historic['timestamp'] > routine_change_dt].iloc[0]['timestamp']

    # Datetime variables
    first_dt = historic['timestamp'].iloc[0]
    last_dt = historic['timestamp'].iloc[-1]
    penultimate_dt = historic['timestamp'].iloc[-2]
    current_dt = first_dt
    previous_date = current_dt.date()
    total_experimented_days = historic['timestamp'].dt.date.nunique()

    # Evaluation Metrics
    experiment_day_rewards = {actuator: [] for actuator in list(agents.keys())}
    last_average_reward = {actuator: None for actuator in list(agents.keys())}
    dayli_reward_dict = {actuator_id: [] for actuator_id in list(agents.keys()) + ['experiment_day']}
    real_states = []
    recommended_states = []
    user_interaction_counter = {exp_day: {actuator: 0 for actuator in list(agents.keys())}
                                for exp_day in range(1, total_experimented_days+1)}

    last_state = None
    actuators_list = list(agents.keys())
    sensors_list = list(set(device_list) - set(actuators_list))
    aggregation_model = CorrelationClustering(actuators_list=actuators_list,
                                              sensors_list=sensors_list, max_actuators=MAX_ACTUATORS)
    actions = {actuator: None for actuator in list(agents.keys())}
    agents_recommended_state = {actuator: None for actuator in list(agents.keys())}

    # Initial variables
    observation_keys = historic.drop('timestamp', axis=1).columns
    start_time = datetime.now()
    experimented_days = 0
    t = 0
    i = 0
    # Experiment loop
    while current_dt < last_dt:
        if (not secs_to_rec) or (historic['timestamp'][i] <= (current_dt + timedelta(seconds=secs_to_rec))):
            current_dt = historic['timestamp'][i]
            i += 1
        else:
            current_dt = current_dt + timedelta(seconds=secs_to_rec)
        # O current_dt deve receber tanto as datas somadas a SECS_TO_REC quanto os valores do dataset

        if current_dt == routine_change_dt:
            routine_change_experimented_day = experimented_days

        current_state = historic[historic['timestamp'] <= current_dt].drop('timestamp', axis=1).iloc[-1]
        environment.user_interaction(current_state) #Interação do usuário com a casa, muda a observação e o estado atual (após o usuário interagir)
        state = environment.state.copy().astype(np.float32)  # Pega o estado atual do ambiente. pós interação do usuário
        observation = environment.observation.copy()

        real_states.append({**{'timestamp': current_dt}, **current_state.copy()})

        # if USE_DEVICE_AGGREGATION:
        #     actuators_list = aggregation_model.wakeup_devices(observation)

        for actuator_id in actuators_list:
            environment.activated_actuator = actuator_id
            if t > 0:
                reward = environment.get_reward(recommended_observation)
                if reward < 1 and experimented_days < total_experimented_days:
                    user_interaction_counter[experimented_days + 1][actuator_id] += 1

                experiment_day_rewards[actuator_id].append(reward)
                # Q: Como os valores da transição de estado são salvos?
                agents[actuator_id].step(last_observation, actions[actuator_id], reward,
                                         agents_recommended_state[actuator_id])  # Salva a transição de estado (St-1, At-1, R, St)

            actions[actuator_id], agents_recommended_state[actuator_id] = agents[actuator_id].recommend(state, observation.copy(), environment)


            # actions[actuator_id] = agents[actuator_id].act(state) # Agente seleciona a ação a ser feita sobre o estado atual St da casa
            # # Q: Verificar como as ações são aplicadas no estado do ambiente
            # environment.step(actions[actuator_id])  # Realiza a transição de estado St para o St+1 a partir da ação realizada
            # agents_recommended_state[actuator_id] = environment.step(actions[actuator_id], observation.copy()).copy()
        recommended_states.append({**{'timestamp': current_dt}, **environment.observation.copy()})
        last_observation = observation.copy()
        last_state = state.copy()
        recommended_observation = environment.observation.copy()
        t += 1

        if (previous_date < current_dt.date()) or (current_dt == penultimate_dt):
            experimented_days = (current_dt.date() - first_dt.date()).days
            # if USE_DEVICE_AGGREGATION:
            #     initial_aggregation_date = datetime.combine(date=(current_dt.date() - timedelta(days=AGGREGATION_DAYS)),
            #                                                 time=time(0))
            #     aggregation_df = pd.DataFrame(real_states.copy()).drop(['week_day', 'day_shift'], axis=1)
            #     aggregation_df = aggregation_df[aggregation_df['timestamp'] >= initial_aggregation_date]
            #     aggregation_df.drop('timestamp', axis=1, inplace=True)
            #     aggregation_model.fit(aggregation_df)
            #
            if current_dt == penultimate_dt:
                experimented_days += 1
            end_time = datetime.now()
            time_progress = (end_time - start_time).total_seconds()
            progress = 100 * (experimented_days / total_experimented_days)
            print(f"\n{'-' * 150}")
            print(f'Day: {experimented_days}/{total_experimented_days} ({progress:.2f}%) | Timesteps: {t} '
                  f'| Runtime: {time_progress}s', end='\n')
            print(f'\nAvg Last Rewards:')

            dayli_reward_dict['experiment_day'] += (np.ones(len(list(experiment_day_rewards.values())[0]),
                                                            dtype=int) * experimented_days).tolist()
            for actuator_id in list(agents.keys()):
                last_average_reward[actuator_id] = np.mean(experiment_day_rewards[actuator_id])
                print(f'{actuator_id} => Day avg reward: {last_average_reward[actuator_id]} | '
                      f'Cumulative avg reward: {float(agents[actuator_id].reward_avg)} '
                      f'Param: {agents[actuator_id].action_selector.get_param()} | '
                      f'Up freq: {agents[actuator_id].update_frequence} | '
                      f'UI: {user_interaction_counter[experimented_days][actuator_id]}')
                dayli_reward_dict[actuator_id] += experiment_day_rewards[actuator_id].copy()
                agents[actuator_id].action_selector.set_param(last_average_reward[actuator_id])
                agents[actuator_id].set_update_frequence(last_average_reward[actuator_id])
                experiment_day_rewards[actuator_id] = []
            start_time = datetime.now()
        previous_date = current_dt.date()
    recommended_states_df = pd.DataFrame(recommended_states)
    dayli_reward_df = pd.DataFrame(dayli_reward_dict)
    real_states_df = pd.DataFrame(real_states)
    user_interaction_counter_df = (pd.DataFrame.from_dict(user_interaction_counter, orient='index', ).reset_index()
                                   .rename(columns={'index':'experiment_day'}))

    print('_' * 50)
    print('Experiment completed successfully!')
    print('_' * 50)
    print('\n')
    return recommended_states_df, real_states_df, dayli_reward_df, routine_change_experimented_day, user_interaction_counter_df
