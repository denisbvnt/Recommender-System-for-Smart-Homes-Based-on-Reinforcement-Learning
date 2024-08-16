from datetime import datetime, timedelta
import numpy as np
import pandas as pd

from metrics import accuracy_per_day


def experiment(historic, environment, agents, device_list, secs_to_rec=None):
    # Datetime variables
    first_dt = historic['timestamp'].iloc[0]
    last_dt = historic['timestamp'].iloc[-1]
    penultimate_dt = historic['timestamp'].iloc[-2]
    current_dt = first_dt
    previous_date = current_dt.date()
    total_experimented_days = historic['timestamp'].dt.date.nunique()

    # Evaluation Metrics
    experiment_day_rewards = {actuator: [] for actuator in list(agents.keys())}
    experiment_day_accuracy = {actuator: [] for actuator in list(agents.keys())}
    last_average_reward = {actuator: None for actuator in list(agents.keys())}
    daily_reward_dict = {actuator_id: [] for actuator_id in list(agents.keys()) + ['experiment_day']}
    daily_accuracy_dict = {actuator_id: [] for actuator_id in list(agents.keys()) + ['experiment_day']}
    real_states = []
    recommended_states = []
    user_interaction_counter = {exp_day: {actuator: 0 for actuator in list(agents.keys())}
                                for exp_day in range(1, total_experimented_days+1)}

    last_state = None
    recommended_observation = None
    actuators_list = list(agents.keys())
    sensors_list = list(set(device_list) - set(actuators_list))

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

        current_state = historic[historic['timestamp'] <= current_dt].iloc[-1]
        if environment.user_interaction(current_state): #Interação do usuário com a casa, muda a observação e o estado atual (após o usuário interagir)
            state = environment.state.copy().astype(np.float32)  # Pega o estado atual do ambiente. pós interação do usuário
            observation = environment.observation.copy()

            real_states.append({**{'timestamp': current_dt}, **current_state.copy()})
            for actuator_id in actuators_list:
                environment.activated_actuator = actuator_id
                if t > 0:
                    reward, accuracy = environment.get_reward4(recommended_observation)
                    if recommended_observation[actuator_id] != observation[actuator_id] and experimented_days < total_experimented_days:
                        user_interaction_counter[experimented_days + 1][actuator_id] += 1


                    experiment_day_rewards[actuator_id].append(reward)
                    experiment_day_accuracy[actuator_id].append(accuracy)

                    agents[actuator_id].step(last_observation, actions[actuator_id], reward,
                                             agents_recommended_state[actuator_id])  # Salva a transição de estado (St-1, At-1, R, St)

                actions[actuator_id], agents_recommended_state[actuator_id] = agents[actuator_id].recommend(state, observation.copy(), environment)

                # actions[actuator_id] = agents[actuator_id].act(state) # Agente seleciona a ação a ser feita sobre o estado atual St da casa
                # environment.step(actions[actuator_id])  # Realiza a transição de estado St para o St+1 a partir da ação realizada
                # agents_recommended_state[actuator_id] = environment.step(actions[actuator_id], observation.copy()).copy()
            recommended_states.append({**{'timestamp': current_dt}, **environment.observation.copy()})
            last_observation = observation.copy()
            last_state = state.copy()
            recommended_observation = environment.observation.copy()
            t += 1

            if (previous_date < current_dt.date()) or (current_dt == penultimate_dt):
                experimented_days = (current_dt.date() - first_dt.date()).days

                if current_dt == penultimate_dt:
                    experimented_days += 1
                end_time = datetime.now()
                time_progress = (end_time - start_time).total_seconds()
                progress = 100 * (experimented_days / total_experimented_days)
                # print(f"\n{'-' * 150}")
                # print(f'Day: {experimented_days}/{total_experimented_days} ({progress:.2f}%) | Timesteps: {t} '
                #       f'| Runtime: {time_progress}s', end='\n')
                # print(f'\nAvg Last Rewards:')

                daily_reward_dict['experiment_day'] += (np.ones(len(list(experiment_day_rewards.values())[0]),
                                                                dtype=int) * experimented_days).tolist()
                daily_accuracy_dict['experiment_day'].append(experimented_days)
                for actuator_id in list(agents.keys()):
                    last_average_reward = np.mean(experiment_day_rewards[actuator_id])
                    last_accuracy = np.mean(experiment_day_accuracy[actuator_id])
                    # print(f'{actuator_id}{" "*(35-len(actuator_id))}=> Day avg reward: {last_average_reward:.5f} | '
                    #       f'Cumulative avg reward: {float(agents[actuator_id].reward_avg):.5f} | '
                    #       f'Acc: {last_accuracy:.5f} | '
                    #       f'Param: {agents[actuator_id].action_selector.get_param():.5f} | '
                    #       f'Up freq: {agents[actuator_id].update_frequence} | '
                    #       f'UI: {user_interaction_counter[experimented_days][actuator_id]}')
                    daily_reward_dict[actuator_id] += experiment_day_rewards[actuator_id].copy()
                    daily_accuracy_dict[actuator_id].append(last_accuracy)
                    agents[actuator_id].action_selector.set_param(last_average_reward)
                    agents[actuator_id].set_update_frequence(last_average_reward)
                    experiment_day_rewards[actuator_id] = []
                    experiment_day_accuracy[actuator_id] = []
                start_time = datetime.now()
            previous_date = current_dt.date()
    # recommended_states_df = pd.DataFrame(recommended_states)
    daily_reward_df = pd.DataFrame(daily_reward_dict)
    daily_accuracy_df = pd.DataFrame(daily_accuracy_dict)
    # real_states_df = pd.DataFrame(real_states)
    rec_user_interaction_sum_per_day = (pd.DataFrame.from_dict(user_interaction_counter, orient='index').reset_index()
                                   .rename(columns={'index':'experiment_day'})).set_index('experiment_day')
    differences = (historic != historic.shift(-1))[device_list]
    differences['experiment_day'] = historic['timestamp'].dt.date
    differences = differences[:-1]
    differences = differences.groupby('experiment_day').sum().reset_index()
    starting_date = differences['experiment_day'].min()
    differences['experiment_day'] = differences['experiment_day'].apply(lambda x: (x - starting_date).days + 1)
    historic_user_interaction_sum_per_day = differences.set_index('experiment_day')
    user_interaction_reduction = ((historic_user_interaction_sum_per_day - rec_user_interaction_sum_per_day)/
                                  historic_user_interaction_sum_per_day)
    # print('_' * 50)
    # print('Experiment completed successfully!')
    # print('_' * 50)
    # print('\n')
    return daily_accuracy_df, daily_reward_df, user_interaction_reduction
