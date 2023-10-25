from collections import deque
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from parameters import SHOW_EVERY

def experiment(historic, environment, agents, secs_to_rec=None):
    # Datetime variables
    first_dt = historic['timestamp'].min()
    last_dt = historic['timestamp'].max()
    current_dt = first_dt
    previous_date = current_dt.date()
    total_experimented_days = (last_dt.date() - first_dt.date()).days

    # Evaluation Metrics
    experiment_day_rewards = {actuator: [] for actuator in list(agents.keys())}
    rewards_result_df = pd.DataFrame()
    real_states = []
    recommended_states = []
    # recommended_states = {actuator: [] for actuator in list(agents.keys())}

    actions = {actuator: None for actuator in list(agents.keys())}
    agents_recommended_state = {actuator: None for actuator in list(agents.keys())}

    # Initial variables
    observation_keys = historic.drop('timestamp', axis=1).columns
    start_time = datetime.now()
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

        current_state = historic[historic['timestamp'] <= current_dt].drop('timestamp', axis=1).iloc[-1]
        environment.user_interaction(dict(zip(observation_keys, current_state))) #Interação do usuário com a casa, muda a observação e o estado atual (após o usuário interagir)
        state = environment.state.copy().astype(np.float32)  # Pega o estado atual do ambiente. pós interação do usuário
        observation = environment.observation.copy()

        real_states.append({**{'timestamp': current_dt}, **current_state.copy().to_dict()})

        for actuator_id in list(agents.keys()):
            environment.activated_actuator = actuator_id
            if t > 0:
                reward = environment.get_reward(recommended_observation)
                experiment_day_rewards[actuator_id].append(reward)
                agents[actuator_id].step(last_state, actions[actuator_id], reward,
                                         agents_recommended_state[actuator_id])  # Salva a transição de estado (St-1, At-1, R, St)

            actions[actuator_id] = agents[actuator_id].act(state)  # Agente seleciona a ação a ser feita sobre o estado atual St da casa
            environment.step(actions[actuator_id])  # Realiza a transição de estado St para o St+1 a partir da ação realizada
            # recommended_states[actuator_id].append(environment.observation[actuator_id])
            agents_recommended_state[actuator_id] = environment.step(actions[actuator_id], observation).copy()

            # real_states.append({current_dt: {actuator_id: current_state.copy().to_dict()}})
            # recommended_states.append({current_dt: {actuator_id: environment.observation.copy()}})
        recommended_states.append({**{'timestamp': current_dt}, **environment.observation.copy()})

        last_state = state.copy()
        recommended_observation = environment.observation.copy()



        t += 1

        if (previous_date < current_dt.date()) or (current_dt == last_dt):
            experimented_days = (current_dt.date() - first_dt.date()).days
            end_time = datetime.now()
            time_progress = (end_time - start_time).total_seconds()
            progress = 100 * (experimented_days / total_experimented_days)
            print(f"\n{'-' * 100}")
            print(f'Day: {experimented_days}/{total_experimented_days} ({progress:.2f}%) | Timesteps: {t} '
                  f'| Runtime: {time_progress}s', end='\n')
            print(f'\nAvg Last Rewards:')
            aux_df = pd.DataFrame()
            for actuator_id in list(agents.keys()):
                # avg_rewards[actuator].append(np.mean(last_n_rewards[actuator][t - SHOW_EVERY:]))
                print(f'{actuator_id}: {agents[actuator_id].reward_avg} | {np.mean(experiment_day_rewards[actuator_id])}'
                      f'Param: {agents[actuator_id].action_selector.get_param()}')
                aux_df[actuator_id] = experiment_day_rewards[actuator_id].copy()
                experiment_day_rewards[actuator_id] = []
            aux_df['experiment_day'] = experimented_days
            rewards_result_df = pd.concat([rewards_result_df, aux_df])
            start_time = datetime.now()
        previous_date = current_dt.date()
    recommended_states_df = pd.DataFrame(recommended_states,)
    real_states_df = pd.DataFrame(real_states)
    print('\n')
    print('_' * 50)
    print('Experiment completed successfully!')
    print('_' * 50)
    return recommended_states_df, real_states_df, rewards_result_df

    # TODO: Reformular a saída de resultados da função