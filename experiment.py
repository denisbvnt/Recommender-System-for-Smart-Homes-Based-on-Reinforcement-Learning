from datetime import timedelta
import numpy as np
import pandas as pd


def experiment(historic, environment, agents, secs_to_rec=None):
    # Datetime variables
    first_dt = historic['timestamp'].iloc[0]
    last_dt = historic['timestamp'].iloc[-1]
    penultimate_dt = historic['timestamp'].iloc[-2]
    current_dt = first_dt
    previous_date = current_dt.date()

    # Evaluation Metrics
    experiment_day_rewards = {actuator: [] for actuator in list(agents.keys())}
    experiment_day_accuracy = {actuator: [] for actuator in list(agents.keys())}
    daily_reward_dict = {actuator_id: [] for actuator_id in list(agents.keys()) + ['experiment_day']}
    daily_accuracy_dict = {actuator_id: [] for actuator_id in list(agents.keys()) + ['experiment_day']}
    real_states = []
    recommended_states = []

    recommended_observation = None
    actuators_list = list(agents.keys())
    actions = {actuator: None for actuator in list(agents.keys())}
    agents_recommended_state = {actuator: None for actuator in list(agents.keys())}

    # Initial variables
    # experimented_days = 0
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
            rec_runtime, train_runtime = {}, {}
            rec_runtimes, train_runtimes = [], []
            for actuator_id in actuators_list:
                environment.activated_actuator = actuator_id
                if t > 0:
                    reward, accuracy = environment.get_reward5(recommended_observation)
                    experiment_day_rewards[actuator_id].append(reward)
                    experiment_day_accuracy[actuator_id].append(accuracy)
                    agents[actuator_id].step(last_observation, actions[actuator_id], reward,
                                             agents_recommended_state[actuator_id])  # Salva a transição de estado (St-1, At-1, R, St)
                actions[actuator_id], agents_recommended_state[actuator_id] = agents[actuator_id].recommend(state, observation.copy(), environment)
                rec_runtime[actuator_id] = agents[actuator_id].rec_runtime
                if agents[actuator_id].train_runtime is not None:
                    train_runtime[actuator_id] = agents[actuator_id].train_runtime
            rec_runtimes.append(np.mean(list(rec_runtime.values())))
            if len(train_runtime):
                train_runtimes.append(np.mean(list(train_runtime.values())))
            recommended_states.append({**{'timestamp': current_dt}, **environment.observation.copy()})
            last_observation = observation.copy()
            recommended_observation = environment.observation.copy()
            t += 1

            if (previous_date < current_dt.date()) or (current_dt == penultimate_dt):
                experimented_days = (current_dt.date() - first_dt.date()).days

                if current_dt == penultimate_dt:
                    experimented_days += 1
                daily_reward_dict['experiment_day'] += (np.ones(len(list(experiment_day_rewards.values())[0]),
                                                                dtype=int) * experimented_days).tolist()
                daily_accuracy_dict['experiment_day'].append(experimented_days)
                for actuator_id in list(agents.keys()):
                    last_average_reward = np.mean(experiment_day_rewards[actuator_id])
                    last_accuracy = np.mean(experiment_day_accuracy[actuator_id])
                    daily_reward_dict[actuator_id] += experiment_day_rewards[actuator_id].copy()
                    daily_accuracy_dict[actuator_id].append(last_accuracy)
                    if agents[actuator_id].action_selector is not None:
                        agents[actuator_id].action_selector.set_param(last_average_reward)
                    experiment_day_rewards[actuator_id] = []
                    experiment_day_accuracy[actuator_id] = []
            previous_date = current_dt.date()

    daily_reward_df = pd.DataFrame(daily_reward_dict)
    daily_accuracy_df = pd.DataFrame(daily_accuracy_dict)
    differences = (historic != historic.shift(-1))[actuators_list]
    differences['experiment_day'] = historic['timestamp'].dt.date
    differences = differences[:-1]
    differences = differences.groupby('experiment_day').sum().reset_index()
    starting_date = differences['experiment_day'].min()
    differences['experiment_day'] = differences['experiment_day'].apply(lambda x: (x - starting_date).days + 1)
    return daily_accuracy_df, daily_reward_df, np.mean(train_runtimes), np.mean(rec_runtimes)
