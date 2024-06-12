import numpy as np
import pandas as pd
from parameters import PRIMARY_STATES
from tools import StateEncoder


#TODO Recompensa com base em estados múltiplos
class Environment:
    def __init__(self):
        self.observation = None  # Initialize observation as empty
        self.state = None  # Initialize state as empty
        self.activated_actuator = None  # Atuador que está ativado no momento
        self.timestamp = None
        self.encoder = StateEncoder()

    def get_reward(self, recommended_observation):
        # Se errar o estado primário, a recompensa é 0, caso acerte, a recompensa é no mínimo 1/tamanho_do_estado
        reward = 0
        decoded_recommended_observation = self.encoder.decode(recommended_observation.copy())
        decoded_observation = self.encoder.decode(self.observation.copy())
        # Cálculo de recompensa
        decoded_observation_to_act = decoded_observation[self.activated_actuator][0]['status']
        recommended_states_to_act = decoded_recommended_observation[self.activated_actuator][0]['status']
        for real_state, recommended_state in zip(decoded_observation_to_act, recommended_states_to_act):
            if recommended_state['code'] in PRIMARY_STATES:
                if real_state['value'] != recommended_state['value']:
                    return 0
                else:
                    reward += 1
            elif real_state['value'] == recommended_state['value']:
                reward += 1
        n_states = len(recommended_states_to_act)
        return reward/n_states

    def user_interaction(self, interaction_observation):
        self.timestamp = interaction_observation['timestamp']
        interaction_observation.drop('timestamp', axis=0, inplace=True)
        interaction_observation = self.encoder.encode(interaction_observation)
        # Modifica a observação e estado para depois da interação do usuário
        self.observation = interaction_observation.copy()
        self.state = np.array(list(self.observation.values()))

    def step(self, action, observation=None):
        # Apply action in state
        if observation == None:
            self.observation[self.activated_actuator] = action
            self.state = np.array(list(self.observation.values()))
        else:
            observation[self.activated_actuator] = action
            state = np.array(list(self.observation.values()))
            return state
