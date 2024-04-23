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
        self.encoder = StateEncoder()

    def get_reward(self, recommended_observation):
        # Se o feedback implícito for positivo (sem interação do usuário) recebe 0, se não, recebe recompensa negativa
        # Decodamento da observação
        recommended_observation = self.encoder.decode(recommended_observation)
        # Cálculo de recompensa
        primary_state = list(set(recommended_observation.columns()) & set(PRIMARY_STATES))[0]
        # Se errar o estado primário, a recompensa é 0, caso acerte, a recompensa é no mínimo 1/tamanho_do_estado
        if self.observation[self.activated_actuator][primary_state] != recommended_observation[primary_state]:
            reward = 0
        else:
            real_observation = pd.DataFrame(self.observation[self.activated_actuator])
            recommendation = pd.DataFrame(recommended_observation[self.activated_actuator])
            n_states = recommendation.shape[1]
            reward = (real_observation == recommendation).sum(axis=1)[0]/n_states
        return reward

    def user_interaction(self, interaction_observation):
        print(interaction_observation)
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
