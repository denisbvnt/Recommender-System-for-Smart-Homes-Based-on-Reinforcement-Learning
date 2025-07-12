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
        self.current_timestamp = None
        self.last_timestamp = None
        self.encoder = StateEncoder()

    def get_reward(self, recommended_observation):
        # RECOMPENSA POSITIVA
        # Se errar o estado primário, a recompensa é 0
        # Caso acerte, a recompensa aumenta em (1/tamanho_do_estado) a cada acerto de estado específico
        # Recompensa entre 0 e 1
        reward = 0
        hits = 0
        decoded_recommended_observation = self.encoder.decode(recommended_observation.copy())
        decoded_observation = self.encoder.decode(self.observation.copy())
        # Cálculo de recompensa
        decoded_observation_to_act = decoded_observation[self.activated_actuator][0]['status']
        recommended_states_to_act = decoded_recommended_observation[self.activated_actuator][0]['status']
        n_states = len(recommended_states_to_act)
        for real_state, recommended_state in zip(decoded_observation_to_act, recommended_states_to_act):
            if real_state['value'] != recommended_state['value']:
                if recommended_state['code'] in PRIMARY_STATES:
                    return 0, 0
            else:
                reward += 1 / n_states
                hits += 1 / n_states
        return reward, hits

    def get_reward2(self, recommended_observation):
        # RECOMPENSA NEGATIVA
        # Se errar o estado primário, a recompensa é -1
        # Caso acerte, a recompensa aumenta em (1/tamanho_do_estado)
        # Recompensa entre -1 e 0
        reward = -1
        hits = 0
        decoded_recommended_observation = self.encoder.decode(recommended_observation.copy())
        decoded_observation = self.encoder.decode(self.observation.copy())
        # Cálculo de recompensa
        decoded_observation_to_act = decoded_observation[self.activated_actuator][0]['status']
        recommended_states_to_act = decoded_recommended_observation[self.activated_actuator][0]['status']
        n_states = len(recommended_states_to_act)
        for real_state, recommended_state in zip(decoded_observation_to_act, recommended_states_to_act):
            if real_state['value'] != recommended_state['value']:
                if recommended_state['code'] in PRIMARY_STATES:
                    return 0, 0
            else:
                reward += 1 / n_states
                hits += 1 / n_states
        return reward, hits

    def get_reward3(self, recommended_observation):
        # RECOMPENSA BASEADA NO TEMPO DE EVENTO
        # Caso erre o estado primário recebe minutos_passados/tamanho_do_estado
        # Caso acerte o estado primário recebe: (qntd_acertos * ((minutos_passados*multiplicador)/tamanho_do_estado))
        #                                      +(qntd_erros * (minutos_passados/tamanho_do_estado))
        # Recompensa entre minutos_passados/tamanho_do_estado e minutos_passados*multiplicador
        reward = 0
        hits = 0
        penalty_error = 10
        passed_minutes = (self.current_timestamp - self.last_timestamp).total_seconds() / 60
        decoded_recommended_observation = self.encoder.decode(recommended_observation.copy())
        decoded_observation = self.encoder.decode(self.observation.copy())
        # Cálculo de recompensa
        decoded_observation_to_act = decoded_observation[self.activated_actuator][0]['status']
        recommended_states_to_act = decoded_recommended_observation[self.activated_actuator][0]['status']
        n_states = len(recommended_states_to_act)
        for real_state, recommended_state in zip(decoded_observation_to_act, recommended_states_to_act):
            if real_state['value'] != recommended_state['value']:
                if recommended_state['code'] in PRIMARY_STATES:
                    return (passed_minutes / penalty_error) / n_states, 0
                else:
                    reward += (passed_minutes / penalty_error) / n_states
            else:
                reward += passed_minutes / n_states
                hits += 1 / n_states
        return reward, hits

    def get_reward4(self, recommended_observation):
        # RECOMPENSA POSITIVA
        # Se errar o estado primário, a recompensa é 0
        # Caso acerte, a recompensa aumenta em (1/tamanho_do_estado) a cada acerto de estado específico
        # Recompensa entre 0 e 1
        reward = 0
        hits = 0
        decoded_recommended_observation = self.encoder.decode(recommended_observation.copy())
        decoded_observation = self.encoder.decode(self.observation.copy())
        # Cálculo de recompensa
        decoded_observation_to_act = decoded_observation[self.activated_actuator][0]['status']
        recommended_states_to_act = decoded_recommended_observation[self.activated_actuator][0]['status']
        n_states = len(recommended_states_to_act)
        is_categorical = {state['code']: type(state['value']) == str for state in decoded_observation_to_act}
        for real_state, recommended_state in zip(decoded_observation_to_act, recommended_states_to_act):
            if is_categorical[real_state['code']]:
                if real_state['value'] != recommended_state['value']:
                    if recommended_state['code'] in PRIMARY_STATES:
                        return 0, 0
                else:
                    reward += 1 / n_states
                    hits += 1 / n_states
            else:
                if real_state['value'] != recommended_state['value']:
                    if recommended_state['code'] in PRIMARY_STATES:
                        return 0, 0
                    reward += (1 - abs((recommended_state['value'] - real_state['value']) /
                                       max(recommended_state['value'], real_state['value'])) ** (1 / 2)) / n_states
                else:
                    reward += 1 / n_states
                    hits += 1 / n_states
        return reward, hits

    def get_reward5(self, recommended_observation):
        # RECOMPENSA POSITIVA
        # Se errar o estado primário, a recompensa é 0
        # Caso acerte, a recompensa aumenta em (1/tamanho_do_estado) a cada acerto de estado específico
        # Recompensa entre 0 e 1
        reward = 0
        hits = 0
        decoded_recommended_observation = self.encoder.decode(recommended_observation.copy())
        decoded_observation = self.encoder.decode(self.observation.copy())
        # Cálculo de recompensa
        decoded_observation_to_act = decoded_observation[self.activated_actuator][0]['status']
        recommended_states_to_act = decoded_recommended_observation[self.activated_actuator][0]['status']
        n_states = len(recommended_states_to_act)
        is_categorical = {state['code']: type(state['value']) == str for state in decoded_observation_to_act}
        for real_state, recommended_state in zip(decoded_observation_to_act, recommended_states_to_act):
            if is_categorical[real_state['code']]:
                if real_state['value'] != recommended_state['value']:
                    if recommended_state['code'] in PRIMARY_STATES:
                        return 0, 0
                else:
                    reward += 1
                    hits += 1
            else:
                if real_state['value'] != recommended_state['value']:
                    if recommended_state['code'] in PRIMARY_STATES:
                        return 0, 0
                    reward += (1 - abs((recommended_state['value'] - real_state['value']) /
                                       max(recommended_state['value'], real_state['value'])) ** (1 / 2))
                else:
                    reward += 1
                    hits += 1
        reward = reward / n_states
        if hits == n_states:
            reward += 1
        # if n_states > 1 and hits == n_states:
        #     reward += 1
        return reward, hits / n_states

    def user_interaction(self, interaction_observation):
        # No momento ele indica mudança com a mudança das variáveis de tempo
        self.last_timestamp = self.current_timestamp
        self.current_timestamp = interaction_observation['timestamp']
        interaction_observation.drop('timestamp', axis=0, inplace=True)
        interaction_observation = self.encoder.encode(interaction_observation)
        # Modifica a observação e estado para depois da interação do usuário
        if self.observation != interaction_observation:
            self.observation = interaction_observation.copy()
            self.state = np.array(list(self.observation.values()))
            return True
        return False

    def step(self, action, observation=None):
        # Apply action in state
        if observation == None:
            self.observation[self.activated_actuator] = action
            self.state = np.array(list(self.observation.values()))
        else:
            observation[self.activated_actuator] = action
            state = np.array(list(self.observation.values()))
            return state
