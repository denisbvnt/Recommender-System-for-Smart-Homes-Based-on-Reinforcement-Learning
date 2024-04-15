import numpy as np

#TODO Recompensa com base em estados múltiplos
class Environment:
    def __init__(self):
        self.observation = None  # Initialize observation as empty
        self.state = None  # Initialize state as empty
        self.activated_actuator = None  # Atuador que está ativado no momento

    def get_reward(self, recommended_observation):
        # Se o feedback implícito for positivo (sem interação do usuário) recebe 0, se não, recebe recompensa negativa
        # Decodamento da observação
        reward = 0
        # Cálculo de recompensa
        if self.observation != None:
            if self.observation[self.activated_actuator] != recommended_observation[self.activated_actuator]:  # O usuário interagiu com este atuador?
                reward = -1
        return reward

    def user_interaction(self, interaction_observation):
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
