import numpy as np
import torch
import torch.nn.functional as F
from parameters import DECAY_EVERY, EPSILON_DECAY, EPSILON_INIT, EPSILON_MIN, T, MIN_T, MAX_T


class SoftmaxSelector:
    def __init__(self, T=10):
        self.T = T

    def select(self, q_values):
        probs = F.softmax(q_values * self.T, dim=1)
        action = probs.multinomial(num_samples=1)
        return int(action.data[0, 0])

    def get_param(self):
        return self.T

    def set_param(self, avg_reward):
        pass


class DecayingEpsilonGreedySelector:
    def __init__(self, decay_every, epsilon_decay=0.9, epsilon_max=1, epsilon_min=0):
        self.epsilon = epsilon_max
        self.decay_every = decay_every
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.timestep = 0

    def select(self, q_values):
        if np.random.uniform() < self.epsilon:
            result = np.random.choice(range(q_values.shape[1]))  # Random action (left or right).
        else:
            result = int(q_values.cpu().argmax())  # Greedy action for state
        self.timestep += 1
        self.decaying_epsilon()
        return int(result)

    def decaying_epsilon(self):
        if (not self.timestep % self.decay_every):
            self.epsilon *= self.epsilon_decay
            self.epsilon = max(self.epsilon_min, self.epsilon)

    def get_param(self):
        return self.epsilon

    def set_param(self, avg_reward):
        pass


class RewardBasedSoftmaxSelector:
    def __init__(self, min_T=10, max_T=200):
        self.min_T = min_T
        self.max_T = max_T
        self.T = min_T

    def select(self, q_values):
        probs = F.softmax(q_values * self.T, dim=1)
        action = probs.multinomial(num_samples=1)
        return int(action.data[0, 0])

    def get_param(self):
        return self.T

    def set_param(self, avg_reward):
        # Maior reward | Maior T
        self.T = max(self.min_T, self.max_T * min(avg_reward, 1))
        # if self.last_reward and avg_reward != self.last_reward:
        #     self.T = self.T * (avg_reward / self.last_reward)
        #     self.T = max(min(self.max_T, self.T), self.min_T)
        # self.last_reward = avg_reward


class RewardBasedEpsilonGreedySelector:
    def __init__(self, epsilon_max=1, epsilon_min=0):
        self.epsilon = epsilon_max
        self.epsilon_max = epsilon_max
        self.epsilon_min = epsilon_min

    def select(self, q_values):
        if np.random.uniform() < self.epsilon:
            result = np.random.choice(range(q_values.shape[1]))  # Random action (left or right).
        else:
            result = int(q_values.cpu().argmax())  # Greedy action for state
        return int(result)

    def get_param(self):
        return self.epsilon

    def set_param(self, avg_reward):
        # Maior reward | Menor epsilon
        value = self.epsilon_max if avg_reward <= 0.5 else self.epsilon_max / 2
        self.epsilon = max(self.epsilon_min, value * (1 - min(avg_reward, 1)))
        # if self.last_reward:
        #     self.epsilon *= self.epsilon_decay
        #     self.epsilon = max(self.epsilon_min, self.epsilon)
        #     if avg_reward < self.last_reward:
        #         self.decrease_recurrence += 1
        #         if self.decrease_recurrence == self.max_recurrence:
        #             self.decrease_recurrence = 0
        #             self.epsilon += self.epsilon_max / 2
        #             self.epsilon = min(self.epsilon_max, self.epsilon)
        # self.last_reward = avg_reward

class GreedySelector:
    '''
    Selects the action with the highest value (argmax).
    Used for Supervised Learning or RL Evaluation.
    '''
    def __init__(self):
        pass

    def select(self, values):
        # values: Tensor contendo os Q-values ou Logits da rede
        # Retorna o índice do maior valor
        return torch.argmax(values).item()

    def set_param(self, avg_reward):
        pass

def get_action_selector(action_selector_name):
    if action_selector_name == 'softmax':
        action_selector = SoftmaxSelector(T=T)
    elif action_selector_name == 'epsilon-greedy':
        action_selector = DecayingEpsilonGreedySelector(decay_every=DECAY_EVERY, epsilon_max=EPSILON_INIT,
                              epsilon_decay=EPSILON_DECAY, epsilon_min=EPSILON_MIN)
    elif action_selector_name == 'rb-softmax':
        action_selector = RewardBasedSoftmaxSelector(min_T=MIN_T, max_T=MAX_T)
    elif action_selector_name == 'rb-epsilon-greedy':
        action_selector = RewardBasedEpsilonGreedySelector(epsilon_max=EPSILON_INIT, epsilon_min=EPSILON_MIN)
    elif action_selector_name == 'Greedy':
        return GreedySelector()
    return action_selector