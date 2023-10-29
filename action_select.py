import numpy as np
import torch.nn.functional as F
from parameters import DECAY_EVERY, EPSILON_DECAY, EPSILON_INIT, EPSILON_MIN, T

class SoftmaxSelector:
    def __init__(self, action_size, T=1):
        self.T = T
        self.action_size = action_size

    def select(self, q_values):
        probs = F.softmax(q_values * self.T, dim=1)
        action = probs.multinomial(num_samples=1)
        return int(action.data[0,0])

    def get_param(self):
        return self.T


class EpsilonGreedySelector:
    def __init__(self, action_size, decay_every, epsilon_decay=0.9, epsilon_init=1, epsilon_min=0):
        self.epsilon = epsilon_init
        self.action_size = action_size
        self.decay_every = decay_every
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.timestep = 0

    def select(self, q_values):
        if np.random.uniform() < self.epsilon:
            result = np.random.choice(range(self.action_size))  # Random action (left or right).
        else:
            result = int(np.argmax(q_values))  # Greedy action for state
        self.timestep += 1
        self.decaying_epsilon()
        return int(result)

    def decaying_epsilon(self):
        if (not self.timestep % self.decay_every):
            self.epsilon *= self.epsilon_decay
            self.epsilon = max(self.epsilon_min, self.epsilon)

    def get_param(self):
        return self.epsilon


def get_action_selector(action_selector_name, action_size):
    if action_selector_name == 'softmax':
        action_selector = SoftmaxSelector(action_size=action_size, T=T)
    elif action_selector_name == 'epsilon-greedy':
        action_selector = EpsilonGreedySelector(action_size=action_size, decay_every=DECAY_EVERY, epsilon_init=EPSILON_INIT,
                              epsilon_decay=EPSILON_DECAY, epsilon_min=EPSILON_MIN)
    return action_selector