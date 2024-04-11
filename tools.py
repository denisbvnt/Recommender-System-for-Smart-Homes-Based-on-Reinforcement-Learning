import random
from collections import deque, namedtuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from parameters import DEVICE


class DQN(nn.Module):
    """Dense neural network class."""
    def __init__(self, state_size, action_size, seed, fc1_unit=64, fc2_unit=128, fc3_unit=64):
        super(DQN, self).__init__()
        self.seed = torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, fc1_unit)
        self.fc2 = nn.Linear(fc1_unit, fc2_unit)
        self.fc3 = nn.Linear(fc2_unit, fc3_unit)
        self.out = nn.Linear(fc3_unit, action_size)

    def forward(self, states):
        """Forward pass."""
        x = F.relu(self.fc1(states))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.out(x)

class ReplayBuffer:
    """Experience replay buffer that samples uniformly."""
    def __init__(self, buffer_size, batch_size, experience_type, device='cpu'):
        """Initializes the buffer."""
        self.buffer = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.device = device
        self.experience_type = experience_type
        self.experiences = namedtuple('Experience', field_names=['state',
                                                               'action',
                                                               'reward',
                                                               'next_state'])

    def add(self, state, action, reward, next_state):
        exp = self.experiences(state, action, reward, next_state)
        self.buffer.append(exp)

    def __len__(self):
        return len(self.buffer)

    def sample(self):
        if self.experience_type == 'random':
            experiences = random.sample(self.buffer, k=self.batch_size)
        elif self.experience_type == 'last':
            experiences = list(self.buffer)[-self.batch_size:]
        states = torch.from_numpy(np.vstack([e.state for e in experiences if e is not None])).float().to(DEVICE)
        actions = torch.from_numpy(np.vstack([e.action for e in experiences if e is not None])).long().to(DEVICE)
        rewards = torch.from_numpy(np.vstack([e.reward for e in experiences if e is not None])).float().to(DEVICE)
        next_states = torch.from_numpy(np.vstack([e.next_state for e in experiences if e is not None])).float().to(DEVICE)
        return (states, actions, rewards, next_states)

#TODO Criar o codificador de estados
# Entrada pro encode {dev1: {switch: ON, intensity:1000}, dev2: {switch: OFF, intensity:1000}}
# Entrada pro decode {dev1: 0, dev2: 1}
# Estrutura do encodador {dev1: {{switch: ON, intensity:1000}: 0}, dev2: {{switch: OFF, intensity:1000}: 1}}
class StateEncoder:
    def __init__(self):
        self.encoding_dict = {}
        self.decoding_dict = {}

    def encode(self, state):
        state = state.to_dict(orient='records')[0]
        for device in state.keys():
            if device not in self.encoding_dict.keys():
                self.encoding_dict[device] = {}
            if state[device] not in self.encoding_dict[device]:
                if len(self.encoding_dict[device]) > 0:
                    self.encoding_dict[device][str(state[device])] = max(self.encoding_dict[device].values()) + 1
                else:
                    self.encoding_dict[device][str(state[device])] = 0
            state[device] = self.encoding_dict[device][str(state[device])]
        return pd.DataFrame([state])

    def decode(self, state):
        state = state.to_dict(orient='records')[0]
        for device in state.keys():
            self.decoding_dict[device] = self.encoding_dict[device].__class__(map(reversed, self.encoding_dict[device].items()))
            state[device] = self.decoding_dict[device][state[device]]
        return pd.DataFrame([state])
