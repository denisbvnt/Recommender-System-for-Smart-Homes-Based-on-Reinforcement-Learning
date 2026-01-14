import copy
import random
from collections import deque, namedtuple

import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from ast import literal_eval
from parameters import DEVICE, PRIMARY_STATES
from sklearn.preprocessing import LabelEncoder


class DQN(nn.Module):
    """Dense neural network class."""
    def __init__(self, state_size, seed, fc1_unit=64, fc2_unit=128, fc3_unit=64):
        super(DQN, self).__init__()
        self.action_size = 1
        self.seed = torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, fc1_unit, device=torch.device(DEVICE))
        self.fc2 = nn.Linear(fc1_unit, fc2_unit, device=torch.device(DEVICE))
        self.fc3 = nn.Linear(fc2_unit, fc3_unit, device=torch.device(DEVICE))
        self.out = nn.Linear(fc3_unit, self.action_size, device=torch.device(DEVICE))

    def forward(self, states):
        """Forward pass."""
        x = F.relu(self.fc1(states))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.out(x)

    def update_output_layer(self, unique_states):
        if self.action_size != len(unique_states):
            self.action_size = len(unique_states)
            last_params = self.out.parameters()
            self.out = nn.Linear(self.fc3.out_features, self.action_size, device=torch.device(DEVICE))
            for last_param, current_param in zip(last_params, self.out.parameters()):
                for last, current in zip(last_param, current_param):
                    current.data.copy_(last.data)


class ReplayBuffer:
    """Experience replay buffer that samples uniformly."""
    def __init__(self, buffer_size, batch_size, experience_type):
        """Initializes the buffer."""
        self.buffer = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.device = DEVICE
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


class StateEncoder:
    def __init__(self):
        self.encoding_dict = {}
        self.decoding_dict = {}
        self.to_encode = []

    def encode(self, state):
        self.to_encode = pd.DataFrame([state.to_dict()]).select_dtypes([object, bool]).columns.tolist()
        state = state.to_dict()
        for device in self.to_encode:
            if device not in self.encoding_dict.keys():
                self.encoding_dict[device] = {}
            if str(state[device]) not in self.encoding_dict[device].keys():
                if len(self.encoding_dict[device]) > 0:
                    self.encoding_dict[device][str(state[device])] = max(self.encoding_dict[device].values()) + 1
                else:
                    self.encoding_dict[device][str(state[device])] = 0
            state[device] = self.encoding_dict[device][str(state[device])]
        return state

    def decode(self, state):
        for device in self.to_encode:
            # print(device, state[device])
            self.decoding_dict[device] = self.encoding_dict[device].__class__(map(reversed, self.encoding_dict[device].items()))
            state[device] = literal_eval(self.decoding_dict[device][state[device]])
        return pd.DataFrame([state])


class ClassicStateEncoder:
    def __init__(self):
        self.to_encode = []
        self.device_dict = {}

    def fit(self, data):
        historic = data.copy()
        self.to_encode = historic.select_dtypes([object, bool]).columns.tolist()
        for device in self.to_encode:
            self.device_dict[device] = LabelEncoder()
            self.device_dict[device].fit(historic[device])

    def encode(self, data):
        historic = data.copy()
        for device in self.to_encode:
            historic[device] = self.device_dict[device].transform(historic[device])
        return historic

    def decode(self, data):
        historic = data.copy()
        for device in self.to_encode:
            historic[device] = self.device_dict[device].inverse_transform(historic[device])
        return historic


# class CorrelationClustering:
#     def __init__(self, actuators_list, sensors_list, max_actuators):
#         self.correlation_matrix = pd.DataFrame()
#         self.is_fitted = False
#         self.last_observation = None
#         self.device_list = actuators_list + sensors_list
#         self.actuators_list = actuators_list
#         self.max_actuators = max_actuators
#
#     def fit(self, data):
#         new_data = self.data_treatment(data.copy())
#         time_interval_column = [column for column in new_data.columns if 'time' in column][0]
#         new_data = new_data.groupby(time_interval_column).mean().corr().abs()
#         new_data.fillna(0, inplace=True)
#         self.correlation_matrix = new_data
#         self.is_fitted = True
#
#     @staticmethod
#     def data_treatment(data):
#         columns_to_treat = data.select_dtypes([object]).columns.tolist()
#         for column in columns_to_treat:
#             data[column] = data[column].apply(lambda x: eval(x)['status'])
#             data[column] = data[column].apply(lambda items: [1 if item['value'] == 'ON' else 0
#                                                              for item in items
#                                                              if item['code'] in PRIMARY_STATES][0])
#         return data
#
#     def wakeup_devices(self, new_observation):
#         to_wakeup_devices = []
#         if self.is_fitted and self.last_observation is not None:
#             for device in self.device_list:
#                 if self.last_observation[device] != new_observation[device]:
#                     to_wakeup_devices.extend(self.correlation_matrix[device]
#                                              .sort_values(ascending=False)[self.actuators_list]
#                                              [1:self.max_actuators+1].index.tolist())
#             self.last_observation = new_observation
#             return list(set(to_wakeup_devices))
#         else:
#             self.last_observation = new_observation
#             return self.actuators_list

