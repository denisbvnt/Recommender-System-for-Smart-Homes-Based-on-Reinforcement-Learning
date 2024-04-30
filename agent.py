import torch
import random
import torch.nn as nn
import numpy as np

from copy import deepcopy
from torch.autograd import Variable

from action_select import get_action_selector
from tools import DQN, ReplayBuffer
from parameters import LEARNING_RATE, DISCOUNT, TAU, DEVICE, UPDATE_FREQUENCE_MAX, BATCH_SIZE, BUFFER_SIZE, UPDATE_MODE

#TODO Estado será codificado ao ser recebido pelos agentes e decodificado na saída do agente
class DQNAgent:
    '''
    Deep Q-Network Agent
    '''
    def __init__(self, dev_id, state_size, action_size, seed, action_selector, experience_type, update_mode):
        self.action_selector = action_selector
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random.seed(seed)
        self.local_nn = DQN(state_size, action_size, seed).to(DEVICE)
        self.target_nn = DQN(state_size, action_size, seed).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.local_nn.parameters(), lr=LEARNING_RATE)
        self.batch_size = BATCH_SIZE
        self.memory = ReplayBuffer(BUFFER_SIZE, BATCH_SIZE, experience_type)
        self.update_mode = update_mode
        self.update_frequence = UPDATE_FREQUENCE_MAX
        self.timestep = 0
        self.reward_avg = 0
        self.dev_id = dev_id
        self.unique_states = []

    def step(self, observation, action, reward, next_state):
        """Perform a training iteration on a batch of data sampled from the experience
        replay buffer.
        """
        if observation[self.dev_id] not in self.unique_states:
            self.unique_states.append(observation[self.dev_id])
            self.local_nn.update_output_layer(self.unique_states)
            self.target_nn.update_output_layer(self.unique_states)

        state = np.array(list(observation.values()))
        self.memory.add(state, action, reward, next_state)
        self.timestep += 1

        self.reward_avg += (1 / self.timestep) * (reward - self.reward_avg)

        if self.timestep % self.update_frequence == 0:
            if len(self.memory) > self.batch_size:
                experiences = self.memory.sample()
                self.learn(experiences)

    def act(self, state):
        """Take random action with probability epsilon, else take best action."""
        state = torch.from_numpy(np.expand_dims(state, axis=0)).to(DEVICE)
        self.local_nn.eval()
        with torch.no_grad():
            qs = self.local_nn(state)
        action = self.action_selector.select(qs)
        self.local_nn.train()
        return action

    def learn(self, experiences):
        states, actions, rewards, next_states = experiences
        loss_function = nn.MSELoss()

        self.local_nn.train()
        self.target_nn.eval()

        qs = self.local_nn(states).gather(1, actions)
        with torch.no_grad():
            max_next_qs = self.target_nn(next_states).detach().max(1)[0].unsqueeze(1)

        target = rewards + DISCOUNT * max_next_qs
        loss = loss_function(qs, target)
        self.optimizer.zero_grad()
        loss.backward(retain_graph=True)
        self.optimizer.step()
        self.soft_update(TAU)

    def set_update_frequence(self, avg_reward):
        # Variation between 1 and 10
        if self.update_mode == 'dynamic':
            self.update_frequence = int(max(1, round(((self.update_frequence**(1/2)) * (1 - abs(avg_reward)))**2)))

    def soft_update(self, tau):
        for target_param, local_param in zip(self.target_nn.parameters(), self.local_nn.parameters()):
            target_param.data.copy_(tau*local_param.data + (1-tau)*target_param.data)



class DifferentialSemigradientNstepSarsa:
    '''
    Differential Semi-gradient n-step SARSA Agent
    '''
    def __init__(self, dev_id, n, state_size, action_size, seed, action_selector):
        self.n = n
        self.action_selector = action_selector
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random.seed(seed)
        self.local_nn = DQN(state_size, action_size, seed).to(DEVICE)
        self.update_frequence = None
        self.optimizer = torch.optim.Adam(self.local_nn.parameters(), lr=LEARNING_RATE)
        self.memory = ReplayBuffer(buffer_size=self.n, batch_size=self.n, experience_type='last')
        self.timestep = 0
        self.reward_avg = 0
        self.dev_id = dev_id
        self.unique_states = []

    def step(self, observation, action, reward, next_state):
        if observation[self.dev_id] not in self.unique_states:
            self.unique_states.append(observation[self.dev_id])
            self.local_nn.update_output_layer(self.unique_states)

        state = np.array(list(observation.values()))
        self.memory.add(state, action, reward, next_state)
        self.timestep += 1
        T = self.timestep - self.n + 1
        if T >= 0:
            experiences = self.memory.sample()
            self.learn(experiences)

    def act(self, state):
        """Take random action with probability epsilon, else take best action."""
        state = torch.from_numpy(np.expand_dims(state, axis=0)).to(DEVICE)
        self.local_nn.eval()
        with torch.no_grad():
            qs = self.local_nn(state)
        action = self.action_selector.select(qs)
        self.local_nn.train()
        return action

    def learn(self, experiences):
        states, actions, rewards, _ = experiences
        loss_function = nn.MSELoss()

        self.local_nn.train()
        q = self.local_nn(states[-1])[actions[-1]]

        self.local_nn.eval()
        with torch.no_grad():
            q_tpn = q.clone().detach().requires_grad_(False)
            q_t = self.local_nn(states[0])[actions[0]]
            G = sum([(reward - self.reward_avg) for reward in rewards])
            delta = G + q_tpn - q_t

        self.local_nn.train()
        self.reward_avg += (1 / self.timestep) * delta
        loss = loss_function(q, delta)
        self.optimizer.zero_grad()
        loss.backward(retain_graph=True)
        self.optimizer.step()

    def set_update_frequence(self, avg_reward):
        pass


def create_agents(alg_name, state_size, actuators_action_space, **params):
    if alg_name == 'DQN':
        agents = {
            actuator: DQNAgent(
                dev_id=actuator, state_size=state_size, action_size=len(action_space), seed=params['seed'],
                action_selector=get_action_selector(params['action_selector_name'], len(action_space)),
                experience_type=params['experience_type'], update_mode=params['update_mode']
            )
            for actuator, action_space in actuators_action_space.items()
        }
    elif alg_name == 'Differential Semi-gradient n-step SARSA':
        agents = {
            actuator: DifferentialSemigradientNstepSarsa(
                dev_id=actuator, n=params['n'], state_size=state_size, action_size=len(action_space),
                seed=params['seed'],
                action_selector=get_action_selector(params['action_selector_name'], len(action_space))
            )
            for actuator, action_space in actuators_action_space.items()
        }
    return agents