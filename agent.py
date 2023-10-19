from collections import namedtuple, deque
import torch
import random
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from components import DQN, ReplayBuffer
from parameters import BUFFER_SIZE, BATCH_SIZE, LEARNING_RATE, UPDATE_EVERY, DISCOUNT, TAU, DEVICE

class DQNAgent():
    def __init__(self, state_size, action_size, seed, action_selector):
        self.action_selector = action_selector
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random.seed(seed)
        self.local_nn = DQN(state_size, action_size, seed).to(DEVICE)
        self.target_nn = DQN(state_size, action_size, seed).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.local_nn.parameters(), lr=LEARNING_RATE)
        self.memory = ReplayBuffer(BUFFER_SIZE, BATCH_SIZE)
        self.timestep = 0
        self.reward_avg = 0

    def step(self, state, action, reward, next_state):
        """Perform a training iteration on a batch of data sampled from the experience
        replay buffer.
        """
        self.memory.add(state, action, reward, next_state)
        self.timestep += 1

        self.reward_avg += (1/(self.timestep)) * (reward - self.reward_avg)

        if self.timestep % UPDATE_EVERY == 0:
            if len(self.memory) > BATCH_SIZE:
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

    def soft_update(self, tau):
        for target_param, local_param in zip(self.target_nn.parameters(), self.local_nn.parameters()):
            target_param.data.copy_(tau*local_param.data + (1-tau)*target_param.data)
