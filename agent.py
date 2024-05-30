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


class Agent:
    local_nn = None
    action_selector = None
    recommendation_wall = {}

    def step(self, observation, action, reward, next_state):
        pass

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
        pass

    def set_update_frequence(self, avg_reward):
        pass

    def wall(self, recommendation):
        pass
        # Decoda a última observação e a recomendação
        # Verifica diferença do recomendado para a última observação
        # Se a quantidade de recomendações que sobrarem for > 0
        #   - Verifica os valores únicos para cada estado específico
        #   - busca max_n
        #   - busca sec_in_wall

        # Para cada recomendação na lista derecomendações
        #   - recupera code
        #   - recupera value
        #   timestamp = datetime.now()

        # self.clear_wall(code=code, value=value_str)

        # if code not in self.wall_recommendation.keys():
        #     self.wall_recommendation[code] = {
        #         value_str: {
        #             'timestamp': str(timestamp),
        #             'n': 0
        #         }
        #     }
        # else:
        #     if value_str in self.wall_recommendation[code]:
        #         n = self.wall_recommendation[code][value_str]['n']
        #         if n < max_n:
        #             self.wall_recommendation[code][value_str]['n'] += 1
        #         self.recommendation_list.remove({
        #             'code': code,
        #             'value': value
        #         })
        #     else:
        #         if len(self.wall_recommendation[code]) + 1 >= (0.75 * unique_actions_dict[code]):
        #             self.wall_recommendation[code].clear()
        #
        #         self.wall_recommendation[code][value_str] = {
        #             'timestamp': str(timestamp),
        #             'n': 0
        #         }
        #     if len(self.recommendation_list) > 0:
        #         return True
        #     else:
        #         return False
        # else:
        #     return False

    def clear_wall(self, code, value):
        pass
        # codes_in_wall = self.wall_recommendation.keys()
        # values_in_wall = self.wall_recommendation[code].keys()
        # if code in codes_in_wall and value in values_in_wall:
        #     log.debug('2' * 100)
        #     sec = int(getattr(settings, "SECONDS_IN_WALL"))
        #     n = int(self.wall_recommendation[code][value]['n'])
        #     timestamp = self.wall_recommendation[code][value]['timestamp']
        #     delete_in = datetime.strptime(timestamp, '%Y-%m-%d %H:%M:%S.%f') + timedelta(seconds=sec * (2 ** n))
        #     now = datetime.now()
        #     log.debug(f'NOW: {now} | DELETE: {delete_in}')
        #     if now >= delete_in:
        #         log.debug(F'delete value {value}')
        #         self.wall_recommendation[code].pop(value)
        #         if len(self.wall_recommendation[code]) == 0:
        #             log.debug(F'delete code {code}')
        #             self.wall_recommendation.pop(code)


class DQNAgent(Agent):
    '''
    Deep Q-Network Agent
    '''
    def __init__(self, dev_id, state_size, seed, action_selector, experience_type, update_mode):
        self.action_selector = action_selector
        self.state_size = state_size
        self.seed = random.seed(seed)
        self.local_nn = DQN(state_size, seed).to(DEVICE)
        self.target_nn = DQN(state_size, seed).to(DEVICE)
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



class DifferentialSemigradientNstepSarsa(Agent):
    '''
    Differential Semi-gradient n-step SARSA Agent
    '''
    def __init__(self, dev_id, n, state_size, seed, action_selector):
        self.n = n
        self.action_selector = action_selector
        self.state_size = state_size
        self.seed = random.seed(seed)
        self.local_nn = DQN(state_size, seed).to(DEVICE)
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


def create_agents(alg_name, state_size, actuators_list, **params):
    if alg_name == 'DQN':
        agents = {
            actuator: DQNAgent(
                dev_id=actuator, state_size=state_size, seed=params['seed'],
                action_selector=get_action_selector(params['action_selector_name']),
                experience_type=params['experience_type'], update_mode=params['update_mode']
            )
            for actuator in actuators_list
        }
    elif alg_name == 'Differential Semi-gradient n-step SARSA':
        agents = {
            actuator: DifferentialSemigradientNstepSarsa(
                dev_id=actuator, n=params['n'], state_size=state_size,
                seed=params['seed'],
                action_selector=get_action_selector(params['action_selector_name'])
            )
            for actuator in actuators_list
        }
    return agents