from datetime import datetime, timedelta

import pandas as pd
import torch
import random
import time
import torch.nn as nn
import numpy as np

from copy import deepcopy
from torch.autograd import Variable

from action_select import get_action_selector
from tools import DQN, ReplayBuffer
from parameters import DEVICE, UPDATE_FREQUENCE_MAX, BATCH_SIZE, BUFFER_SIZE, \
    USE_WALL, SECS_IN_WALL, MAX_N, TAU


# TODO: Faz sentido salvar uma ação diferente da que foi realizada?


class Agent:
    local_nn = None
    dev_id = None
    action_selector = None
    recommendation_list = []
    recommendation_wall = {}
    unique_actions_dict = {}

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

    def recommend(self, state, initial_observation, environment):
        start = time.time()
        actuator_id = environment.activated_actuator
        previous_observation = environment.observation.copy()

        action = self.act(state)
        recommendations = previous_observation.copy()
        recommendations[actuator_id] = action

        decoded_previous_observation = environment.encoder.decode(previous_observation.copy())
        decoded_recommendations = environment.encoder.decode(recommendations.copy())

        decoded_previous_actuator_state = {item['code']: item['value'] for item in decoded_previous_observation[actuator_id].values[0]['status']}
        decoded_recommended_state = {item['code']: item['value'] for item in decoded_recommendations[actuator_id].values[0]['status']}
        result = []
        for code in decoded_recommended_state.keys():
            if decoded_recommended_state[code] != decoded_previous_actuator_state[code]:
                result.append({'code': code, 'value': decoded_recommended_state[code]})
        self.recommendation_list = result
        if USE_WALL and len(self.recommendation_list) > 0:
            self.wall(environment.current_timestamp)

        if len(self.recommendation_list) > 0:
            decoded_previous_observation = decoded_previous_observation.squeeze()
            recommendation_dict = {item['code']: item['value'] for item in self.recommendation_list}
            for code in recommendation_dict.keys():
                decoded_previous_actuator_state[code] = recommendation_dict[code]
            definitive_action = {'status': [{'code': code, 'value': value} for code, value in decoded_previous_actuator_state.items()]}
            decoded_previous_observation[actuator_id] = definitive_action
            definitive_action = environment.encoder.encode(decoded_previous_observation.copy())[actuator_id]
            environment.step(definitive_action)
            recommended_state = environment.step(definitive_action, initial_observation.copy()).copy()
        else:
            recommended_state = state
        self.rec_runtime = time.time() - start
        return action, recommended_state

    def wall(self, current_timestamp):
        if len(self.recommendation_list) > 0:
            for recommendation in self.recommendation_list:
                code = recommendation['code']
                value = recommendation['value']
                self.clear_wall(code=code, value=value, current_timestamp=current_timestamp)

                if code not in self.recommendation_wall.keys():
                    self.unique_actions_dict[code] = set()
                    self.unique_actions_dict[code].add(value)
                    self.recommendation_wall[code] = {
                        value: {
                            'timestamp': str(current_timestamp),
                            'n': 0
                        }
                    }
                else:
                    self.unique_actions_dict[code].add(value)
                    if value in self.recommendation_wall[code]:
                        n = self.recommendation_wall[code][value]['n']
                        if n < MAX_N:
                            self.recommendation_wall[code][value]['n'] += 1
                        self.recommendation_list.remove({
                            'code': code,
                            'value': value
                        })
                    else:
                        if len(self.recommendation_wall[code]) + 1 >= (0.75 * len(self.unique_actions_dict[code])):
                            self.recommendation_wall[code].clear()

                        self.recommendation_wall[code][value] = {
                            'timestamp': str(current_timestamp),
                            'n': 0
                        }
            if len(self.recommendation_list) > 0:
                return True
            else:
                return False
        else:
            return False

    def clear_wall(self, code, value, current_timestamp):
        codes_in_wall = list(self.recommendation_wall.keys())
        if code in codes_in_wall:
            values_in_wall = list(self.recommendation_wall[code].keys())
            if value in values_in_wall:
                n = int(self.recommendation_wall[code][value]['n'])
                timestamp = self.recommendation_wall[code][value]['timestamp']
                delete_in = datetime.strptime(timestamp, '%Y-%m-%d %H:%M:%S.%f') + timedelta(seconds=SECS_IN_WALL * (2 ** n))
                if current_timestamp >= delete_in:
                    self.recommendation_wall[code].pop(value)
                    if len(self.recommendation_wall[code]) == 0:
                        self.recommendation_wall.pop(code)

class DQNAgent(Agent):
    '''
    Deep Q-Network Agent
    '''
    def __init__(self, dev_id, state_size, seed, action_selector, experience_type, lr, discount):
        self.action_selector = action_selector
        self.state_size = state_size
        self.seed = random.seed(seed)
        self.local_nn = DQN(state_size, seed).to(DEVICE)
        self.target_nn = DQN(state_size, seed).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.local_nn.parameters(), lr=lr)
        self.batch_size = BATCH_SIZE
        self.memory = ReplayBuffer(BUFFER_SIZE, BATCH_SIZE, experience_type)
        self.update_frequence = UPDATE_FREQUENCE_MAX
        self.timestep = 0
        self.reward_avg = 0
        self.dev_id = dev_id
        self.unique_states = []
        self.discount = discount
        self.train_runtime = None
        self.rec_runtime = None

    def step(self, observation, action, reward, next_state):
        """Perform a training iteration on a batch of data sampled from the experience
        replay buffer.
        """
        if observation[self.dev_id] not in self.unique_states:
            self.unique_states.append(observation[self.dev_id])
            self.local_nn.update_output_layer(self.unique_states)
            self.target_nn.update_output_layer(self.unique_states)
        # if action not in self.unique_states:
        #     self.unique_states.append(action)
        #     print(f'{self.dev_id} = {self.unique_states}')
        #     self.local_nn.update_output_layer(self.unique_states)
        #     self.target_nn.update_output_layer(self.unique_states)

        state = np.array(list(observation.values()))
        self.memory.add(state, action, reward, next_state)
        self.timestep += 1

        self.reward_avg += (1 / self.timestep) * (reward - self.reward_avg)

        if self.timestep % self.update_frequence == 0:
            if len(self.memory) > self.batch_size:
                experiences = self.memory.sample()
                start = time.time()
                self.learn(experiences)
                self.train_runtime = time.time() - start

    def learn(self, experiences):
        states, actions, rewards, next_states = experiences
        loss_function = nn.MSELoss()

        self.local_nn.train()
        self.target_nn.eval()

        qs = self.local_nn(states).gather(1, actions)
        with torch.no_grad():
            max_next_qs = self.target_nn(next_states).detach().max(1)[0].unsqueeze(1)

        target = rewards + self.discount * max_next_qs
        loss = loss_function(qs, target)
        self.optimizer.zero_grad()
        loss.backward(retain_graph=True)
        self.optimizer.step()
        self.soft_update()

    # def set_update_frequence(self, avg_reward):
    #     # Variation between 1 and 10
    #     if self.update_mode == 'dynamic':
    #         self.update_frequence = int(max(1, round(((self.update_frequence ** (1 / 2)) * avg_reward) ** 2)))
    #     # if self.last_reward and self.update_mode == 'dynamic' and avg_reward != self.last_reward:
    #     #     self.update_frequence = max(1, round(int(self.update_frequence / (avg_reward / self.last_reward))))
    #     # self.last_reward = avg_reward

    def soft_update(self):
        for target_param, local_param in zip(self.target_nn.parameters(), self.local_nn.parameters()):
            target_param.data.copy_(TAU*local_param.data + (1-TAU)*target_param.data)



class DifferentialSemigradientNstepSarsa(Agent):
    '''
    Differential Semi-gradient n-step SARSA Agent
    '''
    def __init__(self, dev_id, n, state_size, seed, action_selector, lr):
        self.n = n
        self.action_selector = action_selector
        self.state_size = state_size
        self.seed = random.seed(seed)
        self.local_nn = DQN(state_size, seed).to(DEVICE)
        self.update_frequence = None
        self.optimizer = torch.optim.Adam(self.local_nn.parameters(), lr=lr)
        self.memory = ReplayBuffer(buffer_size=self.n, batch_size=self.n, experience_type='last')
        self.timestep = 0
        self.reward_avg = 0
        self.dev_id = dev_id
        self.unique_states = []
        self.train_runtime = None
        self.rec_runtime = None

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
            start = time.time()
            self.learn(experiences)
            self.train_runtime = time.time() - start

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

import torch.nn.functional as F
from torch.distributions import Categorical


class PPOAgent(Agent):
    def __init__(self, dev_id, state_size, seed, lr, discount, eps_clip=0.2, k_epochs=4):
        self.dev_id = dev_id
        self.state_size = state_size
        self.discount = discount
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs

        # Actor: Rede que decide a ação
        self.local_nn = DQN(state_size, seed).to(DEVICE)
        # Critic: Rede que estima o valor V(s)
        self.critic_nn = DQN(state_size, seed).to(DEVICE)

        self.optimizer = torch.optim.Adam([
            {'params': self.local_nn.parameters(), 'lr': lr},
            {'params': self.critic_nn.parameters(), 'lr': lr}
        ])

        # Política antiga para o cálculo do ratio
        self.policy_old = DQN(state_size, seed).to(DEVICE)
        self.policy_old.load_state_dict(self.local_nn.state_dict())

        # Buffer para trajetórias
        self.states, self.actions, self.logprobs, self.rewards = [], [], [], []

        self.timestep = 0
        self.unique_states = []
        self.train_runtime = None

    def act(self, state):
        state = torch.from_numpy(np.expand_dims(state, axis=0)).float().to(DEVICE)
        self.policy_old.eval()
        with torch.no_grad():
            logits = self.policy_old(state)
            probs = F.softmax(logits, dim=-1)
            dist = Categorical(probs)
            action = dist.sample()
            logprob = dist.log_prob(action)

        # Armazena o logprob da ação tomada para usar no step/learn
        self.last_logprob = logprob.detach()
        return action.item()

    def step(self, observation, action, reward, next_state):
        # Atualização dinâmica de camadas (conforme seu padrão)
        if observation[self.dev_id] not in self.unique_states:
            self.unique_states.append(observation[self.dev_id])
            for model in [self.local_nn, self.critic_nn, self.policy_old]:
                model.update_output_layer(self.unique_states)

        # Converte o estado atual (dicionário para array) em tensor
        state_tensor = torch.tensor(np.array(list(observation.values())), dtype=torch.float)

        # Salva na memória temporária
        self.states.append(state_tensor)
        self.actions.append(torch.tensor(action))
        self.rewards.append(torch.tensor(reward, dtype=torch.float))
        self.logprobs.append(self.last_logprob)

        self.timestep += 1

        # Treina quando atingir o tamanho do batch
        if self.timestep % BATCH_SIZE == 0:
            start = time.time()
            self.learn()
            self.train_runtime = time.time() - start
            self.clear_buffer()

    def learn(self):
        # 1. Preparar Tensores (Garantir que lp_old e actions sejam 1D)
        old_states = torch.stack(self.states).to(DEVICE).detach()
        old_actions = torch.stack(self.actions).to(DEVICE).detach().squeeze()  # [BATCH]
        old_logprobs = torch.stack(self.logprobs).to(DEVICE).detach().squeeze()  # [BATCH]

        # 2. Calcular Retornos Acumulados (Rewards-to-go)
        discounted_rewards = []
        r_sum = 0
        for r in reversed(self.rewards):
            r_sum = r + (self.discount * r_sum)
            discounted_rewards.insert(0, r_sum)

        # Normalização dos retornos para estabilidade
        rtns = torch.tensor(discounted_rewards, dtype=torch.float).to(DEVICE)
        rtns = (rtns - rtns.mean()) / (rtns.std() + 1e-5)

        # 3. K-Epochs de Otimização
        for _ in range(self.k_epochs):
            # Avaliar novas probabilidades e valores
            self.local_nn.train()
            self.critic_nn.train()

            # Actor: Logits -> Probs -> LogProb
            logits = self.local_nn(old_states)
            probs = F.softmax(logits, dim=-1)
            dist = Categorical(probs)
            new_logprobs = dist.log_prob(old_actions)  # Saída deve ser [BATCH]
            entropy = dist.entropy()

            # Critic: Valor do estado (V_s)
            # Como sua DQN pode retornar múltiplos valores, pegamos o max ou média
            # O ideal é que o Critic retorne apenas 1 valor por estado.
            V_s = self.critic_nn(old_states).max(dim=1)[0]  # [BATCH]

            # 4. Cálculo do Ratio e Vantagem
            # Ambas as partes devem ter a mesma dimensão [BATCH]
            ratios = torch.exp(new_logprobs - old_logprobs)
            advantages = rtns - V_s.detach()

            # 5. Surrogate Loss (Clipping)
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            # Loss Combinada: -Policy + Value - Entropy
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = F.mse_loss(V_s, rtns)

            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy.mean()

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        # Sincroniza política antiga
        self.policy_old.load_state_dict(self.local_nn.state_dict())

    def clear_buffer(self):
        self.states, self.actions, self.logprobs, self.rewards = [], [], [], []


def create_agents(alg_name, state_size, actuators_list, **params):
    if alg_name == 'DQN':
        agents = {
            actuator: DQNAgent(
                dev_id=actuator, state_size=state_size, seed=params['seed'],
                action_selector=get_action_selector(params['action_selector_name']),
                experience_type=params['experience_type'], lr=params['lr'], discount=params['discount']
            )
            for actuator in actuators_list
        }
    elif alg_name == 'Differential Semi-gradient n-step SARSA':
        agents = {
            actuator: DifferentialSemigradientNstepSarsa(
                dev_id=actuator, n=params['n'], state_size=state_size,
                seed=params['seed'],
                action_selector=get_action_selector(params['action_selector_name']), lr=params['lr']
            )
            for actuator in actuators_list
        }
    elif alg_name == 'PPO':
        agents = {
            actuator: PPOAgent(
                dev_id=actuator,
                state_size=state_size,
                seed=params['seed'],
                lr=params.get('lr', 0.0003),
                discount=params.get('discount', 0.99),
                eps_clip=params.get('eps_clip', 0.2),  # Parâmetro de clipping do PPO
                k_epochs=params.get('k_epochs', 4)  # Quantas vezes treinar no mesmo batch
            )
            for actuator in actuators_list
        }
    return agents