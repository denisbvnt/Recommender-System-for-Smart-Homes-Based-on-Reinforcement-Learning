import torch

# Random Search
ALGORITHMS = ['DQN']
ACTION_SELECTORS = ['softmax', 'epsilon-greedy', 'rb-softmax', 'rb-epsilon-greedy']
SECS_TO_REC = [None, 1, 60, 300]

# Fix params
LEARNING_RATE = 1e-4
DISCOUNT = 0.9
TAU = 1e-3
DEVICE = 'cpu'
INTERVAL_TIME_MINUTES = 10
SINCOS = False

# Epsilon-greedy or Reward-based-epsilon-greedy
EPSILON_DECAY = 0.9
EPSILON_INIT = 1
EPSILON_MIN = 0
DECAY_EVERY = 10 #Epsilon decai a cada n timestemps

# Softmax
T = 100

# Reward-based-softmax
MIN_T = 1
MAX_T = 200
