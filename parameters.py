import torch

# Random Search
ACTION_SELECTOR = 'rb-epsilon-greedy' #['softmax', 'epsilon-greedy', 'rb-softmax' e 'rb-epsilon-greedy']
SECS_TO_REC = None # If None, the recommendations will be only reactives [None, 1, 60, 300]
# 2 Algoritmos de AR


LEARNING_RATE = 1e-4
DISCOUNT = 0.9
TAU = 1e-3
DEVICE = 'cpu'
INTERVAL_TIME_MINUTES = 10
SINCOS = False

# Dependent variables
BUFFER_SIZE = 1000 if SECS_TO_REC is None else 7 * 86400 // SECS_TO_REC
UPDATE_EVERY = 10 if SECS_TO_REC is None else 3600 // SECS_TO_REC
BATCH_SIZE = 60 if SECS_TO_REC is None else 24 * 3600 // SECS_TO_REC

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
