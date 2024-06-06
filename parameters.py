# Devices variables
PRIMARY_STATES = ['switch', 'switch_1', 'presence_state', 'switch_led',
                  'doorcontact_state', 'switch_power']

# Aggregation
USE_DEVICE_AGGREGATION = False
AGGREGATION_DAYS = 7
MAX_ACTUATORS = 5

# Recommendation Wall
USE_WALL = True
MAX_N = 5
SECS_IN_WALL = 30 * 60

# Random Search
# Global
ALGORITHMS = ['DQN', 'Differential Semi-gradient n-step SARSA'] #Used algorithm
ACTION_SELECTORS = ['epsilon-greedy', 'softmax', 'rb-epsilon-greedy', 'rb-softmax'] # ['epsilon-greedy', 'rb-epsilon-greedy']Used action selector
SECS_TO_REC = None #Used recommendation type and time

# Only DQN
EXPERIENCE_TYPES = ['last', 'random'] #Used batch of experiences to train
BUFFER_SIZE = 1000
BATCH_SIZE = 100
UPDATE_MODE = ['fix', 'dynamic']
UPDATE_FREQUENCE_MAX = 10

# Only Differential Semi-gradient n-step SARSA
N = [1, 2, 3, 5]


# Fix params
LEARNING_RATE = 1e-4
DISCOUNT = 0.9
TAU = 1e-3
DEVICE = 'cpu'
INTERVAL_TIME_MINUTES = 10
SINCOS = False
ROUTINE_CHANGE_IN_DAY = 4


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