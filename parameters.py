import torch

LEARNING_RATE = 1e-4
DISCOUNT = 0.9
BUFFER_SIZE = 1000 #7 dias de buffer
BATCH_SIZE = 10 #Valor anterior: 60
TAU = 1e-3
UPDATE_EVERY = 10 #Valor anterior: 60
SHOW_EVERY = 1000 #Mostrar as métricas a cada n timesteps
DECAY_EVERY = 10 #Epsilon decai a cada n timestemps
EPSILON_DECAY = 0.8
EPSILON_INIT = 1
EPSILON_MIN = 0

ACTION_SELECTOR = 'softmax'
SECS_TO_REC = None # If None, the recommendations will be only reactives
SINCOS = False
INTERVAL_TIME_MINUTES = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
