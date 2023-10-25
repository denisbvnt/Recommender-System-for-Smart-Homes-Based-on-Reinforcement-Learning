# 1 - Recompensa total por dia de experimento (tanto a geral quanto a de cada device atuador)
# 2 - Probabilidade de ON para cada device (comparação entre o padrão do dataset e o das recomendações)
# 3 - Acurácia por dia de experimento (tanto a geral quanto a de cada device atuador)
# 4 - Recompensa média para cada dia de experimento (tanto a geral quanto a de cada device atuador) ???

# - Observar se com a alteração de padrões de comportamento dentre os moradores da casa, as métricas ficam piores
# - Caso fiquem piores, verificar o tempo de experimento que elas levam para convergirem novamente à boas métricas
# - Testar os 2 algoritmos e os dois mecanismos de seleção de ações (talvez seja necessário implementar mais 2
#   mecanismos de seleção de ações que alterem o T ou epsilon de acordo com as métricas de validação do momento

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
def reward_per_day(dataframe, rooms_dict, mode='sum'):
    if mode == 'sum':
        df = dataframe.groupby('experiment_day').sum()
        y_min = round(df.min().min(), -1)
        y_max = 0.1
        y_step = int((y_max - y_min) / 5)
        y_ticks = list(np.arange(start=y_min, stop=y_max, step=y_step))
    elif mode == 'mean':
        df = dataframe.groupby('experiment_day').mean()
        y_min = round(df.min().min(), 1)
        y_max = 0.1
        y_step = 0.2
        y_ticks = list(np.arange(start=y_min, stop=y_max, step=y_step))

    graph_max_lenght = max([len(device_list) for device_list in list(rooms_dict.values())])
    fig = plt.figure(figsize=(4 * graph_max_lenght, 2 * len(rooms_dict)))
    j = 0
    for y, room in enumerate(rooms_dict.keys()):
        for i, device in enumerate(rooms_dict[room]):
            values = df[device]
            plt.subplot(len(rooms_dict), graph_max_lenght, j+(i+1))
            plt.title(f'{device}')
            plt.plot(values)
            if i == 0:
                s = f'{str.upper(room)}'
                plt.text(x=-10, y=np.median(y_ticks), s=s, rotation='vertical', fontsize=14,
                         horizontalalignment='right', verticalalignment='center')
                plt.yticks(y_ticks)
            else:
                plt.yticks([])
            plt.xlabel('')
            plt.tight_layout()
        plt.subplots_adjust(wspace=.0)
        j += graph_max_lenght
    return fig