# 1 - Recompensa total por dia de experimento (tanto a geral quanto a de cada device atuador) - V
# 2 - Probabilidade de ON para cada device (comparação entre o padrão do dataset e o das recomendações)
# 3 - Acurácia por dia de experimento (tanto a geral quanto a de cada device atuador)
# 4 - Recompensa média para cada dia de experimento (tanto a geral quanto a de cada device atuador) - V

# - Observar se com a alteração de padrões de comportamento dentre os moradores da casa, as métricas ficam piores
# - Caso fiquem piores, verificar o tempo de experimento que elas levam para convergirem novamente à boas métricas
# - Testar os 2 algoritmos e os dois mecanismos de seleção de ações (talvez seja necessário implementar mais 2
#   mecanismos de seleção de ações que alterem o T ou epsilon de acordo com as métricas de validação do momento

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta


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

    dayli_value_df = pd.DataFrame()
    dayli_value_df['experiment_day'] = df.index

    graph_max_lenght = max([len(device_list) for device_list in list(rooms_dict.values())])
    fig = plt.figure(figsize=(4 * graph_max_lenght, 2 * len(rooms_dict)))
    j = 0
    for y, room in enumerate(rooms_dict.keys()):
        for i, device in enumerate(rooms_dict[room]):
            values = df[device]
            plt.subplot(len(rooms_dict), graph_max_lenght, j + (i + 1))
            plt.title(f'{device}')
            plt.plot(values)
            dayli_value_df[device] = values.values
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
    plt.close('all')
    return fig, dayli_value_df


def cumulative_average_reward(dataframe, rooms_dict):
    actuators_list = [value for values in rooms_dict.values() for value in values]
    df = pd.concat([dataframe[actuators_list].expanding().mean(), dataframe['experiment_day']], axis=1).groupby(
        'experiment_day').last()
    y_ticks = list(np.arange(start=-1, stop=0.1, step=0.2))
    graph_max_lenght = max([len(device_list) for device_list in list(rooms_dict.values())])
    fig = plt.figure(figsize=(4 * graph_max_lenght, 2 * len(rooms_dict)))
    j = 0
    for y, room in enumerate(rooms_dict.keys()):
        for i, device in enumerate(rooms_dict[room]):
            values = df[device]
            plt.subplot(len(rooms_dict), graph_max_lenght, j + (i + 1))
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
    plt.close('all')
    return fig


def time_to_interval(datetime_list, delta_min):
    time_interval = []
    start = datetime_list[0]
    end = start + timedelta(minutes=delta_min)
    for dt in datetime_list:
        if dt < start or dt >= end:
            start = end
            end = start + timedelta(minutes=delta_min)
        time_interval.append(':'.join(f'{start.time()}'.split(':')[:-1]))
    return time_interval


def average_trend_states(real_states_df: pd.DataFrame, recommended_states_df: pd.DataFrame,
                         rooms_dict: dict, delta_minutes: int = 10):
    graph_max_lenght = max([len(device_list) for device_list in list(rooms_dict.values())])

    real_data = real_states_df.copy()
    # real_data['timestamp'] = real_data['timestamp'].apply(lambda dt: datetime.strptime(dt, '%Y-%m-%d %H:%M:%S.%f'))
    real_data['time_interval'] = time_to_interval(real_data['timestamp'].copy(), delta_minutes)
    real_data['timestamp'] = real_states_df['timestamp'].copy()
    rec_data = recommended_states_df.copy()
    # rec_data['timestamp'] = rec_data['timestamp'].apply(lambda dt: datetime.strptime(dt, '%Y-%m-%d %H:%M:%S.%f'))
    rec_data['time_interval'] = time_to_interval(rec_data['timestamp'].copy(), delta_minutes)
    rec_data['timestamp'] = recommended_states_df['timestamp'].copy()

    j = 0
    fig = plt.figure(figsize=(4 * graph_max_lenght, 1.8 * len(rooms_dict)))
    for y, room in enumerate(rooms_dict.keys()):
        for i, device in enumerate(rooms_dict[room]):
            plt.subplot(len(rooms_dict), graph_max_lenght, j + (i + 1))
            plt.title(f'{device}')
            (real_data.groupby('time_interval').sum(numeric_only=True) / real_data.groupby('time_interval').count())[
                device].plot(color='r', style=':', label='real')
            (rec_data.groupby('time_interval').sum(numeric_only=True) / rec_data.groupby('time_interval').count())[
                device].plot(color='b', style=':', label='recommendations')
            if i == 0:
                s = f'{str.upper(room)}'
                plt.text(x=-10, y=0.5, s=s, rotation='vertical', fontsize=14, horizontalalignment='right',
                         verticalalignment='center')
                plt.yticks([0, 0.25, 0.5, 0.75, 1.001])
                if y == 0:
                    plt.legend(bbox_to_anchor=(0.3, 2))
            else:
                plt.yticks([])
            plt.xlabel('')
            plt.tight_layout()
        plt.subplots_adjust(wspace=.0)
        j += graph_max_lenght
    plt.close('all')
    return fig


def accuracy_per_day(real_states_df, recommended_states_df, rooms_dict):
    graph_max_lenght = max([len(device_list) for device_list in list(rooms_dict.values())])
    fig = plt.figure(figsize=(4 * graph_max_lenght, 2 * len(rooms_dict)))

    actuators_list = [value for values in rooms_dict.values() for value in values]

    initial_date = real_states_df['timestamp'].dt.date[0]
    real_states_df['experiment_day'] = real_states_df['timestamp'].apply(lambda dt: (dt.date() - initial_date).days + 1)
    initial_date = recommended_states_df['timestamp'].dt.date[0]
    recommended_states_df['experiment_day'] = recommended_states_df['timestamp'].apply(
        lambda dt: (dt.date() - initial_date).days + 1)

    accuracy_df = real_states_df[actuators_list].shift(-1, fill_value=99)[:-1] == recommended_states_df[actuators_list][
                                                                                  :-1]
    accuracy_df['experiment_day'] = real_states_df['experiment_day']
    df = accuracy_df.groupby('experiment_day').mean()

    dayli_value_df = pd.DataFrame()
    dayli_value_df['experiment_day'] = df.index

    j = 0
    for y, room in enumerate(rooms_dict.keys()):
        for i, device in enumerate(rooms_dict[room]):
            values = df[device]
            plt.subplot(len(rooms_dict), graph_max_lenght, j + (i + 1))
            plt.title(f'{device}')
            values.plot()
            dayli_value_df[device] = values.values
            if i == 0:
                s = f'{str.upper(room)}'
                plt.text(x=-10, y=0.5, s=s, rotation='vertical', fontsize=14, horizontalalignment='right',
                         verticalalignment='center')
                plt.yticks([0, 0.25, 0.5, 0.75, 1.001])
            else:
                plt.yticks([])
            plt.xlabel('')
            plt.tight_layout()
        plt.subplots_adjust(wspace=.0)
        j += graph_max_lenght
    plt.close('all')
    return fig, dayli_value_df


def cumulative_average_accuracy(real_states_df, recommended_states_df, rooms_dict):
    graph_max_lenght = max([len(device_list) for device_list in list(rooms_dict.values())])
    fig = plt.figure(figsize=(4 * graph_max_lenght, 2 * len(rooms_dict)))

    actuators_list = [value for values in rooms_dict.values() for value in values]

    initial_date = real_states_df['timestamp'].dt.date[0]
    real_states_df['experiment_day'] = real_states_df['timestamp'].apply(lambda dt: (dt.date() - initial_date).days + 1)
    initial_date = recommended_states_df['timestamp'].dt.date[0]
    recommended_states_df['experiment_day'] = recommended_states_df['timestamp'].apply(
        lambda dt: (dt.date() - initial_date).days + 1)

    accuracy_df = real_states_df[actuators_list].shift(-1, fill_value=99)[:-1] == recommended_states_df[actuators_list][
                                                                                  :-1]
    accuracy_df['experiment_day'] = real_states_df['experiment_day']
    accuracy_df = pd.concat([accuracy_df[actuators_list].expanding().mean(), accuracy_df['experiment_day']],
                            axis=1).groupby('experiment_day').last()

    j = 0
    for y, room in enumerate(rooms_dict.keys()):
        for i, device in enumerate(rooms_dict[room]):
            plt.subplot(len(rooms_dict), graph_max_lenght, j + (i + 1))
            plt.title(f'{device}')
            accuracy_df[device].plot()
            if i == 0:
                s = f'{str.upper(room)}'
                plt.text(x=-10, y=0.5, s=s, rotation='vertical', fontsize=14, horizontalalignment='right',
                         verticalalignment='center')
                plt.yticks([0, 0.25, 0.5, 0.75, 1.001])
            else:
                plt.yticks([])
            plt.xlabel('')
            plt.tight_layout()
        plt.subplots_adjust(wspace=.0)
        j += graph_max_lenght
    plt.close('all')
    return fig


def general_average(experiment_info, dayli_value_df, incremental_dict={}):
    if len(incremental_dict) == 0:
        incremental_dict['experiment_day'] = dayli_value_df['experiment_day'].values.tolist()
    df = dayli_value_df.copy()
    df.set_index('experiment_day', inplace=True)
    incremental_dict[experiment_info] = df.mean(axis=1).values.tolist()
    return incremental_dict
