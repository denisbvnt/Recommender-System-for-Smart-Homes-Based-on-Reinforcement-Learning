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
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from data_treatment import time_to_interval, multiple_to_single_state, time_interval
from parameters import ROUTINE_CHANGE_IN_DAY

#TODO Adaptar métricas para o sistema multiestado
def reward_per_day(dataframe, rooms_dict, mode, routine_change_day):
    if mode == 'sum':
        daily_value_df = dataframe.groupby('experiment_day').sum()
        y_min = round(daily_value_df.min().min(), -1)
        y_max = round(daily_value_df.max().max(), -1)
        y_step = int((y_max - y_min) / 5)
        y_ticks = list(np.arange(start=y_min, stop=y_max, step=y_step))
    elif mode == 'mean':
        daily_value_df = dataframe.groupby('experiment_day').mean()
        y_min = dataframe.drop('experiment_day', axis=1).min().min()
        y_max = dataframe.drop('experiment_day', axis=1).max().max()
        y_step = (y_max - y_min) / 5
        y_ticks = list(np.arange(start=y_min, stop=y_max, step=y_step))

    graph_max_lenght = max([len(device_list) for device_list in list(rooms_dict.values())])
    fig = plt.figure(figsize=(4 * graph_max_lenght, 2 * len(rooms_dict)))
    j = 0
    for y, room in enumerate(rooms_dict.keys()):
        for i, device in enumerate(rooms_dict[room]):
            values = daily_value_df[device]
            plt.subplot(len(rooms_dict), graph_max_lenght, j + (i + 1))
            plt.title(f'{device}')
            plt.plot(values)
            if ROUTINE_CHANGE_IN_DAY is not None:
                s = 'Routine change'
                line = plt.vlines(x=routine_change_day, linestyles='dashed', ymin=y_min, ymax=y_max,
                                  colors='red', label=s)
            if i == 0:
                s = f'{str.upper(room)}'
                plt.text(x=-15, y=np.median(y_ticks), s=s, rotation='vertical', fontsize=14,
                         horizontalalignment='right', verticalalignment='center')
                plt.yticks(y_ticks)
            else:
                plt.yticks([])
            plt.xlabel('')
            plt.tight_layout()
        plt.subplots_adjust(wspace=.0)
        j += graph_max_lenght
    plt.figlegend(handles=[line], loc='upper right', fontsize=14)
    plt.close('all')
    return fig, daily_value_df.reset_index()


def dayli_user_interaction(dataframe, rooms_dict, routine_change_day):
    y_max = round(dataframe.max().max(), -1)
    y_ticks = list(np.arange(start=0, stop=y_max+1, step=y_max//5))
    graph_max_lenght = max([len(device_list) for device_list in list(rooms_dict.values())])
    fig = plt.figure(figsize=(4 * graph_max_lenght, 2 * len(rooms_dict)))
    j = 0
    for y, room in enumerate(rooms_dict.keys()):
        for i, device in enumerate(rooms_dict[room]):
            values = dataframe[device]
            plt.subplot(len(rooms_dict), graph_max_lenght, j + (i + 1))
            plt.title(f'{device}')
            plt.plot(values)
            plt.yticks(y_ticks)
            if ROUTINE_CHANGE_IN_DAY is not None:
                s = 'Routine change'
                line = plt.vlines(x=routine_change_day, linestyles='dashed', ymin=0, ymax=y_max, colors='red', label=s)
            if i == 0:
                s = f'{str.upper(room)}'
                plt.text(x=-15, y=np.median(y_ticks), s=s, rotation='vertical', fontsize=14,
                         horizontalalignment='right', verticalalignment='center')
            else:
                plt.yticks([])
            plt.xlabel('')
            plt.tight_layout()
        plt.subplots_adjust(wspace=.0)
        j += graph_max_lenght
    plt.figlegend(handles=[line], loc='upper right', fontsize=14)
    plt.close('all')
    return fig

def cumulative_average_reward(dataframe, rooms_dict, routine_change_day):
    actuators_list = [value for values in rooms_dict.values() for value in values]
    average_reward_df = pd.concat([dataframe[actuators_list].expanding().mean(), dataframe['experiment_day']], axis=1).groupby(
        'experiment_day').last()
    y_ticks = list(np.arange(start=-1, stop=0.1, step=0.2))
    graph_max_lenght = max([len(device_list) for device_list in list(rooms_dict.values())])
    fig = plt.figure(figsize=(4 * graph_max_lenght, 2 * len(rooms_dict)))
    j = 0
    for y, room in enumerate(rooms_dict.keys()):
        for i, device in enumerate(rooms_dict[room]):
            values = average_reward_df[device]
            plt.subplot(len(rooms_dict), graph_max_lenght, j + (i + 1))
            plt.title(f'{device}')
            plt.plot(values)
            if ROUTINE_CHANGE_IN_DAY is not None:
                s = 'Routine change'
                line = plt.vlines(x=routine_change_day, linestyles='dashed', ymin=-1, ymax=0, colors='red', label=s)
            if i == 0:
                s = f'{str.upper(room)}'
                plt.text(x=-15, y=np.median(y_ticks), s=s, rotation='vertical', fontsize=14,
                         horizontalalignment='right', verticalalignment='center')
                plt.yticks(y_ticks)
            else:
                plt.yticks([])
            plt.xlabel('')
            plt.tight_layout()
        plt.subplots_adjust(wspace=.0)
        j += graph_max_lenght
    plt.figlegend(handles=[line], loc='upper right', fontsize=14)
    plt.close('all')
    return fig, average_reward_df.reset_index()


def cumulative_sum_reward(dataframe, rooms_dict, routine_change_day):
    actuators_list = [value for values in rooms_dict.values() for value in values]
    average_reward_df = pd.concat([dataframe[actuators_list].cumsum(), dataframe['experiment_day']], axis=1).groupby(
        'experiment_day').last()
    y_min = round(average_reward_df.min().min(), -1)
    y_max = 0.1
    y_step = int((y_max - y_min) / 5)
    y_ticks = list(np.arange(start=y_min, stop=y_max, step=y_step))

    graph_max_lenght = max([len(device_list) for device_list in list(rooms_dict.values())])
    fig = plt.figure(figsize=(4 * graph_max_lenght, 2 * len(rooms_dict)))
    j = 0
    for y, room in enumerate(rooms_dict.keys()):
        for i, device in enumerate(rooms_dict[room]):
            values = average_reward_df[device]
            plt.subplot(len(rooms_dict), graph_max_lenght, j + (i + 1))
            plt.title(f'{device}')
            plt.plot(values)
            if ROUTINE_CHANGE_IN_DAY is not None:
                s = 'Routine change'
                line = plt.vlines(x=routine_change_day, linestyles='dashed', ymin=y_min, ymax=y_max, colors='red', label=s)
            if i == 0:
                s = f'{str.upper(room)}'
                plt.text(x=-15, y=np.median(y_ticks), s=s, rotation='vertical', fontsize=14,
                         horizontalalignment='right', verticalalignment='center')
                plt.yticks(y_ticks)
            else:
                plt.yticks([])
            plt.xlabel('')
            plt.tight_layout()
        plt.subplots_adjust(wspace=.0)
        j += graph_max_lenght
    plt.figlegend(handles=[line], loc='upper right', fontsize=14)
    plt.close('all')
    return fig, average_reward_df.reset_index()


def accuracy_per_day(real_states_df, recommended_states_df, rooms_dict, routine_change_day):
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
    daily_value_df = accuracy_df.groupby('experiment_day').mean()

    j = 0
    for y, room in enumerate(rooms_dict.keys()):
        for i, device in enumerate(rooms_dict[room]):
            values = daily_value_df[device]
            plt.subplot(len(rooms_dict), graph_max_lenght, j + (i + 1))
            plt.title(f'{device}')
            values.plot()
            if ROUTINE_CHANGE_IN_DAY is not None:
                s = 'Routine change'
                line = plt.vlines(x=routine_change_day, linestyles='dashed', ymin=0, ymax=1, colors='red', label=s)
            if i == 0:
                s = f'{str.upper(room)}'
                plt.text(x=-15, y=0.5, s=s, rotation='vertical', fontsize=14, horizontalalignment='right',
                         verticalalignment='center')
                plt.yticks([0, 0.25, 0.5, 0.75, 1.001])
            else:
                plt.yticks([])
            plt.xlabel('')
            plt.tight_layout()
        plt.subplots_adjust(wspace=.0)
        j += graph_max_lenght
    plt.figlegend(handles=[line], loc='upper right', fontsize=14)
    plt.close('all')
    return fig, daily_value_df.reset_index()


def cumulative_average_accuracy(real_states_df, recommended_states_df, rooms_dict, routine_change_day):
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
            if ROUTINE_CHANGE_IN_DAY is not None:
                s = 'Routine change'
                line = plt.vlines(x=routine_change_day, linestyles='dashed', ymin=0, ymax=1, colors='r', label=s)
            if i == 0:
                s = f'{str.upper(room)}'
                plt.text(x=-15, y=0.5, s=s, rotation='vertical', fontsize=14, horizontalalignment='right',
                         verticalalignment='center')
                plt.yticks([0, 0.25, 0.5, 0.75, 1.001])
            else:
                plt.yticks([])
            plt.xlabel('')
            plt.tight_layout()
        plt.subplots_adjust(wspace=.0)
        j += graph_max_lenght
    plt.figlegend(handles=[line], loc='upper right', fontsize=14)
    plt.close('all')
    return fig, accuracy_df.reset_index()


def average_trend_states(real_states_df: pd.DataFrame, recommended_states_df: pd.DataFrame,
                         rooms_dict: dict, delta_minutes: int = 10):
    graph_max_lenght = max([len(device_list) for device_list in list(rooms_dict.values())])

    real_data = real_states_df.copy()
    real_data['time_interval'] = time_to_interval(real_data['timestamp'].copy(), delta_minutes)
    real_data['timestamp'] = real_states_df['timestamp'].copy()
    rec_data = recommended_states_df.copy()
    rec_data['time_interval'] = time_to_interval(rec_data['timestamp'].copy(), delta_minutes)
    rec_data['timestamp'] = recommended_states_df['timestamp'].copy()

    j = 0
    fig = plt.figure(figsize=(4 * graph_max_lenght, 1.8 * len(rooms_dict)))
    for y, room in enumerate(rooms_dict.keys()):
        for i, device in enumerate(rooms_dict[room]):
            plt.subplot(len(rooms_dict), graph_max_lenght, j + (i + 1))
            plt.title(f'{device}')
            graph = real_data.groupby('time_interval').mean()[device].plot(
                    color='r', style=':', label='Real')
            graph = rec_data.groupby('time_interval').mean()[device].plot(
                color='b', style=':', label='Recommendations')

            if i == 0:
                s = f'{str.upper(room)}'
                plt.text(x=-15, y=0.5, s=s, rotation='vertical', fontsize=14, horizontalalignment='right',
                         verticalalignment='center')
                plt.yticks([0, 0.25, 0.5, 0.75, 1.001])
            else:
                plt.yticks([])
            plt.xlabel('')
            plt.tight_layout()
        plt.subplots_adjust(wspace=.0)
        j += graph_max_lenght
        handles = graph.get_legend_handles_labels()[0]
        labels = graph.get_legend_handles_labels()[1]
    plt.figlegend(handles=handles, labels=labels, loc='upper right', fontsize=14)
    plt.close('all')
    return fig, real_data, rec_data


def general_average(daily_value_df, general_dict={}):
    if len(general_dict) == 0:
        general_dict['experiment_day'] = daily_value_df['experiment_day'].values.tolist()
    df = daily_value_df.copy()
    df.set_index('experiment_day', inplace=True)
    return df.mean(axis=1).values.tolist()


def device_activation_heatmap(data, saving_path):
    single_state_df = multiple_to_single_state(data.copy())
    for column in single_state_df.drop('timestamp', axis=1).columns:
        single_state_df[column] = single_state_df[column].apply(lambda state: 1 if "'value': 'ON'" in state else 0)
    total_days = round((single_state_df['timestamp'].max() - single_state_df['timestamp'].min()).total_seconds()/86400)
    single_state_df['time_interval'] = single_state_df['timestamp'].apply(lambda dt: time_interval(dt=dt, minutes=60))
    routine_map = single_state_df.drop('timestamp', axis=1).groupby('time_interval').sum().T / total_days
    routine_map.sort_index(inplace=True)
    fig = plt.figure(figsize=(40, 12))
    fig.subplots_adjust(left=0.2)
    heatmap = sns.heatmap(routine_map, vmin=0, vmax=routine_map.max().max(), annot=True, cmap='Blues', fmt='.2f',
                          linecolor='black', annot_kws={'size': 22, 'weight': 'heavy'})
    heatmap.collections[0].colorbar.ax.tick_params(labelsize=22)
    plt.xticks(fontsize=22)
    plt.yticks(fontsize=22)
    plt.xlabel('Hora do dia', fontsize=22)
    fig.savefig(saving_path + 'device_activation_heatmap.png', dpi=300)


def device_change_heatmap(data, saving_path):
    df = data.copy()
    df = pd.concat([df['timestamp'], (df.drop('timestamp', axis=1).shift(1) != df.drop('timestamp', axis=1))],
                   axis=1)
    total_days = round((df['timestamp'].max() - df['timestamp'].min()).total_seconds()/86400)
    df['time_interval'] = df['timestamp'].apply(lambda dt: time_interval(dt=dt, minutes=60))
    routine_map = df.drop('timestamp', axis=1).groupby('time_interval').sum().T / total_days
    routine_map.sort_index(inplace=True)
    fig = plt.figure(figsize=(40, 12))
    fig.subplots_adjust(left=0.2)
    heatmap = sns.heatmap(routine_map, vmin=0, vmax=routine_map.max().max(), annot=True, cmap='Blues', fmt='.2f',
                          linecolor='black', annot_kws={'size': 22, 'weight': 'heavy'})
    heatmap.collections[0].colorbar.ax.tick_params(labelsize=22)
    plt.xticks(fontsize=22)
    plt.yticks(fontsize=22)
    plt.xlabel('Hora do dia', fontsize=22)
    fig.savefig(saving_path + 'device_change_heatmap.png', dpi=300)


def device_percentual_activation_heatmap(data, saving_path):
    single_state_df = multiple_to_single_state(data.copy())
    for column in single_state_df.drop('timestamp', axis=1).columns:
        single_state_df[column] = single_state_df[column].apply(lambda state: 1 if "'value': 'ON'" in state else 0)
    # total_days = round((single_state_df['timestamp'].max() - single_state_df['timestamp'].min()).total_seconds()/86400)
    single_state_df['time_interval'] = single_state_df['timestamp'].apply(lambda dt: time_interval(dt=dt, minutes=60))

    df = pd.concat([data['timestamp'], (data.drop('timestamp', axis=1).shift(1) != data.drop('timestamp', axis=1))],
                   axis=1)
    df['time_interval'] = df['timestamp'].apply(lambda dt: time_interval(dt=dt, minutes=60))
    events_per_hour = df.drop('timestamp', axis=1).groupby('time_interval').sum().T.sum()
    routine_map = (single_state_df.drop('timestamp', axis=1).groupby('time_interval').sum().T / events_per_hour)
    routine_map.sort_index(inplace=True)
    fig = plt.figure(figsize=(40, 12))
    fig.subplots_adjust(left=0.2)
    heatmap = sns.heatmap(routine_map, vmin=0, vmax=routine_map.max().max(), annot=True, cmap='Blues', fmt='.2f',
                          linecolor='black', annot_kws={'size': 22, 'weight': 'heavy'})
    heatmap.collections[0].colorbar.ax.tick_params(labelsize=22)
    plt.xticks(fontsize=22)
    plt.yticks(fontsize=22)
    plt.xlabel('Hora do dia', fontsize=22)
    fig.savefig(saving_path + 'device_percentual_activation_heatmap.png', dpi=300)


def device_percentual_activation_heatmap2(data, saving_path):
    single_state_df = multiple_to_single_state(data.copy())
    for column in single_state_df.drop('timestamp', axis=1).columns:
        single_state_df[column] = single_state_df[column].apply(lambda state: 1 if "'value': 'ON'" in state else 0)
    total_days = round((single_state_df['timestamp'].max() - single_state_df['timestamp'].min()).total_seconds()/86400)
    single_state_df['time_interval'] = single_state_df['timestamp'].apply(lambda dt: time_interval(dt=dt, minutes=60))

    df = pd.concat([data['timestamp'], (data.drop('timestamp', axis=1).shift(1) != data.drop('timestamp', axis=1))],
                   axis=1)
    df['time_interval'] = df['timestamp'].apply(lambda dt: time_interval(dt=dt, minutes=60))
    events_per_hour = df.drop('timestamp', axis=1).groupby('time_interval').sum().T.sum()
    average_events_per_hour = events_per_hour #round(events_per_hour / total_days, 2)
    routine_map = (single_state_df.drop('timestamp', axis=1).groupby('time_interval').sum().T / events_per_hour)
    routine_map.sort_index(inplace=True)
    fig, ax = plt.subplots(figsize=(40, 12))
    fig.subplots_adjust(left=0.2)
    fmt = lambda x, pos: '{:.0%}'.format(x)
    heatmap = sns.heatmap(routine_map, ax=ax, vmin=0, vmax=routine_map.max().max(), annot=True, cmap='Blues', fmt='.2%',
                          linecolor='black', annot_kws={'size': 16, 'weight': 'heavy'},
                          cbar_kws={'format': FuncFormatter(fmt)})
    ax_bottom = ax.twiny()
    ax_bottom.set_xlabel('Quantidade de eventos ocorridos em cada intervalo de hora do dia', fontsize=22, labelpad=15)
    ax_bottom.set_xlim(ax.get_xlim())
    ax_bottom.set_xticks(ax.get_xticks())
    ax_bottom.xaxis.set_ticks_position('bottom')
    ax_bottom.xaxis.set_label_position('bottom')
    ax_bottom.set_xticklabels(average_events_per_hour.values, fontsize=22)
    ax.set_xlabel('Hora do dia', fontsize=22, labelpad=15)
    ax.xaxis.set_ticks_position('top')
    ax.xaxis.set_label_position('top')
    ax.set_xticklabels(routine_map.columns, fontsize=22)
    ax.set_yticklabels(routine_map.index, fontsize=22)
    ax_bottom.spines[['left', 'right']].set_visible(False)
    heatmap.collections[0].colorbar.ax.tick_params(labelsize=22)
    fig.savefig(saving_path + 'device_percentual_activation_heatmap.png', dpi=300)