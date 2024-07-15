import json

import pandas as pd
import numpy as np
import sys
import os
import ast
import re
from datetime import datetime, timedelta

from matplotlib import pyplot as plt
import seaborn as sns

from data_treatment import multiple_to_single_state, time_interval

def transform_data(dataframe: pd.DataFrame, device_column: str, device_state_column: str, time_column: str,
                   approach: str = 'simple_state') -> pd.DataFrame:
    data = dataframe.copy()  # Copiando dataframe para evitar modificação no dataframe externo
    data[device_state_column] = data[device_state_column].astype(str)
    data[time_column] = data[time_column].apply(
        lambda string: datetime.strptime(string, '%Y-%m-%d %H:%M:%S.%f'))  # transformando string em datetime
    data.set_index(time_column, inplace=True)  # levando o datetime para o índice do dataframe
    data.sort_index(inplace=True)
    activity_datetimes = data.index.unique()  # pegando os datetimes únicos do dataframe passado
    columns = data[device_column].unique()  # pegando as colunas de devices
    state = dict(zip(columns, [np.nan] * len(columns)))  # iniciando o estado da casa com tudo nulo
    historic = []  # criando o histórico
    for i, dt in enumerate(activity_datetimes):
        state['timestamp'] = dt  # cada estado do histórico recebe um novo timestamp
        updated_devices = pd.Series(data.loc[activity_datetimes[i]][
                                        device_column]).values  # lista com os devices que mudaram de estado no tempo atual
        updated_message = pd.Series(
            data.loc[activity_datetimes[i]][device_state_column]).values  # lista os estados que mudaram no tempo atual
        update_state = dict(zip(updated_devices, updated_message))  # dicionário com {device: novo_estado}
        state = {**state, **update_state}  # modificando os estados anteriores pelos atuais

        historic.append(state.copy())  # inserindo estado atual no histórico
        progress = (i + 1) / len(activity_datetimes)
        progress_bar = f'[{"#" * int((progress * 30)) + "-" * int((1 - progress) * 30)}]'
        sys.stdout.write(
            '\r' + f'Progress: {progress_bar} {i + 1}/{len(activity_datetimes)} ({round(100 * progress, 2)}%)')
    sys.stdout.write('\r')
    historic = pd.DataFrame(historic)
    if approach == 'simple_state':
        for column in historic.drop('timestamp', axis=1):
            unique_values = historic[column][historic[column].notna()].unique()
            if historic[column].isna().sum() > 0:
                last_null = historic[column].isna()[historic[column].isna()].index.max() + 1
                first_non_null_state = historic[column][last_null]
                if len(unique_values) > 1:
                    if first_non_null_state == unique_values[0]:
                        first_non_null_state = first_non_null_state.replace(first_non_null_state, unique_values[-1])
                    else:
                        first_non_null_state = first_non_null_state.replace(first_non_null_state, unique_values[0])
                historic[column] = historic[column].fillna(first_non_null_state)
    elif approach == 'multiple_state':
        for column in historic.drop('timestamp', axis=1):
            if historic[column].isna().sum() > 0:
                last_null = historic[column].isna()[historic[column].isna()].index.max()
                first_non_null_state = historic[column][last_null + 1]
                if "'value': 'ON'" in first_non_null_state:
                    first_non_null_state = first_non_null_state.replace("'value': 'ON'", "'value': 'OFF'")
                elif "'value': 'OFF'" in first_non_null_state:
                    first_non_null_state = first_non_null_state.replace("'value': 'OFF'", "'value': 'ON'")
                historic[column] = historic[column].fillna(first_non_null_state)
            historic[column] = historic[column].apply(remove_message_timestamp)
            historic[column] = historic[column].apply(ast.literal_eval)
    historic.reset_index(drop=True, inplace=True)
    return historic


def transform(df):
    new_data = transform_data(dataframe=df, device_column='device', device_state_column='message',
                              time_column='timeStamp', approach='multiple_state')
    column_order = ['timestamp'] + list(new_data.drop('timestamp', axis=1).columns)
    return new_data[column_order]


def remove_message_timestamp(message):
    regex = r"'t': \d+\.\d+, "
    new_message = re.sub(regex, '', message)
    return new_message


def verify_files(archive_csv):
    archive_name = archive_csv.split('.csv')[0]
    datasets_path = 'data/'
    transformed_path = 'data/transformed/'
    save_in = transformed_path + archive_name + '/'
    if 'transformed' not in os.listdir(datasets_path):
        os.mkdir(datasets_path + 'transformed')
    if archive_name not in os.listdir(transformed_path):
        os.mkdir(save_in)
    return save_in


def menu(filepath):
    n = 50
    datasets = [item for item in os.listdir(filepath) if '.csv' in item ]
    print('=' * n)
    title = 'SELECT THE DATASET CODE'
    print(f"{' ' * ((n-len(title))//2)}{title}{' ' * ((n-len(title))//2)}")
    print('-' * n)
    for i, dataset in enumerate(datasets):
        print(f'[{i}]: {dataset}')
    print('=' * n)
    code = int(input('CODE: '))
    return datasets[code]


def main():
    global sensors_list, actuators_list, device_per_room, common_columns
    filepath = 'data/raw/'
    archive_csv = menu(filepath)
    save_in = verify_files(archive_csv)

    raw_data = pd.read_csv(filepath + archive_csv)
    info_df = raw_data[['device', 'sensorType', 'space']].drop_duplicates()
    info_data = {}
    for space, stype, devs in info_df.groupby(['space', 'sensorType']).agg(list).reset_index().values:
        if space not in info_data:
            info_data[space] = {}
        if stype not in info_data[space]:
            info_data[space][stype] = devs
    transational_df = transform(raw_data)


    single_state_df = multiple_to_single_state(transational_df.copy())
    for column in single_state_df.drop('timestamp', axis=1).columns:
        single_state_df[column] = single_state_df[column].apply(lambda state: 1 if "'value': 'ON'" in state else 0)
    single_state_df['time_interval'] = single_state_df['timestamp'].apply(lambda dt: time_interval(dt=dt, minutes=60))

    routine_map = single_state_df.drop('timestamp', axis=1).groupby('time_interval').sum().T
    routine_map.sort_index(inplace=True)
    fig = plt.figure(figsize=(24, 8))
    sns.heatmap(routine_map, vmin=0, vmax=routine_map.max().max(), annot=True, cmap='hot', fmt='.0f',
                linecolor='black')
    plt.xlabel('Hora do dia')
    fig.savefig(save_in + 'routine_heatmap.png', dpi=300)


    # Salvando histórico
    transational_df.to_csv(save_in + 'historic.csv')
    # Salvando json de informações
    out_file = open(f'{save_in}info.json', 'w')
    json.dump(info_data, out_file)
    out_file.close()


if __name__ == "__main__":
    main()
