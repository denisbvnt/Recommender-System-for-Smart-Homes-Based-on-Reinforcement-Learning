import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def time_interval(dt, minutes=10):
    total_seconds = timedelta(hours=dt.hour, minutes=dt.minute, seconds=dt.second).total_seconds()
    interval = total_seconds // (minutes * 60)
    return int(interval)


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


def create_dt_variables(data, dt_column, device_list, drop=False, timestep_minutes=10):
    df = pd.DataFrame()
    # Mudando o formato do timestamp de string para datetime e ordenando pelo datetime
    # df[dt_column] = data[dt_column].apply(lambda date_str: datetime.strptime(date_str, '%Y-%m-%d %H:%M:%S')).values
    df[dt_column] = data.copy()[dt_column]
    df.sort_values(by='timestamp', inplace=True)
    # Criando variáveis temporais a partir do timestamp
    df['week_day'] = data[dt_column].dt.weekday
    # df['day_type'] = df['week_day'].apply(lambda x: 0 if ((x == 5) | (x == 6)) else 1)
    df[f'time_{timestep_minutes}m'] = df[dt_column].apply(
        lambda dt: time_interval(dt=dt, minutes=timestep_minutes))  # A cada 10 minutos
    df['day_shift'] = df[dt_column].apply(lambda dt: time_interval(dt=dt, minutes=6 * 60))  # A cada 6 horas

    time_variables = df.columns.tolist()
    df = pd.concat([df, data[device_list]], axis=1)
    if drop:
        df.drop('timestamp', axis=1, inplace=True)
    return df


def sincos_transformation(data, columns, drop=False):
    df = data.copy()
    if type(columns) != list:
        columns = list(columns)

    for i, column in enumerate(columns):
        max_value = df[column].max()
        sin = df[column].apply(lambda value: np.sin(value * (2. * np.pi / max_value)))
        cos = df[column].apply(lambda value: np.cos(value * (2. * np.pi / max_value)))
        df.insert(i * 2, 'sin_' + column, sin)
        df.insert((i * 2) + 1, 'cos_' + column, cos)
    if drop:
        df.drop(columns, axis=1, inplace=True)
    return df
