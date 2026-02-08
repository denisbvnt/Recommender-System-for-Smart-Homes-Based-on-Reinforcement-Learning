import os
import argparse
from ast import literal_eval
from datetime import datetime

from parameters import INTERVAL_TIME_MINUTES, SINCOS
import pandas as pd
from data_treatment import create_dt_variables, sincos_transformation
from search_parameters import parameters_searcher


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--k', default=-1, type=int)
    parser.add_argument('--parallel', action='store_true')
    args = parser.parse_args()

    # Data load and treatment
    initial_path = 'data/transformed'
    experiment_path = str(datetime.now())
    folder_list = os.listdir(initial_path)
    # SELECT FOLDERS
    msg = 'SELECT ONE OR MORE DATASETS TO EXPERIMENT, SEPARATED BY SPACE'
    print('=' * len(msg))
    print(msg)
    print('-' * len(msg))
    for i, folder in enumerate(folder_list):
        print(f'[{i}]: {folder}')
    print('=' * len(msg))
    code_list = list(map(int, list(input('CODES: ').split(' '))))
    use_folders = [folder_list[code] for code in code_list]

    for folder_name in use_folders:
        data_info_path = '/'.join([initial_path, folder_name, 'info.json'])
        data_historic_path = '/'.join([initial_path, folder_name, 'historic.csv'])
        with open(data_info_path, "r") as file:
            json_txt = file.read()
            info = literal_eval(json_txt)

        actuators_list = [device for (room, devices) in info.items() if 'atuador' in devices
                          for device in devices['atuador']]
        sensors_list = [device for (room, devices) in info.items() if 'sensor' in devices
                        for device in devices['sensor']]
        device_list = actuators_list + sensors_list
        rooms_actuators_dict = {room: devices['atuador'] for (room, devices) in info.items()
                                if 'atuador' in devices}

        historic = pd.read_csv(data_historic_path, parse_dates=['timestamp'])

        historic = create_dt_variables(data=historic, dt_column='timestamp', device_list=device_list, drop=False,
                                       timestep_minutes=INTERVAL_TIME_MINUTES)

        if SINCOS:
            historic = sincos_transformation(data=historic,
                                             columns=['week_day', f'time_{INTERVAL_TIME_MINUTES}m', 'day_shift'],
                                             drop=True)
        parameters_searcher(data=historic, sensors_list=sensors_list,
                            rooms_actuators_dict=rooms_actuators_dict,
                            dataset_name=folder_name, experiment_path=experiment_path,
                            k=args.k, parallel=args.parallel)


if __name__ == "__main__":
    start_time = datetime.now()
    main()
    end_time = datetime.now()
    print(f'\nTime to run all experiments: {(end_time - start_time).total_seconds()} seconds')
