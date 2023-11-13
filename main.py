from ast import literal_eval
from datetime import datetime

from parameters import INTERVAL_TIME_MINUTES, SINCOS
import pandas as pd
from data_treatment import create_dt_variables, sincos_transformation
from search_parameters import parameters_searcher


def main():
    # Data load and treatment
    initial_path = 'data'
    experiment_path = str(datetime.now())
    dataset_list = ['SSEDG', 'OpenSHS']

    for dataset in dataset_list:
        data_info_path = '/'.join([initial_path, dataset, 'info.json'])
        data_historic_path = '/'.join([initial_path, dataset, 'historic.csv'])
        with open(data_info_path, "r") as file:
            json_txt = file.read()
            historic_info = literal_eval(json_txt)

        actuators_list = [device for (room, devices) in historic_info.items() if 'actuator' in devices
                          for device in devices['actuator']]
        sensors_list = [device for (room, devices) in historic_info.items() if 'sensor' in devices
                        for device in devices['sensor']]
        device_list = actuators_list + sensors_list
        rooms_actuators_dict = {room: devices['actuator'] for (room, devices) in historic_info.items()
                                if 'actuator' in devices}

        historic = pd.read_csv(data_historic_path, parse_dates=['timestamp'])
        historic = create_dt_variables(data=historic, dt_column='timestamp', device_list=device_list, drop=False,
                                       timestep_minutes=INTERVAL_TIME_MINUTES)

        if SINCOS:
            historic = sincos_transformation(data=historic,
                                             columns=['week_day', f'time_{INTERVAL_TIME_MINUTES}m', 'day_shift'], drop=True)

        parameters_searcher(historic=historic, actuators_list=actuators_list, rooms_actuators_dict=rooms_actuators_dict,
                            dataset_name=dataset, experiment_path=experiment_path)


if __name__ == "__main__":
    main()
