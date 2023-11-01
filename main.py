from parameters import INTERVAL_TIME_MINUTES, SINCOS
import pandas as pd
from data_treatment import create_dt_variables, sincos_transformation
from search_parameters import parameters_searcher


def main():
    global routine_change_dt

    # Data load and treatment
    sensor_types = pd.read_csv('data/SSEDG/dados-concatenated.csv')
    actuators_list = sensor_types[sensor_types['sensorType'] == 'atuador']['device'].unique().tolist()
    sensors_list = sensor_types[sensor_types['sensorType'] == 'sensor']['device'].unique().tolist()
    device_list = actuators_list + sensors_list
    rooms_actuators_dict = sensor_types.query("sensorType == 'atuador'")[['device', 'space']].drop_duplicates().\
        groupby('space').agg(list).T.to_dict('records')[0]
    del sensor_types

    historic = pd.read_csv('data/SSEDG/dados-concatenated-transformed.csv', parse_dates=['timestamp'])
    historic = create_dt_variables(data=historic, dt_column='timestamp', device_list=device_list, drop=False,
                                   timestep_minutes=INTERVAL_TIME_MINUTES)

    historic.replace({'OFF': 0, 'ON': 1}, inplace=True)

    if SINCOS:
        historic = sincos_transformation(data=historic,
                                         columns=['week_day', f'time_{INTERVAL_TIME_MINUTES}m', 'day_shift'], drop=True)

    parameters_searcher(historic=historic, actuators_list=actuators_list, rooms_actuators_dict=rooms_actuators_dict)


if __name__ == "__main__":
    global routine_change_dt
    main()
