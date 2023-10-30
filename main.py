from parameters import INTERVAL_TIME_MINUTES, SINCOS
import pandas as pd
from data_treatment import DataTreatment
from search_parameters import parameters_searcher


def main():
    # Data load and treatment
    sensor_types = pd.read_csv('../SSEDG/dados/dados-12-10-2023_23-27-21.csv')
    actuators_list = sensor_types[sensor_types['sensorType'] == 'atuador']['device'].unique().tolist()
    rooms_actuators_dict = sensor_types.query("sensorType == 'atuador'")[['device', 'space']].drop_duplicates().\
        groupby('space').agg(list).T.to_dict('records')[0]
    del sensor_types

    historic = pd.read_csv('../SSEDG/dados/dados-12-10-2023_23-27-21-transformed.csv', parse_dates=['timestamp'])
    historic = DataTreatment.create_dt_variables(data=historic, dt_column='timestamp', drop=False,
                                                 timestep_minutes=INTERVAL_TIME_MINUTES)

    if SINCOS:
        historic = DataTreatment.sincos_transformation(historic,
                                                       ['week_day', f'time_{INTERVAL_TIME_MINUTES}m', 'day_shift'],
                                                       drop=True)

    parameters_searcher(historic=historic, actuators_list=actuators_list, rooms_actuators_dict=rooms_actuators_dict)


if __name__ == "__main__":
    main()
