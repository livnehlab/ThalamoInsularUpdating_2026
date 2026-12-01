"""Print how long the real recording represented by the ITIs of each day lasts.

The recording is counted from the start of the day up to the last relevant ITI, the
last ITI before the animal stops consuming. A food session a is added to its session b. The
duration is measured on the water licks only because they have the length of the full
recording, split into trials, on water and on food consumption days alike. The last
relevant ITI is read from the projection dictionary built by create_dict_dot_product.py.

Can be applied to the hunger and thirst week, or to the water or the food consumption
week with optogenetic inhibition: set DAYS and WEEK accordingly.
"""
import numpy as np
from os.path import join

from core.config import *
from core.mouse import Mouse

DAYS = 'needs_days'  # or 'opto_water_days', 'opto_food_days'
WEEK = 'needs_week'  # or 'opto_water_week', 'opto_food_week'


def calculate_length(mouse):
    """Print the minutes of real recording behind the ITIs of every day of a mouse.

    Counted from the start of the day to its last relevant ITI, the last ITI before the
    animal stops eating, using the water licks only as a trace of the full recording.
    A food session a and its session b are added and printed under a.
    """
    products_dict_path = join(mouse.week.data_dir_path, 'axes', f'{mouse.name}_dot_products_dict.npy')
    products_dict = np.load(products_dict_path, allow_pickle=True)[()]

    for i_day, day in enumerate(mouse.days):
        if day.name[-1] == 'b':
            continue
        last_trial = products_dict[day.name]['last_vector_trial']
        licks = day.load_data_dict()['water_licks'][:last_trial]
        duration = len(np.concatenate(licks)) / day.sec_hz / 60

        if day.name[-1] == 'a':
            day_b = mouse.days[i_day + 1]
            last_trial_b = products_dict[day_b.name]['last_vector_trial']
            licks_b = day_b.load_data_dict()['water_licks'][:last_trial_b]
            duration += len(np.concatenate(licks_b)) / day_b.sec_hz / 60

        print(f'{mouse.name} {day.name}: {duration:.2f} minutes')


def main():
    """Print the recording duration behind the ITIs of every mouse that has the chosen week."""
    for mouse_p in ALL_MICE:
        if WEEK not in mouse_p.keys():
            continue
        mouse = Mouse(mouse_p, mouse_p[DAYS], mouse_p[WEEK])
        calculate_length(mouse)


if __name__ == '__main__':
    main()
