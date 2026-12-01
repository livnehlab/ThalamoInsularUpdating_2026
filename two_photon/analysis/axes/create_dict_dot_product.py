"""Project the ITI activity of every day onto the axes of the week.

Reads the axes ('axes_vector_neutral.npy') and the ITI dictionary
('<mouse>_iti_dict.npy') of the week, and saves the projections as
'<mouse>_dot_products_dict.npy' in the same 'axes' folder, where the plotting
scripts of axes/ read them.

Can be applied to any week, e.g. the hunger and thirst week or one of the
optogenetic inhibition weeks: set DAYS and WEEK accordingly.

    optogenetic week        days 1-3 (a and b sessions on food days), each projected
                            onto the axis of every day: 'vector_1' ... 'vector_3'.
    hunger and thirst week  days 1-4 (4 with its a and b sessions), each projected
                            onto the water axis (day 2) and the food axis (day 4):
                            'water' and 'food'.

Every session is saved under its own name.
"""
import numpy as np
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.axes.axes_analyzer import AxesAnalyzer

MICE = ALL_MICE
DAYS = 'needs_days'
WEEK = 'needs_week'

VECTOR_DICT_NAME = 'axes_vector_neutral.npy'
DICT_DOT_PRODUCT_NAME = 'dot_products_dict'


class DotProductDict(ExperimentConstants):
    """Projects the ITI activity of one mouse onto the axes of its week."""

    def __init__(self, mouse, vector_name, iti_dict_name, dict_name, *args, **kwargs):
        ExperimentConstants.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.days = self.mouse.days
        self.week = mouse.week
        self.vector_name = vector_name
        self.iti_dict_name = iti_dict_name
        self.dict_name = dict_name
        self.analyzer = AxesAnalyzer(mouse.sec_hz)

    def run(self):
        """Project every day onto the axes and save the dictionary in the week folder."""
        vectors_dict = np.load(join(self.week.data_dir_path, 'axes', self.vector_name), allow_pickle=True)[()]
        cells_iti_df = np.load(join(self.week.data_dir_path, 'axes', self.iti_dict_name), allow_pickle=True)[()]
        dot_products = {'vector': self.vector_name, 'iti_dict': self.iti_dict_name}

        if self.days[0].is_light:
            relevant_days = [day for day in self.days if day.name[-1] != 'b']
            vector_day1, vector_day2, vector_day3 = [vectors_dict[day.name] for day in relevant_days]

            for i_day, day in enumerate(self.days):
                day_iti_df = cells_iti_df[day.name]['iti_df']
                if day.name[-1] == 'a':
                    last_vector_trial = vectors_dict[day.name]['last_index_vector'][0]
                elif day.name[-1] == 'b':
                    last_vector_trial = vectors_dict[self.days[i_day - 1].name]['last_index_vector'][1]
                else:
                    last_vector_trial = vectors_dict[day.name]['last_index_vector']
                day_dict = {
                    'vector_1': self.analyzer.create_dot_product_iti(day_iti_df, vector_day1),
                    'vector_2': self.analyzer.create_dot_product_iti(day_iti_df, vector_day2),
                    'vector_3': self.analyzer.create_dot_product_iti(day_iti_df, vector_day3),
                    'relevant_trials': cells_iti_df[day.name]['relevant_trials'],
                    'trials_type': cells_iti_df[day.name]['trials_classification'],
                    'last_vector_trial': last_vector_trial}
                dot_products[day.name] = day_dict

        else:
            water_day = self.days[1].name
            food_day = self.days[3].name

            for i_day, day in enumerate(self.days[:5]):
                day_iti_df = cells_iti_df[day.name]['iti_df']

                # Days without an axis of their own run to their last relevant trial.
                if day.name[-1] == 'a':
                    last_trial = vectors_dict[day.name]['last_index_vector'][0]
                elif day.name[-1] == 'b':
                    last_trial = vectors_dict[self.days[i_day - 1].name]['last_index_vector'][1]
                elif day.name in vectors_dict.keys():
                    last_trial = vectors_dict[day.name]['last_index_vector']
                else:
                    last_trial = cells_iti_df[day.name]['relevant_trials'][-1]
                day_dict = {
                    'water': self.analyzer.create_dot_product_iti(day_iti_df, vectors_dict[water_day]),
                    'food': self.analyzer.create_dot_product_iti(day_iti_df, vectors_dict[food_day]),
                    'relevant_trials': cells_iti_df[day.name]['relevant_trials'],
                    'trials_type': cells_iti_df[day.name]['trials_classification'],
                    'last_vector_trial': last_trial}
                dot_products[day.name] = day_dict

        np.save(join(self.week.data_dir_path, 'axes', f'{self.mouse.name}_{self.dict_name}.npy'), dot_products)


def main():
    """Build the projection dictionary for every mouse that has the chosen week."""
    for mouse_path in MICE:
        if WEEK in mouse_path.keys():
            mouse = Mouse(mouse_path, mouse_path[DAYS], mouse_path[WEEK])
            iti_dict_name = f'{mouse.name}_iti_dict.npy'
            process = DotProductDict(
                mouse, vector_name=VECTOR_DICT_NAME, iti_dict_name=iti_dict_name, dict_name=DICT_DOT_PRODUCT_NAME)
            process.run()
            print(f'finished processing {mouse.name}')


if __name__ == '__main__':
    main()
