"""Define the axes of each mouse from its optogenetic inhibition week.

Each axis is the direction in population activity from the start to the end of
a session, taken from the ITIs of neutral trials. REWARD chooses the week:

    water   three days, one session each: one axis per day.
    food    three days, each split into sessions a and b: one axis per day,
            from both sessions combined, keyed by the a session.

The axes are saved as 'axes_vector_neutral.npy' in the 'axes' folder of the
week, where create_dict_dot_product.py reads them.
"""
import numpy as np
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.axes.axes_analyzer import AxesAnalyzer

REWARD = 'food'  # 'water' or 'food'
MICE = ALL_MICE
DAYS = f'opto_{REWARD}_days'
WEEK = f'opto_{REWARD}_week'

AXES_VECTOR = 'axes_vector_neutral.npy'


class OptoAxes(ExperimentConstants):
    """Builds one axis per day of the optogenetic inhibition week of one mouse."""

    def __init__(self, mouse, vector_name, food, *args, **kwargs):
        ExperimentConstants.__init__(self, *args, **kwargs)
        self.days_a = [d for d in mouse.days if d.name[-1] != 'b']
        self.days_b = [d for d in mouse.days if d.name[-1] == 'b']
        self.vector_name = vector_name
        self.food = food
        self.week = mouse.week
        self.analyzer = AxesAnalyzer(mouse.sec_hz)

    def run(self):
        """Compute the axis of every day and save them, keyed by day (the a session for food)."""
        vectors_location = join(self.week.data_dir_path, 'axes', self.vector_name)
        if self.food:
            vectors_dict = {day_a.name: self.analyzer.find_vector_dict([day_a, day_b], food=True)
                            for day_a, day_b in zip(self.days_a, self.days_b)}
        else:
            vectors_dict = {day.name: self.analyzer.find_vector_dict(day) for day in self.days_a}

        np.save(vectors_location, vectors_dict)


def main():
    """Define the axes for every mouse that has the chosen optogenetic week."""
    for mouse_path in MICE:
        if WEEK in mouse_path.keys():
            mouse = Mouse(mouse_path, mouse_path[DAYS], mouse_path[WEEK])
            process = OptoAxes(mouse, vector_name=AXES_VECTOR, food=REWARD == 'food')
            process.run()
            print(f'finished processing {mouse.name}')


if __name__ == '__main__':
    main()
