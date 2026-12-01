"""Define the water and food axes of each mouse from its hunger and thirst week.

Each axis is a direction in population activity, taken from the ITIs of
neutral trials. The water axis comes from day 2, from its start to its end. The
food axis comes from day 4, from the start of session a (hungry) to the start of
session b (satiated but still engaged, before the disengagement at the end of a
session). Both are saved as 'axes_vector_neutral.npy' in the 'axes' folder of
the week, where create_dict_dot_product.py and the other scripts of water_food/
read them.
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

AXES_VECTOR = 'axes_vector_neutral.npy'


class WaterFoodAxes(ExperimentConstants):
    """Builds the water and food axes of one mouse."""

    def __init__(self, mouse, vector_name, *args, **kwargs):
        ExperimentConstants.__init__(self, *args, **kwargs)
        self.days = mouse.days
        self.vector_name = vector_name
        self.week = mouse.week
        self.analyzer = AxesAnalyzer(mouse.sec_hz)

    def run(self):
        """Compute both axes and save them, keyed by day 2 (water) and day 4a (food)."""
        vectors_location = join(self.week.data_dir_path, 'axes', self.vector_name)
        vectors_dict = {
            self.days[1].name: self.analyzer.find_vector_dict(self.days[1]),
            self.days[3].name: self.analyzer.find_vector_dict([self.days[3], self.days[4]], food=True),
        }

        np.save(vectors_location, vectors_dict)


def main():
    """Define the axes for every mouse that has a hunger and thirst week."""
    for mouse_path in MICE:
        if WEEK in mouse_path.keys():
            mouse = Mouse(mouse_path, mouse_path[DAYS], mouse_path[WEEK])
            process = WaterFoodAxes(mouse, vector_name=AXES_VECTOR)
            process.run()
            print(f'finished processing {mouse.name}')


if __name__ == '__main__':
    main()
