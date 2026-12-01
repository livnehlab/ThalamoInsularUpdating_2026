"""Activity of one example cell through the light, on the control day against the opto day."""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join

from core.config import *
from core.mouse import Mouse
from analysis.opto_thalamus.opto_analyzer import OptoAnalyzer

plt.rcParams['svg.fonttype'] = 'none'

MICE = [MOUSE_YP79]
DAYS = 'opto_no_behavior_days'

PATH = join(RESULTS_PATH, 'opto_thalamus', 'no_behavior_single_neurons')
CELL = 19  # the cell the figure is made of

SEC_LIGHT_DURATION = 60 * 2  # the light stays on for two minutes from each onset


def single_cell_plots(mouse, control, opto, opto_onsets):
    """The cell through the whole recording of each day, with the light marked on it."""
    plt.figure(figsize=(30, 24))
    plt.suptitle(f'cell: {CELL}', fontsize=30)

    for i_day, (title, day_data) in enumerate([('Control', control), ('Opto', opto)]):
        plt.subplot(2, 1, i_day + 1)
        plt.title(title, fontsize=25)
        plt.plot(day_data)
        for onset in opto_onsets:
            plt.axvline(x=onset, color='red')
            plt.axvline(x=onset + mouse.sec_hz * SEC_LIGHT_DURATION, color='green', linestyle='--')
        plt.yticks(fontsize=15)
        plt.xticks(fontsize=15)

    plt.savefig(join(PATH, f'{mouse.name}_cell_{CELL}.jpg'))
    plt.close()


def process_day(day, opto_onsets):
    """The example cell of one day, normalized to the baseline before the light."""
    return OptoAnalyzer(day.sec_hz).load_day_data(day, opto_onsets).iloc[CELL]


def main():
    """Plot the example cell of every mouse."""
    for mouse_dict in MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS])
        control_day, opto_day = mouse.days
        # The control day holds no light, so the onsets of the opto day mark the same stretch of it
        opto_onsets = np.load(join(opto_day.data_dir_path, 'opto_data', 'opto_frames.npy'))
        control = process_day(control_day, opto_onsets)
        opto = process_day(opto_day, opto_onsets)
        single_cell_plots(mouse, control, opto, opto_onsets)


if __name__ == '__main__':
    main()
