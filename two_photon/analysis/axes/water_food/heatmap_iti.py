"""Plot the ITI activity of two days of one mouse as heatmaps, cells sorted by their change.

    hunger and thirst week  day 2 (water) and day 4 (food).
    optogenetic weeks       days 1 and 2.

Each day is cut at the last trial used for its axis; a food day is session a up
to that trial followed by the start of session b used for the axis. The ITIs are
averaged into 1-s bins, smoothed and z-scored per cell. Cells are sorted, in
both days, by their change on the first day: the mean of the last fifth minus
the mean of the first fifth. Reads the ITI dictionary and the axes from the
'axes' folder of the week, and saves one figure per mouse under
RESULTS_PATH/axes/water_food/heatmaps_iti.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

PATH = join(RESULTS_PATH, 'axes', 'water_food', 'heatmaps_iti')
ITI_SEC = 3
SMOOTH_BINS = 10  # smoothing window, in 1-s bins
VLIMS = [(0.8, 0.80001), (0.95, 0.950001)]  # gray-scale limits of the z-scored heatmap: first day, second day

plt.rcParams['svg.fonttype'] = 'none'


class BetweenDaysITIHeatmap(ExperimentConstants):
    """ITI heatmaps of two days of one mouse.

    week_type is 'main' for the hunger and thirst week, or 'water' / 'food' for
    an optogenetic week.
    """

    def __init__(self, mouse, week_type, *args, **kwargs):
        ExperimentConstants.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.days = mouse.days
        self.sec_hz = mouse.sec_hz
        self.week_type = week_type
        self.iti_size = int(ITI_SEC * mouse.sec_hz)

        self.iti_dict_path = join(mouse.week.data_dir_path, 'axes', f'{mouse.name}_iti_dict.npy')
        self.axes_dict_path = join(mouse.week.data_dir_path, 'axes', 'axes_vector_neutral.npy')

    def trim(self, data, day_name, iti_dict, vectors_dict):
        """Keep the ITIs before the last trial used for the axis."""
        if day_name[-1] == 'a':
            last_trial = vectors_dict[day_name]['last_index_vector'][0]
        elif day_name[-1] == 'b':
            last_trial = vectors_dict[day_name[:-1] + 'a']['last_index_vector'][1]
        else:
            last_trial = vectors_dict[day_name]['last_index_vector']
        n_trials = np.where(iti_dict[day_name]['relevant_trials'] == last_trial)[0][0]
        return data.iloc[:, :n_trials * self.iti_size]

    def find_b_session(self, day):
        """Return the session b that follows the session a of a food day, or None (water days have no b)."""
        names = [d.name for d in self.days]
        index = names.index(day.name)
        if index + 1 < len(self.days) and names[index + 1][-1] == 'b':
            return self.days[index + 1]
        return None

    def bin(self, df):
        """Average into 1-s bins, dropping the remainder."""
        hz = self.sec_hz
        n_bins = df.shape[1] // hz
        arr = df.iloc[:, :n_bins * hz].values.reshape(df.shape[0], n_bins, hz)
        return pd.DataFrame(arr.mean(axis=2))

    def smooth(self, df):
        """Uniform smoothing of every cell over SMOOTH_BINS bins."""
        smoothed = np.array([uniform_filter1d(row, size=SMOOTH_BINS) for row in df.values])
        return pd.DataFrame(smoothed, index=df.index)

    def zscore(self, df):
        """Z-score every cell."""
        mean = df.mean(axis=1)
        std = df.std(axis=1).replace(0, 1)
        return df.sub(mean, axis=0).div(std, axis=0)

    def sort_by_delta(self, dfs):
        """Sort the cells of every day by their change on the first day: last fifth minus first fifth."""
        ref = dfs[0]
        window = ref.shape[1] // 5
        delta = ref.iloc[:, -window:].mean(axis=1) - ref.iloc[:, :window].mean(axis=1)
        sorted_idx = delta.sort_values(ascending=True).index
        return [df.reindex(sorted_idx).reset_index(drop=True) for df in dfs]

    def process_day(self, day, iti_dict, vectors_dict):
        """Trim, add the start of b on a food day, bin, smooth and z-score one day."""
        trimmed = self.trim(pd.DataFrame(iti_dict[day.name]['iti_df']), day.name, iti_dict, vectors_dict)

        day_b = self.find_b_session(day)
        if day_b is not None:
            trimmed_b = self.trim(pd.DataFrame(iti_dict[day_b.name]['iti_df']), day_b.name, iti_dict, vectors_dict)
            trimmed = pd.concat([trimmed, trimmed_b], axis=1, ignore_index=True)

        return self.zscore(self.smooth(self.bin(trimmed)))

    def get_titles(self):
        """Titles of the two panels."""
        if self.week_type == 'main':
            return ['day2 — water', 'day4 — food']
        return [f'day1 — {self.week_type}', f'day2 — {self.week_type}']

    def set_xticks(self, ax, n_bins):
        """Label the x axis in seconds (1 bin = 1 s)."""
        positions = np.linspace(0, n_bins - 1, 7).astype(int)
        ax.set_xticks(positions)
        ax.set_xticklabels(positions)

    def visualize(self, dfs):
        """Plot the two days one above the other."""
        fig, axes = plt.subplots(2, 1, figsize=(21, 10))
        fig.suptitle(f'{self.mouse.name} — ongoing ITI activity ({self.week_type} week)', fontsize=28, y=1.01)

        for ax, df, title, (vmin, vmax) in zip(axes, dfs, self.get_titles(), VLIMS):
            data = df.to_numpy()
            ax.imshow(data, cmap='gray_r', aspect='auto', interpolation='nearest', rasterized=True,
                      vmin=vmin, vmax=vmax)
            ax.set_title(title, fontsize=18)
            ax.set_xlabel('Time (s)', fontsize=13)
            ax.set_ylabel('Neuron (sorted by delta activity)', fontsize=13)
            self.set_xticks(ax, data.shape[1])

        fig.tight_layout()
        fig.savefig(join(PATH, f'{self.mouse.name}_{self.week_type}_iti_heatmap.jpg'), bbox_inches='tight')
        fig.savefig(join(PATH, f'{self.mouse.name}_{self.week_type}_iti_heatmap.svg'), bbox_inches='tight')
        plt.close(fig)

    def get_relevant_days(self):
        """Days 2 and 4 of the hunger and thirst week, or days 1 and 2 of an optogenetic week."""
        if self.week_type == 'main':
            return [self.days[1], self.days[3]]
        return [d for d in self.days if d.name[-1] != 'b'][:2]

    def run(self):
        """Process both days, sort the cells and plot."""
        iti_dict = np.load(self.iti_dict_path, allow_pickle=True)[()]
        vectors_dict = np.load(self.axes_dict_path, allow_pickle=True)[()]
        dfs = [self.process_day(day, iti_dict, vectors_dict) for day in self.get_relevant_days()]
        self.visualize(self.sort_by_delta(dfs))


def main():
    """Plot the water optogenetic week of the example mouse."""
    for mouse_p in [MOUSE_SS6]:
        if 'opto_water_week' in mouse_p.keys():
            mouse = Mouse(mouse_p, mouse_p['opto_water_days'], mouse_p['opto_water_week'])
            BetweenDaysITIHeatmap(mouse, week_type='water').run()
            print(f'finished processing {mouse.name}')


if __name__ == '__main__':
    main()
