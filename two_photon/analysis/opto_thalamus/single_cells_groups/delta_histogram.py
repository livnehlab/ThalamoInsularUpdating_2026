"""How far every cell's reward response changed over the day, as a histogram per day.

The change is the delta of the single cells scripts, start against end, signed so that 0 is
no change, above 0 a stronger response and below 0 a weaker one, whether the cell is excited
or inhibited. A cell whose response flipped sign lands below minus its start, as the weakest.
All cells are included, and only the long-term effect window is plotted.
"""

import numpy as np
import matplotlib.pyplot as plt
from os.path import join

from core.config import *
from core.mouse import Mouse
from analysis.opto_thalamus.single_cells_groups.single_cells_analyzer import *

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'single_cells', 'histogram')
DAY_LABELS = ['day 1', 'day 2', 'day 3 (opto)']

N_DAYS = 3  # the two control days and the opto day
N_BINS = 40


def delta_histogram(start_means, end_means):
    """The change of every cell from start to end, positive when its response grew in size.

    The change is taken in the direction of the start response, so a flip of sign counts as
    weaker than losing the response altogether. A start below 10% of the end has no reliable
    sign, and the end gives the direction instead.
    """
    start_means = np.asarray(start_means)
    end_means = np.asarray(end_means)

    start_negligible = np.abs(start_means) < NEGLIGIBLE_RATIO * np.abs(end_means)
    direction = np.where(start_negligible, np.sign(end_means), np.sign(start_means))

    return (end_means - start_means) * direction


class DeltaHistogram(SingleCellsAnalyzer):
    """The change over time of every cell of one mouse, per day."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(mouse.week, reward, *args, **kwargs)
        self.mouse = mouse
        self.days = [day for day in mouse.days if day.name[-1] != 'b']

    def run(self):
        if len(self.days) != N_DAYS:
            raise ValueError(
                f'{self.mouse.name}: expected {N_DAYS} days, got {len(self.days)}'
            )

        all_day_data = np.load(
            join(self.week.data_dir_path, 'dict_mean_responses_per_trial.npy'),
            allow_pickle=True
        )[()]

        deltas = []

        for day_i, day in enumerate(self.days):
            day_responses = all_day_data[f'day{day_i + 1}_reward']
            day_means = self.window_means(day, day_responses)

            deltas.append(
                delta_histogram(day_means['start'], day_means['long'])
            )

        print(f'finished data processing {self.mouse.name}')
        return {'deltas': deltas}


def plot_delta_histograms(results_by_reward, reward):
    """Plot the long-term delta histograms for all cells, pooling all mice."""

    day_colors = ['dimgray', 'darkgray', 'darkblue' if reward == 'water' else 'darkred']

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    fig.suptitle(
        f'{reward}: delta per cell (end against start), '
        'below 0 weaker, above 0 stronger',
        fontsize=15
    )

    days_deltas = []

    for day_idx in range(N_DAYS):
        day_deltas = [
            result['deltas'][day_idx]
            for result in results_by_reward
        ]
        days_deltas.append(np.concatenate(day_deltas))

    # The same bins for all three days, wide enough for every delta, centred on no change
    limit = max(np.max(np.abs(day_deltas)) for day_deltas in days_deltas)
    bins = np.linspace(-limit, limit, N_BINS + 1)

    title_stats = []

    for day_idx, day_deltas in enumerate(days_deltas):
        mean_delta = np.mean(day_deltas)
        std_delta = np.std(day_deltas)
        rms_delta = np.sqrt(np.mean(day_deltas ** 2))

        title_stats.append(
            f'{DAY_LABELS[day_idx]}: '
            f'mean={mean_delta:.2f}, '
            f'SD={std_delta:.2f}, '
            f'RMS={rms_delta:.2f}'
        )

        ax.hist(
            day_deltas,
            bins=bins,
            weights=np.full(len(day_deltas), 100 / len(day_deltas)),
            histtype='step',
            linewidth=2,
            color=day_colors[day_idx],
            label=DAY_LABELS[day_idx]
        )

    ax.axvline(0, color='black', linewidth=1, linestyle='--')
    ax.set_xlabel('Long-term delta (weaker < 0 < stronger)')
    ax.set_ylabel('% of cells')
    ax.set_title(
        f'n={len(days_deltas[0])}\n'
        + '\n'.join(title_stats),
        fontsize=10
    )
    ax.legend()

    plt.tight_layout()

    plt.savefig(join(PATH, f'DELTA_HISTOGRAM_{reward}_all_cells.jpg'))
    plt.close(fig)


def main():
    """Plot the long-term delta histograms for all cells, for both rewards."""

    for reward in REWARDS:
        days_key = f'opto_{reward}_days'
        week_key = f'opto_{reward}_week'

        results = []

        for mouse_dict in MICE:
            if week_key not in mouse_dict:
                continue

            mouse = Mouse(mouse_dict, mouse_dict[days_key], mouse_dict[week_key])
            result = DeltaHistogram(mouse, reward).run()

            # YP83 had a problem towards the end of its opto water day,
            if not (mouse_dict == MOUSE_YP83 and reward == 'water'):
                results.append(result)

        plot_delta_histograms(results, reward)


if __name__ == '__main__':
    main()
