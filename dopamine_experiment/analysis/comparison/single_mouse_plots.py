import numpy as np
import pandas as pd
from os.path import join
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

from core.configurations import *
from core.mouse import Mouse
from core.processor import Processor
from core.main_analyzer import MainAnalyzer


class CompareWaterFood(Processor):

    def __init__(self, mouse, *args, **kwargs):
        Processor.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.days = mouse.days
        self.n_trials = 40
        self.smoothing = 5
        self.analyzer = MainAnalyzer()

    def visualize(self, days_responses):
        """plot of drank/ate/neutral cue response, one panel per day."""
        save_path = join(FIGURES_PATH, 'traces_by_cue', f'{self.mouse.name}.jpg')
        trials_types = ['drank', 'ate', 'neutral']
        colors = ['darkblue', 'darkred', 'darkgreen']
        titles = ['day1-thirsty', 'day2-thirsty', 'day3-hungry', 'day4-hungry']

        fig = plt.figure(figsize=(27, 21))
        plt.suptitle(f'Water-food traces {self.mouse.name}', fontsize=30)

        for i in range(4):
            plt.subplot(2, 2, i + 1)
            plt.title(titles[i], fontsize=25)
            max_value = max([plot[0].max() for plot in days_responses[i] if len(plot[0]) > 0])
            min_value = min([plot[0].min() for plot in days_responses[i] if len(plot[0]) > 0])
            min_value_plot = min_value - abs(0.2 * min_value)
            max_value_plot = max_value * 1.2

            for j, plot in enumerate(days_responses[i]):
                if len(plot[0]) > 0:
                    plt.plot(plot[0], color=colors[j], label=trials_types[j])
                    plt.fill_between(np.arange(len(plot[0])), plot[0] - plot[1], plot[0] + plot[1], color=colors[j], alpha=0.3)
            plt.axvline(x=self.sec_hz * 2, linewidth=1, color='r', linestyle='--')
            plt.axvline(x=self.sec_hz * 4, linewidth=1, color='r', linestyle='--')
            max_length = max([len(p[0]) for p in days_responses[i] if len(p[0]) > 0])
            steps = np.arange(0, max_length + 10, self.sec_hz * 2)
            plt.xticks(steps, [int((i / self.sec_hz) - 2) for i in steps], fontsize=20)
            plt.ylim(min_value_plot, max_value_plot)
            plt.yticks(fontsize=20)
            plt.legend()

        plt.savefig(save_path)
        plt.close()

    def analyze_day(self, day):
        """Mean +/- SEM baseline-subtracted, smoothed trace for each of drank/ate/neutral trials on this day."""
        data = day.load_data_dict()
        activity_trials = data['data_trials']
        normalized_activity = self.analyzer.min_max_trace(activity_trials)
        trial_types = np.array(data['classification'])

        all_responses = []
        for trial_type in [day.drank, day.ate, day.neutral]:
            mean_response, std_response = [], []
            index = np.where(trial_types == trial_type)[0][:self.n_trials]
            if len(index):
                activity = pd.DataFrame([normalized_activity[i][:-self.sec_hz * 2] for i in index])
                bl_sub = activity.sub(activity.iloc[:, :self.sec_hz * self.sec_pre_trial].mean(axis=1), axis=0)
                mean_response = uniform_filter1d(bl_sub.mean(axis=0).values[:-self.sec_hz], self.smoothing)
                std_response = uniform_filter1d(
                    bl_sub.std(axis=0, ddof=0).values[:-self.sec_hz] / np.sqrt(len(bl_sub)), self.smoothing)
            all_responses.append([mean_response, std_response])
        return all_responses

    def analyze(self):
        days_responses = [self.analyze_day(day) for day in self.days]
        self.visualize(days_responses)
        print(f'finished analyzing {self.mouse.name}')


def main():
    for mouse_dict in ALL_MICE:
        mouse = Mouse(mouse_dict)
        CompareWaterFood(mouse).analyze()


if __name__ == '__main__':
    main()
