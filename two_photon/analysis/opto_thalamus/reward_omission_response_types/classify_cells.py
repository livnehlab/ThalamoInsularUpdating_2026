"""Groups the cells of each day by how their omission response relates to their reward response.

Reads the phase-by-phase classification of calculate_similarity_reward_omission.py and the
significant reward and omission cells of the week. For every cell it picks the phase that
fits best, and sorts the cells into similar, not similar and no response. Saves the groups
next to the week data and plots them as a heatmap per mouse.

Cells significant to reward only, whose omission response is not similar, are left out
everywhere: with few omission trials, their omission response cannot be
told from no response.
"""
import numpy as np
import pandas as pd
import seaborn as sns
from os.path import join
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'cell_types', 'heatmaps')
PHASE_SEC = 5  # the length of the phase window
GROUPS = ['similar', 'not_similar', 'no_response']


class RewardsPhasesVisualize(ExperimentConstants):
    """The response groups of one mouse, for every day of the week."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.reward = reward
        self.week_data = mouse.week.data_dir_path
        self.phase_frames = int(PHASE_SEC * mouse.sec_hz)

    def plot_configurations(self, activity, section_sizes, labels, length_x):
        """One day's heatmap, the reward and omission traces side by side, a band per group."""
        section_boundaries = np.cumsum(section_sizes)
        min_value = np.percentile(activity.to_numpy(), 3)
        max_value = np.percentile(activity.to_numpy(), 95)
        norm = TwoSlopeNorm(vmin=min_value, vcenter=0, vmax=max_value)
        color = sns.diverging_palette(255, 10, sep=30, n=150, as_cmap=True)
        img = plt.imshow(activity, cmap=color, norm=norm, aspect='auto', interpolation='nearest', rasterized=True)
        plt.colorbar(img)
        section_length = np.cumsum(length_x)
        x_ticks = [(section_length[i] - length_x[i] / 2) for i in range(len(length_x))]
        plt.xticks(x_ticks, ['Reward', 'Omission'], rotation=0, size=20)

        for boundary in section_boundaries[:-1]:
            plt.axhline(y=boundary, linewidth=1, color='black', linestyle='--')
        y_ticks = [(section_boundaries[i] - section_sizes[i] / 2) for i in range(len(labels))]
        plt.yticks(y_ticks, labels, rotation=0, size=20)

    def choose_best_amp_diff(self, amp_diff):
        """The phase whose amplitude difference ranks highest: 1, then -1, then -2."""
        if all(value == amp_diff[0] for value in amp_diff):
            return 0
        elif 1 in amp_diff:
            return np.where(np.array(amp_diff) == 1)[0][0]
        elif -1 in amp_diff:
            return np.where(np.array(amp_diff) == -1)[0][0]
        else:
            return np.where(np.array(amp_diff) == -2)[0][0]

    def pearson_amp_identify(self, phase_dict, sig_reward, sig_omission):
        """Per cell of one phase: whether it is similar, and how its omission amplitude differs.

        The amplitude difference is 1 for a larger omission response, -1 for a smaller one of
        the same sign, -2 for the opposite sign, and 0 when the cell is similar, its
        correlation is not significant, or it is not a significant reward or omission cell.
        """
        pearson = phase_dict['sig_pearson']
        amplitude = phase_dict['sig_amplitude']
        amplitude_size = phase_dict['amplitude']

        identical_responses = []
        for cell in range(len(pearson)):
            if pearson[cell] and amplitude[cell] and (cell in sig_reward or cell in sig_omission):
                identical_responses.append(True)
            else:
                identical_responses.append(False)

        same_pear_diff_amp = []
        for cell in range(len(pearson)):
            if pearson[cell] and not amplitude[cell] and (cell in sig_reward or cell in sig_omission):
                if amplitude_size[cell] >= 1:
                    same_pear_diff_amp.append(1)
                elif 0 < amplitude_size[cell] < 1:
                    same_pear_diff_amp.append(-1)
                elif amplitude_size[cell] < 0:
                    same_pear_diff_amp.append(-2)
                else:
                    raise ValueError(f'cell {cell}: omission amplitude {amplitude_size[cell]} has no class')
            else:
                same_pear_diff_amp.append(0)

        return identical_responses, same_pear_diff_amp

    def find_best_fitting_phase(self, phases, cells_classification, reward_cells, omission_cells):
        """For every cell, the phase that fits best, its similarity and amplitude class there, and its activity."""
        n_cells = len(cells_classification[phases[0]]['pearson'])

        diff_amp = []
        similar = []

        for phase in phases:
            same_response, same_amp = self.pearson_amp_identify(
                cells_classification[phase], reward_cells, omission_cells)
            similar.append(same_response)
            diff_amp.append(same_amp)

        selected_similarity = []
        selected_amplitude = []
        full_activity = []
        best_phase = []
        for cell in range(n_cells):
            if self.reward == 'water':
                relevant_phases = [0, 1]
            else:
                relevant_phases = [0, 1, 2]
            cell_binary = [similar[phase][cell] for phase in relevant_phases]
            cell_amplitude = [diff_amp[phase][cell] for phase in relevant_phases]

            # If nothing in the first two water phases, take the lick offset
            if self.reward == 'water' and not any(cell_binary) and (
                    similar[2][cell] or (not any(cell_amplitude) and diff_amp[2][cell])):
                selected_similarity.append(similar[2][cell])
                chosen_phase = 2

            # The same similarity in every phase
            elif all(value == cell_binary[0] for value in cell_binary):
                selected_similarity.append(cell_binary[0])
                chosen_phase = self.choose_best_amp_diff(cell_amplitude)

            # Similar in some phases only, so one of those
            else:
                highest_indexes = [index for index, value in enumerate(cell_binary) if value]
                selected_similarity.append(True)
                most_relevant = self.choose_best_amp_diff([cell_amplitude[i] for i in highest_indexes])
                chosen_phase = highest_indexes[most_relevant]

            best_phase.append(chosen_phase)
            selected_amplitude.append(diff_amp[chosen_phase][cell])
            concatenate_activity = np.hstack([
                cells_classification[phases[chosen_phase]]['activity'][cell][trial][0] for trial in range(2)])
            full_activity.append(concatenate_activity)

        return selected_similarity, selected_amplitude, full_activity, best_phase

    def find_significant_cells(self, i_day):
        """The significant reward and omission cells of one day."""
        dict_sig = np.load(join(self.week_data, 'significant_cells', 'smooth_significant_cells_responses.npy'),
                           allow_pickle=True)[()]
        reward_cells = dict_sig[f'day_{i_day + 1}']
        dict_sig_omission = np.load(
            join(self.week_data, 'significant_cells', 'smooth_significant_omission_cells.npy'), allow_pickle=True)[()]
        omission_cells = dict_sig_omission[f'day_{i_day + 1}']
        return reward_cells, omission_cells

    def classify_cells(self, similarity, amplitude, activity, reward_cells, omission_cells):
        """The cells of one day split into the groups of GROUPS, with their activity."""
        similar, not_similar, no_response = [], [], []
        similar_activity, not_similar_activity, no_response_activity = [], [], []

        for i in range(len(similarity)):
            if similarity[i]:
                similar.append(i)
                similar_activity.append(activity[i])

            elif i not in omission_cells and i not in reward_cells:
                no_response.append(i)
                no_response_activity.append(activity[i])

            # Correlated, but a different amplitude
            elif amplitude[i] != 0:
                not_similar.append(i)
                not_similar_activity.append(activity[i])

            # Reward only, left out
            elif i in reward_cells and i not in omission_cells:
                pass

            else:
                not_similar.append(i)
                not_similar_activity.append(activity[i])

        all_cells = [similar, not_similar, no_response]
        all_activity = [similar_activity, not_similar_activity, no_response_activity]
        return all_cells, all_activity

    def cells_activity_by_responses(self, groups_activity, len_trials):
        """The activity of all groups stacked, each group sorted by its mean reward response."""
        reordered_activity = []
        for group in groups_activity:
            relevant_reward = [c[:len_trials].mean() for c in group]
            sorted_index = sorted(range(len(relevant_reward)), key=lambda i: relevant_reward[i])
            reordered_activity.extend([group[i] for i in sorted_index])
        return pd.DataFrame(reordered_activity)

    def analyze_responses(self, i_day):
        """The groups of one day, their activity for the heatmap, and the best phase per cell."""
        reward_cells, omission_cells = self.find_significant_cells(i_day)
        cells_classification = np.load(join(self.week_data, 'cell_types', 'pearson_amp_classification_baseline.npy'
                                            ), allow_pickle=True)[()][f'day_{i_day + 1}']

        if self.reward == 'water':
            response_types = ['first_water', 'reward_water', 'last_water']
        else:
            response_types = ['lick_food', 'cue_food', 'reward_food']

        summary_similarity, summary_amplitude, full_activity, best_phase = self.find_best_fitting_phase(
            response_types, cells_classification, reward_cells, omission_cells)

        groups_indexes, groups_activity = self.classify_cells(
            summary_similarity, summary_amplitude, full_activity, reward_cells, omission_cells)

        activity_by_response = self.cells_activity_by_responses(groups_activity, self.phase_frames)

        return activity_by_response, groups_indexes, [self.phase_frames, self.phase_frames], best_phase

    def visualize_heatmap(self, days_data):
        """One heatmap per day, with the share of every group."""
        titles = ['Control1', 'Control2', 'Opto']
        labels = ['Similar %', 'Not \nsimilar %', 'No \nresponse %']

        plt.figure(figsize=(50, 18))
        plt.suptitle(f'{self.reward} {self.mouse.name} opto-omission classification', fontsize=30)

        for day_i in range(3):
            plt.subplot(1, 3, day_i + 1)
            plt.title(titles[day_i], fontsize=25)
            activity, indexes, length_trials = days_data[day_i]
            percentages = [round((len(i) / len(activity)) * 100) for i in indexes]
            final_labels = [f'{s}{v}' for s, v in zip(labels, percentages)]
            self.plot_configurations(activity, [len(i) for i in indexes], final_labels, length_trials)

        plt.savefig(join(PATH, f'{self.reward}_{self.mouse.name}_cell_types.jpg'))
        plt.close()

    def run(self):
        """Group the cells of every day, save the groups and plot them."""
        for_visualization = []
        all_days_classification = {}
        for i_day in range(3):
            activity, indexes, length_trials, best_phase = self.analyze_responses(i_day)
            day_dict = dict(zip(GROUPS, indexes))
            day_dict['best_phase'] = best_phase
            all_days_classification[f'day_{i_day + 1}'] = day_dict
            for_visualization.append([activity, indexes, length_trials])

        self.visualize_heatmap(for_visualization)
        np.save(join(self.week_data, 'cell_types', 'cell_types_omission.npy'), all_days_classification)
        print(f'finished data processing {self.mouse.name}')


def main():
    """Group the cells of every mouse of the optogenetic inhibition experiments, for both rewards."""
    for reward in REWARDS:
        week_type = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        for mouse_dict in OPTO_MICE:
            # YP84 has no omission trials in the water week
            if reward == 'water' and mouse_dict == MOUSE_YP84:
                continue
            if week_type in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week_type])
                RewardsPhasesVisualize(mouse, reward).run()


if __name__ == '__main__':
    main()
