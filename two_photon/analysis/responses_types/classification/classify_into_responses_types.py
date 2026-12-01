"""Sorts the cells of the cell types experiment into response types.

Combines the output of calculate_similarity_by_shape_and_amplitude.py (which
pairs of rewarded, omission and surprise responses are alike in shape and
amplitude, per phase) and significant_cells.py (which trial types a cell
responds to). For each cell the best fitting phase is chosen, and the cell is
put into one of the groups: consummatory actions, consumption, predictions,
general, enhanced, suppressed, specific or signed prediction error, expected
reward, or no response. Done separately for the thirsty and the hungry day.

Saves cell_types_classification.npy in the week data folder, read by most of
responses_types. Part of responses_types/classification.
"""
import numpy as np
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer

DAYS = 'cell_types_days'
WEEK = 'cell_types_week'


class ResponseTypes(Visualizer):
    """Sorts the cells of one mouse into response types."""

    def __init__(self, mouse):
        super().__init__(mouse.sec_hz)
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path

    def chose_best_amp_diff(self, amp_diff):
        """Pick the phase whose amplitude differences say the most.

        amp_diff holds one [reward-omission, reward-surprise] pair per phase.
        Prefers the phase with the most differences, then the one with an
        enhanced response, then the one with any enhanced or suppressed
        response, and otherwise the first phase.
        """
        # If none significant
        if not any(np.hstack(amp_diff)):
            return 0
        # If all identical
        if sum([i == amp_diff[0] for i in amp_diff]) == len(amp_diff):
            return 0
        # Check for none zero values
        non_zero_values = [np.count_nonzero(phase) for phase in amp_diff]
        index_highest_non_zero = [i for i in range(len(non_zero_values)) if non_zero_values[i] == max(non_zero_values)]
        if len(index_highest_non_zero) == 1:
            return index_highest_non_zero[0]
        # Check amplitude with enhanced pe
        amp_with_1 = [np.count_nonzero(1 in amp_diff[i]) for i in index_highest_non_zero]
        index_highest_1 = [i for i in range(len(amp_with_1)) if amp_with_1[i] == max(amp_with_1) and amp_with_1[i] > 0]
        if len(index_highest_1) == 1:
            return index_highest_non_zero[index_highest_1[0]]
        # check amplitude with any 1
        amp_with_any1 = [sum([np.count_nonzero(1 in amp_diff[i]), np.count_nonzero(-1 in amp_diff[i])])
                         for i in index_highest_non_zero]
        index_highest_any1 = [i for i in range(len(amp_with_any1))
                              if amp_with_any1[i] == max(amp_with_any1) and amp_with_any1[i] > 0]
        if len(index_highest_any1) == 1:
            return index_highest_non_zero[index_highest_any1[0]]
        return index_highest_non_zero[0]

    def find_relevant_pe_responses(self, classification, amp, responses):
        """For each prediction error cell, which trial types carry its prediction error.

        Returns [omission, surprise] per cell, 1 where relevant, None for cells
        that are not prediction error cells, and 'problem' where none of the
        rules applies.
        """
        # 0-licks_cells, 1-reward_cells, 2-predictions_cells, 3-general_pe_cells, 4-enhanced_pe_cells,
        # 5-suppressed_pe_cells, 6-specific_pe_cells, 7-signed_pe_cells, 8-expected_cells, 9-no_response_cells
        pe_cells = np.hstack([classification[i] for i in [4, 5, 6, 7]])
        relevant_response = []
        for i in range(len(responses)):
            if i in classification[3]:
                relevant_response.append([1, 1])
            elif i in pe_cells:
                # appear in a main group
                if i in classification[1]:
                    relevant_response.append([1, 0])
                elif i in classification[2]:
                    relevant_response.append([0, 1])

                # Only one trial type is relevant
                elif amp[i][0] != 0 and amp[i][1] == 0:
                    relevant_response.append([1, 0])
                elif amp[i][0] == 0 and amp[i][1] != 0:
                    relevant_response.append([0, 1])

                # Enhanced
                elif i in classification[4]:
                    if amp[i][0] == 1:
                        relevant_response.append([1, 0])
                    elif amp[i][1] == 1:
                        relevant_response.append([0, 1])
                    else:
                        relevant_response.append('problem')

                # suppressed
                elif i in classification[5]:
                    if amp[i][0] == -1:
                        relevant_response.append([1, 0])
                    elif amp[i][1] == -1:
                        relevant_response.append([0, 1])
                    else:
                        relevant_response.append('problem')

                # specific
                elif i in classification[6]:
                    omission = responses[i][1] == 1 or amp[i][0] == -2
                    surprise = responses[i][2] == 1 or amp[i][1] == -2
                    relevant_response.append([int(omission), int(surprise)])

                elif i in classification[7]:
                    relevant_response.append([1, 1])

            else:
                relevant_response.append(None)

        return relevant_response

    def reorder_reward_by_responses(self, all_phases, responses, activity, diff_amp, combined_phases, reward_low_sig):
        """Put every cell into its response type group.

        all_phases is the Pearson pattern of the chosen phase, responses the
        trial types the cell responds to, and diff_amp its amplitude
        differences (1 enhanced, -1 suppressed, -2 opposite sign).
        """
        licks_pearson_patterns = [[1, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]]
        reward_pearson_pattern = [0, 1, 0]
        predictions_pearson = [1, 0, 0]
        general_pe_pearson = [0, 0, 1]
        prediction_error_responses = [[1, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 0], [0, 0, 1], [0, 1, 1]]
        expected_reward_responses = [1, 0, 0]

        licks_cells = []
        reward_cells = []
        predictions_cells = []
        general_pe_cells = []
        enhanced_pe_cells = []
        suppressed_pe_cells = []
        signed_pe_cells = []
        specific_pe_cells = []
        expected_cells = []
        no_response_cells = []
        licks_activity = []
        reward_activity = []
        prediction_activity = []
        general_pe_activity = []
        enhanced_pe_activity = []
        suppressed_pe_activity = []
        signed_pe_activity = []
        specific_pe_activity = []
        expected_activity = []
        no_response_activity = []

        for i in range(len(responses)):
            # Identical pearson patterns
            if all_phases[i] in licks_pearson_patterns:
                licks_cells.append(i)
                licks_activity.append(activity[i])

            # Consumption pattern
            elif all_phases[i] == reward_pearson_pattern:
                reward_cells.append(i)
                reward_activity.append(activity[i])
                if diff_amp[i][0] == 1:
                    enhanced_pe_cells.append(i)
                    enhanced_pe_activity.append(activity[i])
                elif diff_amp[i][0] == -1:
                    suppressed_pe_cells.append(i)
                    suppressed_pe_activity.append(activity[i])
                elif diff_amp[i][0] == -2:
                    specific_pe_cells.append(i)
                    specific_pe_activity.append(activity[i])
                # Make sure the cell's significant response isn't due to a later similar response phase
                elif responses[i][1] == 1 and not combined_phases[i][0]:
                    specific_pe_cells.append(i)
                    specific_pe_activity.append(activity[i])

            # Prediction pattern
            elif all_phases[i] == predictions_pearson:
                predictions_cells.append(i)
                prediction_activity.append(activity[i])
                if diff_amp[i][1] == 1:
                    enhanced_pe_cells.append(i)
                    enhanced_pe_activity.append(activity[i])
                elif diff_amp[i][1] == -1:
                    suppressed_pe_cells.append(i)
                    suppressed_pe_activity.append(activity[i])
                elif diff_amp[i][1] == -2:
                    specific_pe_cells.append(i)
                    specific_pe_activity.append(activity[i])
                # Make sure the cell's significant response isn't due to a later similar response phase
                elif responses[i][2] == 1 and not combined_phases[i][1]:
                    specific_pe_cells.append(i)
                    specific_pe_activity.append(activity[i])

            # General prediction errors pattern
            elif all_phases[i] == general_pe_pearson:
                general_pe_cells.append(i)
                general_pe_activity.append(activity[i])

            # Unclassified prediction errors pattern
            elif diff_amp[i] != [0, 0]:
                if diff_amp[i] == [-1, 1] or diff_amp[i] == [1, -1]:
                    signed_pe_cells.append(i)
                    signed_pe_activity.append(activity[i])

                else:
                    if 1 in diff_amp[i]:
                        enhanced_pe_cells.append(i)
                        enhanced_pe_activity.append(activity[i])
                    if -1 in diff_amp[i]:
                        suppressed_pe_cells.append(i)
                        suppressed_pe_activity.append(activity[i])
                    if -2 in diff_amp[i]:
                        specific_pe_cells.append(i)
                        specific_pe_activity.append(activity[i])

            elif responses[i] in prediction_error_responses:
                specific_pe_cells.append(i)
                specific_pe_activity.append(activity[i])

            # Expected reward cells
            elif responses[i] == expected_reward_responses and i in reward_low_sig:
                expected_cells.append(i)
                expected_activity.append(activity[i])

            else:
                no_response_cells.append(i)
                no_response_activity.append(activity[i])

        all_cells = [
            licks_cells, reward_cells, predictions_cells, general_pe_cells, enhanced_pe_cells, suppressed_pe_cells,
            specific_pe_cells, signed_pe_cells, expected_cells, no_response_cells]
        all_activity = [
            licks_activity, reward_activity, prediction_activity, general_pe_activity, enhanced_pe_activity,
            suppressed_pe_activity, specific_pe_activity, signed_pe_activity, expected_activity, no_response_activity]

        relevant_pe = self.find_relevant_pe_responses(all_cells, diff_amp, responses)

        return all_cells, all_activity, relevant_pe

    @staticmethod
    def pearson_significance(phase_dict, sig_rewards, sig_omissions, sig_surprises):
        """Which response pairs of each cell are alike, in one phase.

        A pair counts when its Pearson correlation and amplitude are both
        significant and the cell responds in at least one of the two trial
        types. Also returns, for the reward-omission and reward-surprise pairs
        alike in shape only, whether the second response is bigger (1),
        smaller (-1) or of opposite sign (-2).
        """
        pearson = phase_dict['sig_pearson']
        amplitude = phase_dict['sig_amplitude']
        amplitude_size = phase_dict['amplitude']
        cells_binary = []

        for cell in range(len(pearson)):
            cell_responses = [0, 0, 0]
            if pearson[cell][0] and amplitude[cell][0] and (sig_rewards[cell] or sig_omissions[cell]):
                cell_responses[0] = 1
            if pearson[cell][1] and amplitude[cell][1] and (sig_rewards[cell] or sig_surprises[cell]):
                cell_responses[1] = 1
            if pearson[cell][2] and amplitude[cell][2] and (sig_omissions[cell] or sig_surprises[cell]):
                cell_responses[2] = 1
            cells_binary.append(cell_responses)

        same_pearson_different_amplitude = []
        for cell in range(len(pearson)):
            cell_same_pearson_bigger_amp = [0, 0]
            # Situation where significant reward-omission/surprise but higher amplitude
            if pearson[cell][0] and not amplitude[cell][0] and (sig_rewards[cell] or sig_omissions[cell]):
                if amplitude_size[cell][0] > 1:
                    cell_same_pearson_bigger_amp[0] = 1
                elif amplitude_size[cell][0] > 0:
                    cell_same_pearson_bigger_amp[0] = -1
                else:
                    cell_same_pearson_bigger_amp[0] = -2
            if pearson[cell][1] and not amplitude[cell][1] and (sig_rewards[cell] or sig_surprises[cell]):
                if amplitude_size[cell][1] > 1:
                    cell_same_pearson_bigger_amp[1] = 1
                elif amplitude_size[cell][1] > 0:
                    cell_same_pearson_bigger_amp[1] = -1
                else:
                    cell_same_pearson_bigger_amp[1] = -2
            same_pearson_different_amplitude.append(cell_same_pearson_bigger_amp)

        return cells_binary, same_pearson_different_amplitude

    def find_best_fitting_phase(self, phases, cells_classification, significant_cells, reward_type):
        """Choose, for every cell, the phase that best describes its responses.

        The phase with the most alike pairs wins. Ties are broken by the
        amplitude differences, or by the highest Pearson correlation. On the
        thirsty day the last lick phase is only used when no other phase has
        anything and all three of its pairs are alike.
        """
        sig_rewards = [int(b) for b in significant_cells[f'{reward_type}_rewards']]
        sig_omissions = [int(b) for b in significant_cells[f'{reward_type}_omissions']]
        sig_surprises = [int(b) for b in significant_cells[f'{reward_type}_surprises']]
        uncorrelated_responses = [[sig_rewards[i], sig_omissions[i], sig_surprises[i]]
                                  for i in range(len(sig_rewards))]
        pearsons = []
        diff_amp = []
        binary_pearsons = []

        for phase in phases:
            sig_pearson, sig_amp = self.pearson_significance(
                cells_classification[phase], sig_rewards, sig_omissions, sig_surprises)
            binary_pearsons.append(sig_pearson)
            diff_amp.append(sig_amp)
            pearsons.append(cells_classification[phase]['pearson'])

        selected_responses = []
        summary_diff_amplitude = []
        full_activity = []
        cells_chosen_phase = []
        for cell in range(len(sig_rewards)):

            if reward_type == 'water':
                relevant_phases = [0, 1]
            else:
                relevant_phases = [0, 1, 2]
            cell_pearsons = [pearsons[phase][cell] for phase in relevant_phases]
            cell_binary = [binary_pearsons[phase][cell] for phase in relevant_phases]

            # If nothing significant in water, take lick offset if all significant
            if sum(np.concatenate(cell_binary)) == 0 and reward_type == 'water' and sum(binary_pearsons[2][cell]) == 3 \
                    and not any(np.hstack([diff_amp[phase][cell] for phase in relevant_phases])):
                selected_responses.append(binary_pearsons[2][cell])
                chosen_phase = 2

            # Check if all correlation are identical
            elif all(sublist == cell_binary[0] for sublist in cell_binary):
                selected_responses.append(cell_binary[0])
                chosen_phase = self.chose_best_amp_diff([diff_amp[phase][cell] for phase in relevant_phases])

            else:
                max_sum = max(sum(sublist) for sublist in cell_binary)
                # Find indexes of correlations with most significant Pearson correlations
                highest_indexes = [index for index, sublist in enumerate(cell_binary) if sum(sublist) == max_sum]

                if len(highest_indexes) == 1:
                    selected_responses.append(cell_binary[highest_indexes[0]])
                    chosen_phase = highest_indexes[0]

                else:
                    # Get the correlations with similar pattern
                    highest_correlations = [cell_binary[j] for j in highest_indexes]
                    # Check if these highest patterns are identical
                    if all(sublist == highest_correlations[0] for sublist in highest_correlations):
                        selected_responses.append(highest_correlations[0])
                        most_relevant = self.chose_best_amp_diff([diff_amp[phase][cell] for phase in highest_indexes])
                        chosen_phase = highest_indexes[most_relevant]

                    else:
                        # Extract values where the binary correlation is 1
                        selected_values = []
                        for index in highest_indexes:
                            selected_values.append(
                                [value for binary, value in zip(cell_binary[index], cell_pearsons[index]) if binary == 1])

                        # Find the highest value in the selected values
                        highest_values_in_correlations = [max(values) for values in selected_values if values]

                        # Find the index of the highest value
                        highest_pearson_phase = highest_values_in_correlations.index(max(highest_values_in_correlations))
                        selected_responses.append(highest_correlations[highest_pearson_phase])
                        chosen_phase = highest_indexes[highest_pearson_phase]
            concatenate_activity = np.hstack([
                cells_classification[phases[chosen_phase]]['activity'][cell][trial][0] for trial in range(3)])
            full_activity.append(concatenate_activity)
            summary_diff_amplitude.append(diff_amp[chosen_phase][cell])
            cells_chosen_phase.append(chosen_phase)

        all_phases_combined = [[1 if any(values) else 0 for values in zip(*[phase[cell] for phase in binary_pearsons])]
                               for cell in range(len(sig_rewards))]
        return selected_responses, uncorrelated_responses, summary_diff_amplitude, all_phases_combined, full_activity, \
            cells_chosen_phase

    def analyze_reward_type(self, significant_cells, cells_classification, short_reward, reward_type):
        """Classify the cells of one day."""
        n_cells = len(significant_cells[f'{reward_type}_rewards'])
        significant_low_n = [i for i in range(n_cells) if short_reward[f'{reward_type}_rewards'][i]]

        if reward_type == 'water':
            summary_phases_pearson, uncorrelated_responses, summary_diff_amplitude, combined_phases, full_activity, \
                best_phase = self.find_best_fitting_phase(
                    ['first_water', 'reward_water', 'last_water'], cells_classification, significant_cells, reward_type)
        else:
            summary_phases_pearson, uncorrelated_responses, summary_diff_amplitude, combined_phases, full_activity, \
                best_phase = self.find_best_fitting_phase(
                    ['food_lick', 'food_cue', 'food_reward'], cells_classification, significant_cells, reward_type)

        groups_indexes, groups_activity, relevant_pe = self.reorder_reward_by_responses(
            summary_phases_pearson, uncorrelated_responses, full_activity, summary_diff_amplitude, combined_phases,
            significant_low_n)

        return groups_indexes, best_phase, relevant_pe

    def save_classification(self, water, food, best_phase_water, best_phase_food, pe_water, pe_food, n_cells):
        """Save the groups of both days, the chosen phases and the relevant prediction errors."""
        dict_classification = {
            'water_licks': water[0],
            'water_consumption': water[1],
            'water_predictions': water[2],
            'water_general_prediction_errors': water[3],
            'water_enhanced_prediction_errors': water[4],
            'water_suppressed_prediction_errors': water[5],
            'water_specific_prediction_errors': water[6],
            'water_signed_prediction_errors': water[7],
            'water_expected_rewards': water[8],
            'water_nothing': water[9],
            'food_licks': food[0],
            'food_consumption': food[1],
            'food_predictions': food[2],
            'food_general_prediction_errors': food[3],
            'food_enhanced_prediction_errors': food[4],
            'food_suppressed_prediction_errors': food[5],
            'food_specific_prediction_errors': food[6],
            'food_signed_prediction_errors': food[7],
            'food_expected_rewards': food[8],
            'food_nothing': food[9],
            'phases_water': best_phase_water,
            'phases_food': best_phase_food,
            'water_pe': pe_water,
            'food_pe': pe_food,
            'n_cells': n_cells
        }

        np.save(join(self.week_data, 'cell_types_classification.npy'), dict_classification)

    def analyze_rewards(self):
        """Classify both days."""
        significant_cells = np.load(join(self.week_data, 'significant_cells_responses.npy'), allow_pickle=True)[()]
        cells_classification = np.load(join(self.week_data, 'pearson_classification_final.npy'), allow_pickle=True)[()]
        short_rewards_significance = np.load(
            join(self.week_data, 'low_trials_reward_significance.npy'), allow_pickle=True)[()]

        indexes_water, best_phase_water, pe_water = \
            self.analyze_reward_type(significant_cells, cells_classification, short_rewards_significance, 'water')
        indexes_food, best_phase_food, pe_food = \
            self.analyze_reward_type(significant_cells, cells_classification, short_rewards_significance, 'food')

        return indexes_water, indexes_food, len(significant_cells['water_rewards']), best_phase_water, \
            best_phase_food, pe_water, pe_food

    def run(self):
        """Classify the cells of the mouse and save the result."""
        indexes_water, indexes_food, n_cells, best_phase_water, best_phase_food, pe_water, pe_food = \
            self.analyze_rewards()
        self.save_classification(
            indexes_water, indexes_food, best_phase_water, best_phase_food, pe_water, pe_food, n_cells)


def main():
    """Classify the cells of every mouse of the cell types experiment."""
    for mouse_dict in CELL_TYPES_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        ResponseTypes(mouse).run()
        print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()