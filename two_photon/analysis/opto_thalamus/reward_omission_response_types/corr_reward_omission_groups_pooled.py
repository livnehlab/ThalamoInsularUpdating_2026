"""Reward and omission responses before the light against after it, by response group.

For every cell of the similar and the not similar groups of classify_cells.py, the mean
phase response of dict_phases_over_time.py is taken before the first light and after the
last one, on rewarded and on omitted trials. The cells of all mice are pooled, and the
before-after slope of each control day is compared with the opto day.
"""
import numpy as np
import pandas as pd
from os.path import join
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.opto_thalamus.opto_analyzer import N_TRIALS_BEFORE, N_TRIALS_AFTER

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'cell_types', 'reward_omission_corr')
GROUPS = ['similar', 'not_similar']

N_AFTER_OMISSION = 5


class CorrRewardOmissionGroups(ExperimentConstants):
    """The before and after light responses of one mouse, by group and day."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.days = [day for day in self.mouse.days if day.name[-1] != 'b']
        self.reward = reward
        self.week_data = mouse.week.data_dir_path

    def find_indexes(self, day, reward_index, omission_index):
        """Positions of the baseline and after light trials within reward_index and omission_index.

        The baseline omissions are given as their number, since they are the first ones of the day.
        When too few trials follow the last light, the last ones of the day are taken instead.
        """
        trials_type = day.load_data_dict()['trials_classification']
        opto_trigger = np.where(trials_type == day.opto_trigger)[0]
        n_bl_reward = N_TRIALS_BEFORE[self.reward]
        n_after_reward = N_TRIALS_AFTER[self.reward]

        bl_reward = [i for i, v in enumerate(reward_index) if v < opto_trigger[0]][-n_bl_reward:]
        after_reward = [i for i, v in enumerate(reward_index) if v > opto_trigger[-1]][:n_after_reward]

        bl_omission = len([i for i in omission_index if i < opto_trigger[0]])
        after_omission = [i for i, v in enumerate(omission_index) if v > opto_trigger[-1]][:N_AFTER_OMISSION]

        if len(after_omission) < N_AFTER_OMISSION:
            after_omission = np.arange(len(omission_index))[-N_AFTER_OMISSION:]
        if len(after_reward) < n_after_reward:
            after_reward = np.arange(len(reward_index))[-n_after_reward:]

        return bl_reward, after_reward, bl_omission, after_omission

    def analyze_day(self, day, reward, omission, reward_index, omission_index):
        """The mean baseline and after light response of every cell, on rewards and on omissions."""
        bl_reward_index, after_reward_index, len_bl_omission, after_omission_index = self.find_indexes(
            day, reward_index, omission_index)

        bl_reward_cells = []
        after_reward_cells = []
        bl_omission_cells = []
        after_omission_cells = []

        for cell in range(len(reward)):
            bl_reward_cells.append(np.mean([reward[cell][i] for i in bl_reward_index]))
            after_reward_cells.append(np.mean([reward[cell][i] for i in after_reward_index]))
            bl_omission_cells.append(np.mean(omission[cell][:len_bl_omission]))
            after_omission_cells.append(np.mean([omission[cell][i] for i in after_omission_index]))

        return [bl_reward_cells, after_reward_cells], [bl_omission_cells, after_omission_cells]

    def run(self):
        """The baseline and after light responses of every group and day, rewards and omissions apart."""
        groups = np.load(join(self.week_data, 'cell_types', 'cell_types_omission.npy'), allow_pickle=True)[()]
        responses_trials = np.load(
            join(self.week_data, 'cell_types', 'dict_phase_responses_per_trial.npy'), allow_pickle=True)[()]
        days_responses = [self.analyze_day(
            day, responses_trials[f'day{i_day + 1}_reward'], responses_trials[f'day{i_day + 1}_omission'],
            responses_trials[f'day{i_day + 1}_reward_index'], responses_trials[f'day{i_day + 1}_omission_index'])
            for i_day, day in enumerate(self.days[:3])]

        data_r, data_o = [], []
        for group_name in GROUPS:
            group_data_r, group_data_o = [], []
            for day_i, (reward, omission) in enumerate(days_responses):
                cells_group = np.array(groups[f'day_{day_i + 1}'][group_name]).astype(int)
                group_data_r.append(
                    [[reward[0][cell] for cell in cells_group], [reward[1][cell] for cell in cells_group]])
                group_data_o.append(
                    [[omission[0][cell] for cell in cells_group], [omission[1][cell] for cell in cells_group]])
            data_r.append(group_data_r)
            data_o.append(group_data_o)

        print(f'finished data processing {self.mouse.name}')

        return data_r, data_o


def slope_interaction_pvalue(group_a, group_b):
    """p-value for the before*group interaction term comparing two groups' regression slopes."""
    df = pd.DataFrame({
        'before': np.hstack([group_a[0], group_b[0]]),
        'after': np.hstack([group_a[1], group_b[1]]),
        'group': ['A'] * len(group_a[0]) + ['B'] * len(group_b[0])
    })
    df['group_binary'] = df['group'].map({'A': 0, 'B': 1})
    model = smf.ols('after ~ before * group_binary', data=df).fit()
    return model.pvalues['before:group_binary']


def calculate_significance_slope(days, pairs, correct=True):
    """Compare regression slopes for the requested pairs of days, e.g. [('c1', 'c2'), ('c1', 'opto')],
    via an interaction term.

    Holm-Bonferroni corrects across all requested pairs when correct is set and more than one
    pair is given. Returns {'c1-c2': p, ...} with the corrected (or raw) p-values.
    """
    c1, c2, opto = days
    group_map = {'c1': c1, 'c2': c2, 'opto': opto}

    raw_p, labels = [], []
    for a, b in pairs:
        raw_p.append(slope_interaction_pvalue(group_map[a], group_map[b]))
        labels.append(f'{a}-{b}')

    if correct and len(raw_p) > 1:
        _, corrected_p, _, _ = multipletests(raw_p, alpha=0.05, method='holm')
    else:
        corrected_p = raw_p

    return {label: round(p, 4) for label, p in zip(labels, corrected_p)}


def _group_value(data):
    """Regression slope for a single [before, after] group."""
    return np.polyfit(data[0], data[1], 1)[0]


def barplot_pooled(responses, reward):
    """Bars of the control days' mean and the opto day, per group and response.

    All 3 pairs of days are compared (c1-c2, c1-opto, c2-opto), Holm-Bonferroni corrected,
    while the bars show the mean of the two control days against the opto day.
    """
    analysis_type = 'slope'
    pairs = [('c1', 'c2'), ('c1', 'opto'), ('c2', 'opto')]
    highest_value = max([max([_group_value(d) for d in response]) for response in responses])

    days_names = ['control', 'opto']
    titles = ['reward similar', 'reward not similar', 'omission similar', 'omission not similar']

    plt.figure(figsize=[32, 28])
    # Total cells over all groups, per day (reward and omission hold the same cells, so only the reward ones are counted)
    total_cells = [sum(len(responses[i_group][day][0]) for i_group in range(len(GROUPS))) for day in range(3)]
    plt.suptitle(f'Summary pooled {reward} {analysis_type} omission by groups\n'
                 f'total cells (all groups): c1={total_cells[0]}, c2={total_cells[1]}, opto={total_cells[2]}',
                 fontsize=24)
    for r_type in range(len(titles)):
        data = responses[r_type]
        p = calculate_significance_slope(data, pairs)

        values_days = [_group_value(d) for d in data]
        final_values = [np.mean([values_days[0], values_days[1]]), values_days[2]]
        n_cells = [len(day[0]) for day in data]  # cells pooled on c1, c2 and opto
        title = (f'{reward} {titles[r_type]}: '
                 f"c1-c2: {p['c1-c2']}, c1-opto: {p['c1-opto']}, c2-opto: {p['c2-opto']}\n"
                 f'cells: c1={n_cells[0]}, c2={n_cells[1]}, opto={n_cells[2]}')

        plt.subplot(2, 2, r_type + 1)
        plt.title(title, fontsize=18)
        plt.bar(days_names, final_values, color=['gray', 'darkred'])
        plt.yticks(fontsize=20)
        plt.xticks(fontsize=20)
        plt.ylim(0, highest_value + 0.1)

    plt.savefig(join(PATH, f'summary_pooled_{reward}_{analysis_type}_omission_by_groups.jpg'))
    plt.savefig(join(PATH, f'summary_pooled_{reward}_{analysis_type}_omission_by_groups.svg'))
    plt.close()


def mice_summary(rewards, omissions, reward_type):
    """Pool the cells of all mice, before against after the light, then the bar plots."""
    all_data = []
    for response in ['reward', 'omission']:
        mice = rewards
        if response == 'omission':
            mice = omissions

        for i in range(len(GROUPS)):
            day1_bl, day_1_light = [np.hstack([m[i][0][t] for m in mice if len(m[i][0][t]) > 0]) for t in range(2)]
            day2_bl, day_2_light = [np.hstack([m[i][1][t] for m in mice if len(m[i][1][t]) > 0]) for t in range(2)]
            day3_bl, day_3_light = [np.hstack([m[i][2][t] for m in mice if len(m[i][2][t]) > 0]) for t in range(2)]

            all_data.append([[day1_bl, day_1_light], [day2_bl, day_2_light], [day3_bl, day_3_light]])

    # The reward and the omission data hold the same cells, so the reward ones are counted
    for i_group, group in enumerate(GROUPS):
        n_cells = [len(day[0]) for day in all_data[i_group]]
        print(f'{reward_type} {group}: c1-{n_cells[0]}, c2-{n_cells[1]}, opto-{n_cells[2]}')
        print(f'mean: {np.mean(n_cells)}, std: {np.std(n_cells)}')

    barplot_pooled(all_data, reward_type)


def main():
    """Pool the mice of the optogenetic inhibition experiments and compare the days, for both rewards."""
    for reward in REWARDS:
        week_type = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        all_reward, all_omission, mice_names = [], [], []
        for mouse_dict in MICE:
            # YP84 has no omission trials in the water week
            if reward == 'water' and mouse_dict == MOUSE_YP84:
                continue
            # YP83 has a problem at the end of the opto day of the water week
            if reward == 'water' and mouse_dict == MOUSE_YP83:
                continue
            if week_type in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week_type])
                reward_response, omission_response = CorrRewardOmissionGroups(mouse, reward).run()
                all_reward.append(reward_response)
                all_omission.append(omission_response)
                mice_names.append(mouse.name)
        print(f'{reward}: {len(mice_names)} mice participated: {mice_names}')
        mice_summary(all_reward, all_omission, reward_type=reward)


if __name__ == '__main__':
    main()
