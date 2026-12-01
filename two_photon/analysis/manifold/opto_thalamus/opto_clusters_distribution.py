"""Compare how clusters are occupied in reward trials with and before the light.

For every mouse of the water and food consumption experiments with optogenetic
inhibition, and for the control day and the opto day, compares the cluster
occupancy of the reward trials with the light and of the reward trials before
the first light, with a cosine similarity per cluster. Compares the control and
opto days across mice with a paired t-test. With ISOMAP set, the Isomap
manifolds are used instead of the Laplacian eigenmaps ones.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.manifold.manifold_analyzer import clusters_similarity
from analysis.manifold.opto_thalamus.opto_trial_types import OptoTrialTypes

REWARDS = ['water', 'food']

ISOMAP = False
if ISOMAP:
    SAVE_PATH = join(RESULTS_PATH, 'opto_thalamus', 'manifold_isomap', 'distribution_similarity')
else:
    SAVE_PATH = join(RESULTS_PATH, 'opto_thalamus', 'manifold', 'distribution_similarity')

plt.rcParams['svg.fonttype'] = 'none'


class ClustersDistribution(ExperimentConstants):
    """Cluster occupancy similarity of reward trials with and before the light, for one mouse."""

    def __init__(self, mouse, reward):
        super().__init__()
        self.mouse = mouse
        self.reward = reward

    def calculate_similarity(self, light, no_light):
        """Mean cosine similarity of the cluster occupancy of two sets of trials."""
        compared = clusters_similarity(light, no_light)
        return np.mean([similarity for _, _, _, similarity in compared])

    def run(self):
        """Similarity of the reward trials with and before the light, on the control day and the opto day."""
        control_responses, opto_responses = OptoTrialTypes(
            self.mouse, self.reward, isomap=ISOMAP, do_visualize=False).run()
        control_reward_similarity = self.calculate_similarity(control_responses[0], control_responses[1])
        opto_reward_similarity = self.calculate_similarity(opto_responses[0], opto_responses[1])
        return control_reward_similarity, opto_reward_similarity


def all_mice_visualize(all_mice, reward):
    """Bar plot of the similarity of the control and opto days across mice, with a paired t-test."""
    labels = ['control_reward', 'opto_reward']

    control_values = [m[0] for m in all_mice]
    opto_values = [m[1] for m in all_mice]

    mean_mice = [np.mean(control_values), np.mean(opto_values)]
    sem_mice = [np.std(control_values) / np.sqrt(len(control_values)),
                np.std(opto_values) / np.sqrt(len(opto_values))]

    ttest = round(ttest_rel(control_values, opto_values)[1], 4)

    plt.figure(figsize=(12, 12))
    plt.suptitle(f'Summary {reward} distribution similarity. reward p={ttest}', size=30)

    plt.bar(labels, mean_mice, color=['dimgray', 'firebrick'],
            yerr=sem_mice, capsize=10, error_kw={'elinewidth': 2, 'capthick': 2})

    for mouse in all_mice:
        plt.plot(labels, [mouse[0], mouse[1]], c='gray', alpha=0.5)

    plt.ylabel('Similarity', fontsize=25)
    plt.ylim([-0.1, 1.1])
    plt.yticks([0, 0.5, 1], fontsize=20)
    plt.xticks(fontsize=20)

    plt.savefig(join(SAVE_PATH, f'summary_{reward}_similarity.jpg'))
    plt.savefig(join(SAVE_PATH, f'summary_{reward}_similarity.svg'))
    plt.close()


def main():
    """Compare the cluster occupancy of every mouse, then the control and opto days, for water and food."""
    for reward in REWARDS:
        week = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        all_mice_similarities = []
        for mouse_dict in OPTO_MICE:
            if days in mouse_dict:
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week])
                process = ClustersDistribution(mouse, reward)
                all_mice_similarities.append(process.run())
                print(f'finished mouse {mouse.name} {reward}')
        all_mice_visualize(all_mice_similarities, reward)


if __name__ == '__main__':
    main()
