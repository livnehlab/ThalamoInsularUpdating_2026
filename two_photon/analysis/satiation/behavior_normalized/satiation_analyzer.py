"""Helpers shared by the behaviour-normalized satiation scripts.

Each script matches trials on one behaviour and keeps its own matching rule. The
steps shared by all of them live here: averaging the matched trials per cell,
turning each comparison into a correlation and a slope across cells, and
summarizing those across mice with paired t-tests and a bar plot.
"""
import numpy as np
from statsmodels.stats.multitest import multipletests
from scipy.stats import ttest_rel

# Trials taken from the start and from the end of a session to compare satiation
N_TRIALS = 30
# Minimum number of matched trials for a mean response to be meaningful
MIN_MATCHED_TRIALS = 5
# Responses are min-max normalized per cell, so a mean response beyond this lies
# outside the cell's own activity range
MAX_ABS_RESPONSE = 1
# The usual consumption window after the reward onset, in seconds
CONSUMPTION_WINDOW_SEC = 2
INCLUSION_THRESHOLD = 0.3
# Condition pairs compared in the summary figure
PAIRS = [(0, 1), (1, 2), (0, 2)]


def matched_responses(full_index_start, full_index_end, relevant_trials_start, relevant_trials_end,
                      cells_responses_start, cells_responses_end):
    """Mean response of every cell over the matched trials of two groups.

    relevant_trials_end holds the kept trials of the end group, and
    relevant_trials_start the group of start trials matched to each of them. Returns
    the start and end responses, or two empty lists when too few trials were
    matched.
    """
    responses_start, responses_end = [], []
    if (len(relevant_trials_end) > MIN_MATCHED_TRIALS
            and len(set(np.hstack(relevant_trials_start))) > MIN_MATCHED_TRIALS):
        final_index_end = [i for i, v in enumerate(full_index_end) if v in relevant_trials_end]
        responses_end = [np.mean([cell[t] for t in final_index_end]) for cell in cells_responses_end]

        for cell in cells_responses_start:
            cell_start_responses = []
            for trials_group in relevant_trials_start:
                relevant_index_start = [i for i, v in enumerate(full_index_start) if v in trials_group]
                cell_start_responses.append(np.mean([cell[t] for t in relevant_index_start]))
            responses_start.append(np.mean(cell_start_responses))

    return responses_start, responses_end


def pairwise_ttests(mice_by_condition):
    """Paired t-tests between every pair of conditions, Holm corrected."""
    raw_pvals = [ttest_rel(mice_by_condition[i], mice_by_condition[j], nan_policy='omit')[1]
                 for i, j in PAIRS]
    _, corrected_pvals, _, _ = multipletests(raw_pvals, method='holm')

    print(f'pairs: {PAIRS}, raw: {[round(p, 3) for p in raw_pvals]}, holm: {[round(p, 3) for p in corrected_pvals]}')

    return dict(zip(PAIRS, corrected_pvals))


def add_pvalue_bracket(ax, x1, x2, y, p):
    """Draw a bracket between two bars, labelled with the p-value."""
    ax.plot([x1, x1, x2, x2], [y, y + 0.02, y + 0.02, y], color='black', lw=1.2)
    ax.text((x1 + x2) / 2, y + 0.025, f'p_holm={p:.3f}', ha='center', va='bottom', fontsize=11)


def _valid_pair(pair):
    """A pair is analysable with at least 2 cells and some variance in both responses."""
    return (len(pair[0]) >= 2 and len(pair[1]) >= 2
            and np.std(pair[0]) > 0 and np.std(pair[1]) > 0)


def correlations_and_slopes(correlations_pairs):
    """Correlation and slope of each pair of responses across cells.

    Both measures use the same validity rule, so a comparison is either valid for both
    or NaN for both. Returns the pairs as lists as well, for plotting; a comparison
    with no matched trials is returned as two empty lists.
    """
    pairs = [[list(pair[0]), list(pair[1])] for pair in correlations_pairs]

    all_correlations = [np.corrcoef(p[0], p[1])[0, 1] if _valid_pair(p) else np.nan
                        for p in pairs]
    all_slopes = [np.polyfit(p[0], p[1], 1)[0] if _valid_pair(p) else np.nan
                  for p in pairs]

    return pairs, all_correlations, all_slopes


def included_mice(all_correlations):
    """Indices of the mice to plot, decided on the correlations only.

    A mouse needs all three correlations to be valid, and the days 1-2 correlation
    (the normalization reference) above INCLUSION_THRESHOLD.
    """
    return [i for i, m in enumerate(all_correlations)
            if not np.any(np.isnan(m)) and m[2] > INCLUSION_THRESHOLD]


def barplot_config(ax, responses, x_labels, colors, title, include):
    """Bar plot of one measure across mice, normalized to each mouse's days 1-2 value.

    Only the mice in `include` are plotted, each as a gray line, so every measure
    is shown for exactly the same mice.
    """
    normalized_mice = [np.array(responses[i]) / responses[i][2] for i in include]
    if any(np.isnan(m).any() for m in normalized_mice):
        raise ValueError(f'{title}: included mice have NaN values')
    mice_by_condition = [[m[c] for m in normalized_mice] for c in range(len(normalized_mice[0]))]
    corrected_pvals = pairwise_ttests(mice_by_condition)

    mice_mean = [np.mean(m) for m in mice_by_condition]
    mice_sem = [np.std(m) / np.sqrt(len(m)) for m in mice_by_condition]

    ax.set_title(title, size=25)
    ax.bar(x_labels, mice_mean, color=colors, yerr=mice_sem, capsize=6,
           error_kw=dict(elinewidth=1.5))
    for m in normalized_mice:
        ax.plot(x_labels, m, c='gray')
    ax.tick_params(axis='x', labelsize=25)
    ax.tick_params(axis='y', labelsize=20)

    y_max = max(m + s for m, s in zip(mice_mean, mice_sem))
    gap = y_max * 0.08
    heights = [y_max + gap, y_max + gap, y_max + gap * 2.5]
    for (i, j), h in zip(PAIRS, heights):
        p = round(corrected_pvals[(i, j)], 3)
        add_pvalue_bracket(ax, i, j, h, p)
