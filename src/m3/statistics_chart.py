from collections.abc import Mapping

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from pandas import DataFrame


def plot_reference_rank_distribution(ranks: np.ndarray) -> Figure:
    """Count test queries by the first relevant rank, with zero meaning no match."""
    if not len(ranks):
        raise ValueError('At least one query rank is required')

    counts = np.bincount(np.minimum(ranks, 6), minlength=7)
    counts = np.concatenate((counts[1:], counts[:1]))
    labels = ['1', '2', '3', '4', '5', '6+', 'No match']

    fig = Figure(figsize=(8.8, 4.5), layout='constrained')
    ax = fig.subplots()
    bars = ax.bar(labels, counts, color=['#24638e'] * 5 + ['#73879d'] * 2, width=0.68)
    bar_labels = [f'{count}\n({count / len(ranks):.1%})' if count else '0' for count in counts]
    ax.bar_label(bars, labels=bar_labels, padding=4)
    ax.set(title=f'Correct reference ranks on test ({len(ranks)} queries)',
           xlabel='Rank of the correct reference', ylabel='Number of queries',
           ylim=(0, 1.19 * counts.max() + 1))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
    return fig


def plot_training_efficiency(history: DataFrame, *, best_iteration: int) -> Figure:
    """Plot validation MRR@5 by tree count and mark the selected checkpoint."""
    history = history.sort_values('iteration')
    best_score = history.loc[history['iteration'].eq(best_iteration), 'mrr@5'].item()

    fig = Figure(figsize=(8.8, 4.3), layout='constrained')
    ax = fig.subplots()
    ax.plot(history['iteration'], history['mrr@5'], color='#24638e',
            marker='o', markersize=4, linewidth=1.6)
    ax.axvline(best_iteration, color='#b65b2e', linestyle='--', alpha=0.55)
    ax.scatter(best_iteration, best_score, color='#b65b2e', marker='*', s=155, zorder=3,
               label=f'Best iteration {best_iteration} · MRR@5 {best_score:.4f}')
    ax.set(title='LambdaMART validation MRR@5 by tree count',
           xlabel='Number of trees', ylabel='Validation MRR@5',
           ylim=(max(0, min(0.95, history['mrr@5'].min() - 0.04)), 1.03))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True))
    ax.legend(loc='lower right', frameon=False)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
    return fig


def plot_test_performance(feature_results: DataFrame, *, n_queries: int) -> Figure:
    """Plot test MRR@5 and Hit@1 for each feature set."""
    metrics = feature_results[['Test MRR@5', 'Test top-1 accuracy']].rename(
        columns={'Test MRR@5': 'MRR@5', 'Test top-1 accuracy': 'Hit@1'}
    )
    fig = Figure(figsize=(9.5, 4.8), layout='constrained')
    ax = fig.subplots()
    metrics.plot.bar(ax=ax, color=['#24638e', '#b65b2e'], width=0.74, rot=0)
    for bars in ax.containers:
        ax.bar_label(bars, fmt='%.4f', padding=4, fontsize=9)
    ax.set(
        title=f'Test performance by feature set ({n_queries} queries)',
        xlabel='', ylabel='Score', ylim=(0, 1.1),
    )
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
    return fig


def plot_validation_convergence(
    feature_results: DataFrame,
    feature_histories: Mapping[str, DataFrame],
    *,
    n_queries: int,
) -> Figure:
    """Plot validation MRR@5 at each iteration and mark the selected iteration."""
    if not feature_histories:
        raise ValueError('At least one feature history is required')

    n_rows = (len(feature_histories) + 1) // 2
    n_cols = min(2, len(feature_histories))
    fig = Figure(figsize=(9.5, 3 * n_rows), layout='constrained')
    axes = fig.subplots(n_rows, n_cols, sharex=True, sharey=True, squeeze=False)
    fig.suptitle(f'Validation convergence by feature set ({n_queries} queries)')
    fig.supxlabel('Boosting iteration (one tree per iteration)')
    fig.supylabel('Validation MRR@5')

    last_iteration = max(history['iteration'].max() for history in feature_histories.values())
    lowest_mrr = min(history['mrr@5'].min() for history in feature_histories.values())
    for ax, (name, history) in zip(axes.flat, feature_histories.items()):
        result = feature_results.loc[name]
        best_iteration = int(result['Best iteration'])
        ax.plot(history['iteration'], history['mrr@5'], color='#24638e',
                marker='o', markersize=2.5, linewidth=1.6)
        ax.scatter(best_iteration, result['Best validation MRR@5'], marker='*',
                   s=120, color='#b65b2e', zorder=3)
        ax.set(
            title=f'{name} ({int(result["Features"])}) · best at {best_iteration}',
            xlim=(0.5, last_iteration + 0.5),
            ylim=(max(0, min(0.95, lowest_mrr - 0.03)), 1.03),
        )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.grid(alpha=0.25)
        ax.spines[['top', 'right']].set_visible(False)

    for ax in axes.flat[len(feature_histories):]:
        ax.set_visible(False)
    return fig


def plot_hyperparameter_heatmap(sensitivity_results: DataFrame) -> Figure:
    """Show the best validation MRR@5 and its first iteration for each configuration."""
    grid = dict(index='min_samples_leaf', columns='learning_rate')
    scores = sensitivity_results.pivot(**grid, values='best_mrr5').sort_index().sort_index(axis=1)
    iterations = sensitivity_results.pivot(**grid, values='best_iteration').reindex_like(scores)

    fig = Figure(figsize=(8.8, 4.6), layout='constrained')
    ax = fig.subplots()
    values = scores.to_numpy()
    vmin = max(0, min(0.95, values.min() - 0.02))
    heatmap = ax.imshow(values, cmap='YlGnBu', vmin=vmin, vmax=1,
                        aspect='auto', interpolation='nearest')
    fig.colorbar(heatmap, ax=ax, label='Best validation MRR@5', shrink=0.85)

    for (row, col), score in np.ndenumerate(values):
        iteration = int(iterations.iat[row, col])
        color = 'white' if heatmap.norm(score) > 0.65 else '#162c41'
        ax.text(col, row, f'{score:.4f}\niter {iteration}', color=color,
                ha='center', va='center', linespacing=1.45)

    ax.set_xticks(range(len(scores.columns)), [f'{rate:g}' for rate in scores.columns])
    ax.set_yticks(range(len(scores.index)), scores.index)
    ax.set_xticks(np.arange(values.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(values.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which='minor', color='white', linewidth=1.25)
    ax.tick_params(which='both', length=0, pad=8)
    ax.spines[:].set_visible(False)
    ax.set(title='LambdaMART hyperparameter sensitivity',
           xlabel='learning_rate', ylabel='min_samples_leaf')
    return fig


def plot_hyperparameter_learning_curves(
    sensitivity_history: DataFrame,
    *,
    min_samples_leaf: int,
) -> Figure:
    """Compare the learning rates at one minimum leaf size using common axes."""
    histories = sensitivity_history.loc[
        sensitivity_history['min_samples_leaf'].eq(min_samples_leaf)
    ].groupby('learning_rate', sort=True)
    fig = Figure(figsize=(8.8, 4.3), layout='constrained')
    ax = fig.subplots()
    markers = ['o', 's', '^', 'D']
    colors = ['#24638e', '#b65b2e', '#28805e', '#6953a2']
    styles = ['-', '--', '-.', ':']
    for index, (rate, points) in enumerate(histories):
        points = points.sort_values('iteration')
        style = index % len(markers)
        # Stagger the markers so coincident curves still show each learning rate.
        start = index % len(points)
        ax.plot(points['iteration'], points['mrr@5'], label=f'{rate:g}',
                color=colors[style], linestyle=styles[style], marker=markers[style],
                markevery=(start, histories.ngroups), markersize=4.5, linewidth=1.6)

    iterations = sensitivity_history['iteration']
    minimum = sensitivity_history['mrr@5'].min()
    ax.set(title=f'Validation learning curves (min_samples_leaf={min_samples_leaf})',
           xlabel='Iteration', ylabel='Validation MRR@5',
           xlim=(iterations.min() - 0.4, iterations.max() + 0.4),
           ylim=(max(0, min(0.95, minimum - 0.04)), 1.03))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True))
    ax.legend(title='learning_rate', loc='lower right', ncol=2, frameon=False)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
    return fig
