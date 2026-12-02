"""Write classification diagnostics in the same style as the ranking report."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

BLUE = "#24638e"
ORANGE = "#b65b2e"
GRAY = "#73879d"


def style_axis(ax, *, grid_axis="both"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def plot_test_accuracy(results, logistic_metrics, baseline_metrics):
    """Show ranking accuracy by model and diagnose where the correct IDs land."""
    total = len(results)
    positive_ranks = results["rank"].fillna(6).clip(upper=6).astype(int)
    counts = np.bincount(positive_ranks, minlength=7)[1:7]

    fig = Figure(figsize=(12.2, 4.9), layout="constrained")
    fig.suptitle(f"Reference matching on test ({total} matched queries)", fontsize=14)
    compare, distribution = fig.subplots(1, 2, gridspec_kw={"width_ratios": (1, 1.35)})
    positions = np.arange(2)
    width = 0.33
    for scores, name, offset, color in [
        (baseline_metrics, "Title baseline", -width / 2, GRAY),
        (logistic_metrics, "Logistic Regression", width / 2, BLUE),
    ]:
        bars = compare.bar(positions + offset, [scores["hit@1"], scores["mrr@5"]],
                           width=width, label=name, color=color)
        compare.bar_label(bars, fmt="%.4f", padding=5, fontsize=9)
    max_score = max(logistic_metrics["hit@1"], logistic_metrics["mrr@5"],
                    baseline_metrics["hit@1"], baseline_metrics["mrr@5"])
    compare.set(title="Test accuracy", ylabel="Score", ylim=(0, max(0.1, max_score * 1.24)))
    compare.set_xticks(positions, ["Hit@1", "MRR@5"])
    compare.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=9)
    style_axis(compare, grid_axis="y")

    labels = ["1", "2", "3", "4", "5", "6+"]
    bars = distribution.bar(labels, counts, color=[BLUE] * 5 + [GRAY], width=0.68)
    distribution.bar_label(bars, labels=[f"{n}\n({n / total:.1%})" if n else "0" for n in counts], padding=4)
    distribution.set(title="Logistic Regression rank distribution", xlabel="Rank of the correct reference",
                     ylabel="Number of queries", ylim=(0, max(counts) * 1.2 + 1))
    distribution.yaxis.set_major_locator(MaxNLocator(integer=True))
    style_axis(distribution, grid_axis="y")
    return fig


def plot_validation_convergence(history, *, selected, n_queries):
    """Plot measured validation scores and mark the model used for test."""
    fig = Figure(figsize=(9.4, 4.8), layout="constrained")
    ax = fig.subplots()
    ax.plot(history["iteration"], history["mrr@5"], color=BLUE, marker="o", markersize=4.8, linewidth=1.8)
    last = history.iloc[-1]
    iteration = int(last["iteration"])
    score = float(last["mrr@5"])
    ax.axvline(iteration, color=ORANGE, linestyle="--", alpha=0.55)
    ax.scatter(iteration, score, color=ORANGE, marker="*", s=160, zorder=3,
               label=f"Final iteration {iteration} · MRR@5 {score:.4f}")
    ax.set(title=f"Logistic Regression validation convergence ({n_queries} matched queries)",
           xlabel="Newton-CG iteration", ylabel="Validation MRR@5",
           ylim=(0, max(0.1, history["mrr@5"].max() * 1.16)), xlim=(-0.4, max(iteration, 1) + 0.4))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=11, integer=True))
    if iteration == 0:
        ax.set_xticks([0])
    ax.legend(loc="lower right", title=f"C={selected['C']:g} · class weight: {selected['class_weight']}",
              frameon=False)
    style_axis(ax)
    return fig
