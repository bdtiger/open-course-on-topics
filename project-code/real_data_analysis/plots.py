"""
Figures for the real-data analysis, made from the saved results in results/ (see model/utils.py).

One function per figure. Each takes the loaded results and returns the figure, so data_analysis.ipynb
can show it. Running this file saves every figure for the report (plotting.save_figure).

Run from real_data_analysis/:  ../../.venv/bin/python plots.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import experiments
import plotting
import preprocessing
from model.utils import load_results


def figure_cells_per_batch(summary):
    """
    Cells per week of each state (MA, T, MU), split by batch: one panel per state, one stacked bar
    per week (ss2 below, ss3 on top), the total above each bar. Each panel has its own y-axis,
    because T has far fewer cells than MA.

    Parameters
    ----------
    summary: dict from results/real_data_summary.json

    Returns
    -------
    matplotlib Figure
    """
    cells_per_batch = summary["cells_per_batch"]
    counts = pd.DataFrame(
        cells_per_batch["counts"],
        index=[cells_per_batch["state"], cells_per_batch["batch"]],
        columns=cells_per_batch["columns"],
    )
    days = list(preprocessing.DAY_TO_WEEK)   # Healthy, D7, D14, D21
    fig, axes = plt.subplots(1, len(preprocessing.STATES), figsize=(9, 2.8))
    for ax, state in zip(axes, preprocessing.STATES):
        bottom = np.zeros(len(days))
        for batch in preprocessing.BATCHES:
            cells = counts.loc[(state, batch)].to_numpy()[:-1]   # Weeks 0-3, without the total
            ax.bar(
                days,
                cells,
                bottom=bottom,
                width=0.6,
                color=plotting.BATCH_COLOURS[batch],
                edgecolor="white",
                linewidth=1.5,
                label=batch,
            )
            bottom = bottom + cells
        for x, total in enumerate(bottom):
            ax.text(
                x,
                total,
                f"{total:.0f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        ax.set_title(f"{state} cells per week", loc="left")
        ax.grid(axis="y", color=plotting.GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.margins(y=0.12)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("cells")
    axes[-1].legend(title="batch", loc="upper left", frameon=False)
    fig.tight_layout()
    return fig


def figure_ss2_minus_ss3_per_gene(summary):
    """
    The scale fix, gene by gene, on the MA cells of week 0 (the only group with many cells in both
    batches): for each gene, the mean in ss2 cells minus the mean in ss3 cells, before the fix
    (adata.raw as stored, gray) and after it (rebuild_values, the MA colour). A difference near 0
    means the two batches agree. T genes on top, MU genes below.

    Parameters
    ----------
    summary: dict from results/real_data_summary.json

    Returns
    -------
    matplotlib Figure
    """
    ss2_minus_ss3 = summary["ss2_minus_ss3"]
    genes = summary["genes"]
    rows = np.arange(len(genes))
    fig, ax = plt.subplots(figsize=(4.6, 7.4))
    ax.axvline(0, color=plotting.GRAY, linewidth=0.6)
    ax.axhline(len(preprocessing.T_MARKER_GENES) - 0.5, color=plotting.GRID, linewidth=0.8)
    ax.scatter(
        ss2_minus_ss3["before"],
        rows,
        s=14,
        color=plotting.GRAY,
        label="before: adata.raw as stored",
        zorder=3,
    )
    ax.scatter(
        ss2_minus_ss3["after"],
        rows,
        s=14,
        color=plotting.STATE_COLOURS["MA"],
        label="after: rebuild_values",
        zorder=3,
    )
    ax.set_yticks(rows, genes, fontsize=6)
    ax.set_ylim(len(genes) - 0.5, -0.5)
    for first_row, group in [(0, "T genes"), (len(preprocessing.T_MARKER_GENES), "MU genes")]:
        ax.text(
            ax.get_xlim()[1],
            first_row - 0.4,
            group + " ",
            ha="right",
            va="top",
            fontsize=6.5,
            color=plotting.GRAY,
        )
    ax.set_xlabel("mean in ss2 cells − mean in ss3 cells (log1p scale)")
    ax.set_title(
        f"{ss2_minus_ss3['cells_used']} ({ss2_minus_ss3['ss2_cells']} in ss2, {ss2_minus_ss3['ss3_cells']} in ss3)",
        fontsize=8,
    )
    ax.grid(axis="x", color=plotting.GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=6.5)
    fig.tight_layout()
    return fig


def figure_share_of_cells_at_0(summary):
    """
    Share of cells whose value is exactly 0, per gene (rows) and state (columns), as a heatmap
    (plotting.plot_matrix). One Gaussian per state fits a gene badly when the gene is 0 in most cells
    of that state. T genes on top, MU genes below the white line.

    Parameters
    ----------
    summary: dict from results/real_data_summary.json

    Returns
    -------
    matplotlib Figure
    """
    histograms = summary["histograms"]
    zero_counts = np.array(histograms["zero_counts"])              # (genes, states)
    cells_per_state = np.array(histograms["counts"]).sum(axis=2)   # (genes, states); the same for every gene
    fig, ax = plt.subplots(figsize=(2.4, 8.4))
    plotting.plot_matrix(
        zero_counts / cells_per_state,
        summary["genes"],
        summary["states"],
        ax,
        title="share of cells at 0",
    )
    ax.axhline(len(preprocessing.T_MARKER_GENES) - 0.5, color="white", linewidth=2)
    ax.tick_params(axis="y", labelsize=6)
    fig.tight_layout()
    return fig


def figure_gene_histograms_above_0(summary):
    """
    One panel per gene: the histogram of each state's values above 0, as the share of that state's
    non-zero cells in each bin, so the three states can be compared although T has few cells. The
    cells at exactly 0 are taken out of the first bin; figure_share_of_cells_at_0 shows them.

    Parameters
    ----------
    summary: dict from results/real_data_summary.json

    Returns
    -------
    matplotlib Figure
    """
    histograms = summary["histograms"]
    bin_edges = np.array(histograms["bin_edges"])       # (genes, bins + 1)
    bin_counts = np.array(histograms["counts"])         # (genes, states, bins)
    zero_counts = np.array(histograms["zero_counts"])   # (genes, states)
    genes = summary["genes"]
    number_of_columns = 6
    number_of_rows = int(np.ceil(len(genes) / number_of_columns))
    fig, axes = plt.subplots(
        number_of_rows,
        number_of_columns,
        figsize=(10.5, 1.35 * number_of_rows),
    )
    for k, (ax, gene) in enumerate(zip(axes.flat, genes)):
        for j, state in enumerate(summary["states"]):
            counts_above_0 = bin_counts[k, j].astype(float)
            counts_above_0[0] -= zero_counts[k, j]
            if counts_above_0.sum() > 0:
                ax.stairs(
                    counts_above_0 / counts_above_0.sum(),
                    bin_edges[k],
                    color=plotting.STATE_COLOURS[state],
                    linewidth=1,
                    label=state,
                )
        ax.set_title(gene, fontsize=7, pad=2)
        ax.tick_params(labelsize=5, length=2)
        ax.set_yticks([])
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(genes):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=7,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.supxlabel("value (log1p of counts per 10⁴)", fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return fig


def figure_log_likelihood_per_start(fit_results):
    """
    Log-likelihood per EM iteration for every start of the real-data fit: the best start in blue,
    the Householder start in orange, the other random starts in gray (the same colours as the toy
    figure). The y-axis shows the range of the final values, so the first iterations are below it.

    Parameters
    ----------
    fit_results: dict from results/real_data_fit.json

    Returns
    -------
    matplotlib Figure
    """
    fits = fit_results["fits"]
    final_log_likelihoods = [fit["log_likelihoods"][-1] for fit in fits]
    best, worst = max(final_log_likelihoods), min(final_log_likelihoods)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    gray_in_legend = False
    for k, fit in enumerate(fits):
        log_likelihoods = fit["log_likelihoods"]
        iterations = np.arange(len(log_likelihoods))   # 0 = the starting values
        if k == fit_results["best_index"]:
            colour, linewidth, order, label = plotting.SERIES[0], 1.4, 3, f"best (random start {k})"
        elif fit["start"] == "householder":
            colour, linewidth, order, label = plotting.SERIES[1], 1.4, 2, "Householder start"
        else:
            colour, linewidth, order = "#b3b2ad", 0.7, 1
            label = "_nolegend_" if gray_in_legend else "other random starts"
            gray_in_legend = True
        ax.plot(
            iterations,
            log_likelihoods,
            color=colour,
            linewidth=linewidth,
            zorder=order,
            label=label,
        )
    spread = best - worst
    ax.set_ylim(worst - 0.15 * spread, best + 0.08 * spread)
    ax.set_xlabel("EM iteration")
    ax.set_ylabel(r"log-likelihood $\ell$")
    ax.set_title(f"{len(fits)} starts, {sum(fit_results['cells_per_week'])} cells", loc="left")
    ax.grid(axis="y", color=plotting.GRID, linewidth=0.5)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
        fontsize=6.5,
    )
    fig.tight_layout()
    return fig


def figure_fitted_against_observed_proportions(fit_results):
    """
    The best fit's share of each state per week: the fitted p_t = pi A^t (lines) against the observed
    soft proportions (dots), the share of each week's cells in each state from the best fit's
    responsibilities. If the model fits, the dots lie on the lines. The same figure as the toy's,
    without the true p_t (real data have none).

    Parameters
    ----------
    fit_results: dict from results/real_data_fit.json

    Returns
    -------
    matplotlib Figure
    """
    days = list(preprocessing.DAY_TO_WEEK)   # Healthy, D7, D14, D21
    weeks = np.arange(len(days))
    proportions_fit = np.array(fit_results["best"]["proportions"])          # (weeks, states)
    soft_proportions = np.array(fit_results["best"]["soft_proportions"])    # (weeks, states)

    # Direct labels at the right end, moved apart where two lines end close together
    label_heights = proportions_fit[-1].copy()
    order = np.argsort(label_heights)
    for lower, upper in zip(order[:-1], order[1:]):
        label_heights[upper] = max(label_heights[upper], label_heights[lower] + 0.05)

    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for j, state in enumerate(fit_results["state_names"]):
        colour = plotting.FITTED_STATE_COLOURS[state]
        ax.plot(
            weeks,
            proportions_fit[:, j],
            color=colour,
            linewidth=1.4,
            zorder=2,
        )
        ax.scatter(
            weeks,
            soft_proportions[:, j],
            s=18,
            color=colour,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
        ax.text(
            weeks[-1] + 0.12,
            label_heights[j],
            state,
            va="center",
            fontsize=7,
        )

    # Legend for the two kinds of mark, in gray (the colour is the state)
    ax.plot([], [], color=plotting.GRAY, linewidth=1.4, label=r"fitted $p_t = \hat\pi \hat A^t$")
    ax.scatter([], [], s=18, color=plotting.GRAY, label="observed soft proportions")
    ax.legend(loc="upper right", frameon=False, fontsize=6.5)

    ax.set_xticks(weeks, days)
    ax.set_xlim(weeks[0] - 0.2, weeks[-1] + 0.6)
    ax.set_ylim(0, 1)
    ax.set_ylabel("proportion of cells")
    ax.set_title(f"best fit, {sum(fit_results['cells_per_week'])} cells", loc="left")
    ax.grid(axis="y", color=plotting.GRID, linewidth=0.5)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def figure_fitted_against_observed_label_shares(label_count_results, paper_fit_results=None):
    """
    The fit of pi, A to the label counts, one panel per state: the fitted p_t = pi A^t (line) against
    the observed share of each week's cells with that label (dots). Each panel has its own y-axis,
    because T is a few per cent of the cells and MA about 80 %. If the model fits, the dots lie on the line.
    With paper_fit_results, the paper fit (MU -> T and MU -> MA held at 0) is a dashed line beside the
    free fit (solid).

    Parameters
    ----------
    label_count_results: dict from results/real_data_label_count_fit.json (the free fit)
    paper_fit_results:   dict from results/real_data_label_count_fit_paper.json, or None

    Returns
    -------
    matplotlib Figure
    """
    days = label_count_results["days"]   # Healthy, D7, D14, D21
    weeks = np.arange(len(days))
    shares = 100 * np.array(label_count_results["shares"])                       # (weeks, states), per cent
    fitted = [("free fit", "-", 100 * np.array(label_count_results["best"]["proportions"]))]   # (weeks, states), per cent
    if paper_fit_results is not None:
        fitted.append(("paper fit", "--", 100 * np.array(paper_fit_results["best"]["proportions"])))
    highest_fitted = np.max([proportions for _, _, proportions in fitted], axis=(0, 1))   # (states,)
    states = label_count_results["states"]
    fig, axes = plt.subplots(1, len(states), figsize=(9, 2.6))
    for j, (ax, state) in enumerate(zip(axes, states)):
        colour = plotting.STATE_COLOURS[state]
        for _, line_style, proportions_fit in fitted:
            ax.plot(
                weeks,
                proportions_fit[:, j],
                color=colour,
                linestyle=line_style,
                linewidth=1.4,
                zorder=2,
            )
        ax.scatter(
            weeks,
            shares[:, j],
            s=18,
            color=colour,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
        ax.set_xticks(weeks, days)
        ax.set_xlim(weeks[0] - 0.3, weeks[-1] + 0.3)
        ax.set_ylim(0, min(100, 1.25 * max(shares[:, j].max(), highest_fitted[j])))
        ax.set_title(f"{state} cells", loc="left")
        ax.grid(axis="y", color=plotting.GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("share of the week's cells (%)")

    # Legend for the kinds of mark, in gray (the colour is the state)
    for name, line_style, _ in fitted:
        axes[0].plot(
            [],
            [],
            color=plotting.GRAY,
            linestyle=line_style,
            linewidth=1.4,
            label=rf"{name}: $p_t = \hat\pi \hat A^t$",
        )
    axes[0].scatter([], [], s=18, color=plotting.GRAY, label="observed share (labels)")
    axes[0].legend(loc="lower right", frameon=False, fontsize=6.5)
    fig.tight_layout()
    return fig


def figure_label_count_A_with_bootstrap_ranges(label_count_results, paper_fit_results=None):
    """
    Every entry of the A fitted to the label counts (dot) with its bootstrap range, from the 5th to the
    95th percentile of the refits to resampled counts (bar). One row per entry, "MA → T" = the share of
    MA cells that move to T in one week; the colour is the state the cells move from. A short bar means
    the counts fix that entry well; a long bar means many values fit the counts about as well.
    With paper_fit_results, each row has two marks: the free fit (circle, upper) and the paper fit
    (diamond, lower); an entry held at 0 in the paper fit is an open diamond at 0, without a bar.

    Parameters
    ----------
    label_count_results: dict from results/real_data_label_count_fit.json (the free fit)
    paper_fit_results:   dict from results/real_data_label_count_fit_paper.json, or None

    Returns
    -------
    matplotlib Figure
    """
    states = label_count_results["states"]
    fits = [("free fit", "o", label_count_results)]
    if paper_fit_results is not None:
        fits.append(("paper fit (MU → T, MU → MA held at 0)", "D", paper_fit_results))
    offsets = [0.0] if len(fits) == 1 else [-0.18, 0.18]   # Row offset of each fit's marks
    fig, ax = plt.subplots(figsize=(4.6, 3.2 if len(fits) == 1 else 3.8))
    row_labels = [f"{state_from} → {state_to}" for state_from in states for state_to in states]
    for (_, marker, results), offset in zip(fits, offsets):
        A = np.array(results["best"]["A"])
        A_low = np.array(results["bootstrap"]["A_5th_percentile"])
        A_high = np.array(results["bootstrap"]["A_95th_percentile"])
        held = {
            (states.index(state_from), states.index(state_to))
            for state_from, state_to in results.get("fixed_zero_transitions", [])
        }
        for i, state_from in enumerate(states):
            colour = plotting.STATE_COLOURS[state_from]
            for j in range(len(states)):
                row = i * len(states) + j + offset
                if (i, j) in held:   # Held at 0: no bar, an open mark at 0
                    ax.scatter(
                        0,
                        row,
                        s=20,
                        marker=marker,
                        facecolors="white",
                        edgecolors=colour,
                        linewidths=0.9,
                        zorder=3,
                    )
                    continue
                ax.plot(
                    [A_low[i, j], A_high[i, j]],
                    [row, row],
                    color=colour,
                    alpha=0.35,
                    linewidth=4,
                    solid_capstyle="round",
                    zorder=2,
                )
                ax.scatter(
                    A[i, j],
                    row,
                    s=22,
                    marker=marker,
                    color=colour,
                    edgecolors="white",
                    linewidths=0.8,
                    zorder=3,
                )
    for i in range(1, len(states)):
        ax.axhline(i * len(states) - 0.5, color=plotting.GRID, linewidth=0.8)

    # Legend for the kinds of mark, in gray (the colour is the state the cells move from)
    for name, marker, _ in fits:
        ax.scatter(
            [],
            [],
            s=22,
            marker=marker,
            color=plotting.GRAY,
            label=name,
        )
    ax.plot(
        [],
        [],
        color=plotting.GRAY,
        alpha=0.35,
        linewidth=4,
        label="bootstrap 5th–95th percentile",
    )
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.78), frameon=False, fontsize=6.5)   # Beside the MA rows, where no bar reaches

    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_ylim(len(row_labels) - 0.5, -0.5)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("share of cells that move in one week")
    ax.set_title(
        f"A fitted to the label counts, {label_count_results['number_of_bootstrap_samples']} bootstrap samples",
        loc="left",
    )
    ax.grid(axis="x", color=plotting.GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    plotting.apply_style()
    summary = load_results(experiments.RESULTS_DIR, "real_data_summary")
    plotting.save_figure(figure_cells_per_batch(summary), "real_data_cells_per_batch")
    plotting.save_figure(figure_ss2_minus_ss3_per_gene(summary), "real_data_ss2_minus_ss3_per_gene")
    plotting.save_figure(figure_share_of_cells_at_0(summary), "real_data_share_of_cells_at_0")
    plotting.save_figure(figure_gene_histograms_above_0(summary), "real_data_gene_histograms_above_0")
    fit_results = load_results(experiments.RESULTS_DIR, "real_data_fit")
    plotting.save_figure(figure_log_likelihood_per_start(fit_results), "real_data_log_likelihood_per_start")
    plotting.save_figure(
        figure_fitted_against_observed_proportions(fit_results),
        "real_data_fitted_against_observed_proportions",
    )
    label_count_results = load_results(experiments.RESULTS_DIR, "real_data_label_count_fit")
    paper_fit_results = load_results(experiments.RESULTS_DIR, "real_data_label_count_fit_paper")
    plotting.save_figure(
        figure_fitted_against_observed_label_shares(label_count_results, paper_fit_results),
        "real_data_fitted_against_observed_label_shares",
    )
    plotting.save_figure(
        figure_label_count_A_with_bootstrap_ranges(label_count_results, paper_fit_results),
        "real_data_label_count_A_with_bootstrap_ranges",
    )
