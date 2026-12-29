"""
Experiments on the real data. preprocessing.py turns the data file into X, weeks and the cell labels;
model/ holds the algorithms; this file runs them and saves the results.

One function per experiment. Each saves a JSON file in results/ (see model/utils.py); plots.py reads
those files. To refresh a figure after changing values: run this file, then plots.py.

Run from real_data_analysis/:  ../../.venv/bin/python experiments.py
"""
import warnings
from pathlib import Path

import anndata
import numpy as np
import pandas as pd

import preprocessing   # preprocessing.DATA_PATH, preprocessing.MARKER_GENES, preprocessing.cells_to_arrays, ...
from model import population_model, starting_values
from model.utils import save_results

RESULTS_DIR = Path(__file__).resolve().parent / "results"  # created on first save
FITTED_STATE_NAMES = ["MA (a)", "MA (b)", "MU"]   # The order order_fitted_states gives, with the MU genes as marker genes


def compute_and_save_real_data_summary(number_of_bins=30):
    """
    A look at the cells before fitting: how many cells there are in each group, and what the values
    of each gene look like in each state. Nothing is fitted.

        Step 1. Read the data file and turn it into X, weeks and the cell labels (cells_to_arrays).
        Step 2. Count all cells of the file per state and week, the other cell types too (label_cells):
                in total, and per batch.
        Step 3. The read-me's 50 genes: per list, how many are in adata.raw and in adata.X, and which
                are not in the file.
        Step 4. Fix the two scales on all cells of the file (rebuild_values). Per batch: the per-cell
                totals before and after. Per gene: the mean in ss2 cells minus the mean in ss3 cells,
                for the MA cells of week 0 (the only group with many cells in both batches), before
                and after.
        Step 5. Count the MA, T and MU cells in every group of week, state, batch and gate.
        Step 6. Per gene: number_of_bins equal bins from 0 to the largest value of that gene over all
                kept cells. The three states share the bins, so their histograms can be compared.
        Step 7. Per gene and state: the number of cells in each bin, and the number of cells whose
                value is exactly 0 (the first bin also holds small values above 0).
        Step 8. Save.

    Parameters
    ----------
    number_of_bins: int, bins per gene histogram (default 30)

    Returns
    -------
    None; writes results/real_data_summary.json with
        states, weeks, genes:  the order of the arrays below
        cells_per_week:        all cells of the file: rows MA, T, MU, other cell types, MA + T + MU
                               (into the model), all cells in the file; columns weeks 0-3 and total
        cells_per_batch:       all cells of the file per state and batch: row i is (state[i], batch[i]),
                               states MA, T, MU, other cell types; columns weeks 0-3 and total
        read_me_genes:         rows the two read-me lists (T, MU); columns the genes in the list, in
                               adata.raw, in adata.X; not_in_file: the read-me genes not in adata.raw
        per_cell_totals:       rows ss2, ss3; columns the median per-cell total before the fix (adata.raw
                               after one expm1), the smallest and the largest after the fix
        ss2_minus_ss3:         MA cells of week 0, per gene: the mean in ss2 cells minus the mean in ss3
                               cells, before (adata.raw as stored) and after the fix; ss2_cells, ss3_cells
        cell_counts:           one entry per group of week, state, batch and gate that has cells:
                               {"week", "state", "batch", "gate", "cells"}
        histograms:            number_of_bins;
                               bin_edges   (genes, number_of_bins + 1), the edges of each gene's bins;
                               counts      (genes, states, number_of_bins), cells in each bin;
                               zero_counts (genes, states), cells whose value is exactly 0
    """
    print(f"Real-data summary: cells per group, gene histograms with {number_of_bins} bins")

    # Step 1. Read the data file and turn it into the arrays the fit gets
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Transforming to str index")  # anndata note on reading the file
        adata = anndata.read_h5ad(preprocessing.DATA_PATH)
    genes = preprocessing.MARKER_GENES
    X, weeks, cell_labels = preprocessing.cells_to_arrays(adata, genes)
    states = cell_labels["state"].to_numpy()

    # Step 2. Cells of the file per state and week, the other cell types too: in total, then per batch
    state_all = preprocessing.label_cells(adata)
    weeks_all = np.array([preprocessing.DAY_TO_WEEK[day] for day in adata.obs["ischemia"].astype(str)])
    batch_all = adata.obs["batch"].astype(str).to_numpy()
    rows = preprocessing.STATES + ["other"]
    counts = pd.crosstab(state_all, weeks_all).reindex(index=rows, columns=range(4), fill_value=0)
    counts.loc["MA + T + MU (into the model)"] = counts.loc[preprocessing.STATES].sum()
    counts.loc["all cells in the file"] = counts.loc[rows].sum()
    counts = counts.rename(index={"other": "other cell types"})
    counts["total"] = counts.sum(axis=1)

    counts_per_batch = pd.crosstab(
        [state_all, batch_all],
        weeks_all,
    ).reindex(
        index=pd.MultiIndex.from_product([rows, preprocessing.BATCHES]),
        columns=range(4),
        fill_value=0,
    )
    counts_per_batch = counts_per_batch.rename(index={"other": "other cell types"})
    counts_per_batch["total"] = counts_per_batch.sum(axis=1)

    # Step 3. The read-me's 50 genes: in adata.raw (all 22600 genes) and in adata.X (6176 genes)?
    genes_per_list = []
    for read_me_list in [preprocessing.READ_ME_T_GENES, preprocessing.READ_ME_MU_GENES]:
        genes_per_list.append([
            len(read_me_list),
            sum(gene in adata.raw.var_names for gene in read_me_list),
            sum(gene in adata.var_names for gene in read_me_list),
        ])
    genes_not_in_file = [
        gene
        for gene in preprocessing.READ_ME_T_GENES + preprocessing.READ_ME_MU_GENES
        if gene not in adata.raw.var_names
    ]

    # Step 4. The scale fix on all cells of the file: per-cell totals per batch, then ss2 against ss3 per gene
    raw = adata.raw.X.astype(np.float64)           # As stored in the file
    values = preprocessing.rebuild_values(adata)   # After the fix
    totals_before = np.asarray(raw.expm1().sum(axis=1)).ravel()   # Undo log1p once, as if both batches were stored alike
    totals_after = np.asarray(values.expm1().sum(axis=1)).ravel()
    per_cell_totals = []
    for batch in preprocessing.BATCHES:
        is_batch = batch_all == batch
        per_cell_totals.append([
            np.median(totals_before[is_batch]),
            totals_after[is_batch].min(),
            totals_after[is_batch].max(),
        ])

    is_MA_week_0 = (state_all == "MA") & (weeks_all == 0)
    is_ss2 = batch_all == "ss2"
    gene_columns = adata.raw.var_names.get_indexer(genes)
    ss2_minus_ss3 = {}
    for name, matrix in [("before", raw), ("after", values)]:
        gene_values = matrix[:, gene_columns].toarray()
        ss2_minus_ss3[name] = (
            gene_values[is_MA_week_0 & is_ss2].mean(axis=0) - gene_values[is_MA_week_0 & ~is_ss2].mean(axis=0)
        )

    # Step 5. Cells per group of week, state, batch and gate, in the state order MA, T, MU
    groups = cell_labels.assign(
        week=weeks,
        state=pd.Categorical(states, categories=preprocessing.STATES),
    )
    cell_counts = (
        groups.groupby(["week", "state", "batch", "gate"], observed=True)
        .size()
        .reset_index(name="cells")
    )
    assert cell_counts["cells"].sum() == len(X), "every cell must be in exactly one group"
    for batch in preprocessing.BATCHES:
        is_batch = (cell_labels["batch"] == batch).to_numpy()
        table = pd.crosstab(states[is_batch], weeks[is_batch])
        table = table.reindex(index=preprocessing.STATES, columns=range(4), fill_value=0)
        print(f"cells in {batch} (rows MA, T, MU; columns week 0-3):\n", table.to_numpy())

    # Steps 6 and 7. Per gene: shared bins, then the cells of each state in each bin and at exactly 0
    bin_edges = np.zeros((len(genes), number_of_bins + 1))
    bin_counts = np.zeros((len(genes), len(preprocessing.STATES), number_of_bins), dtype=int)
    zero_counts = np.zeros((len(genes), len(preprocessing.STATES)), dtype=int)
    for k in range(len(genes)):
        largest_value = X[:, k].max()
        assert largest_value > 0, f"gene {genes[k]} is 0 in every cell"
        bin_edges[k] = np.linspace(0, largest_value, number_of_bins + 1)
        for j, state in enumerate(preprocessing.STATES):
            values = X[states == state, k]
            bin_counts[k, j], _ = np.histogram(values, bins=bin_edges[k])  # The last bin includes its right edge
            zero_counts[k, j] = np.sum(values == 0)
    assert np.array_equal(bin_counts.sum(axis=2)[0], [np.sum(states == state) for state in preprocessing.STATES])

    # Step 8. Save everything the figures need
    path = save_results(
        RESULTS_DIR,
        "real_data_summary",
        {
            "data_file": preprocessing.DATA_PATH.name,
            "states": preprocessing.STATES,
            "weeks": sorted(preprocessing.DAY_TO_WEEK.values()),
            "genes": genes,
            "cells_per_week": {
                "rows": counts.index.tolist(),
                "columns": [f"week {week} ({day})" for day, week in preprocessing.DAY_TO_WEEK.items()] + ["total"],
                "counts": counts.to_numpy(),
            },
            "cells_per_batch": {
                "state": counts_per_batch.index.get_level_values(0).tolist(),
                "batch": counts_per_batch.index.get_level_values(1).tolist(),
                "columns": [f"week {week} ({day})" for day, week in preprocessing.DAY_TO_WEEK.items()] + ["total"],
                "counts": counts_per_batch.to_numpy(),
            },
            "read_me_genes": {
                "rows": ["T (cluster 2)", "MU (mural cells)"],
                "columns": ["genes in the read-me", "in adata.raw", "in adata.X"],
                "counts": genes_per_list,
                "not_in_file": genes_not_in_file,
            },
            "per_cell_totals": {
                "rows": preprocessing.BATCHES,
                "columns": [
                    "before: median per-cell total",
                    "after: smallest per-cell total",
                    "after: largest per-cell total",
                ],
                "values": per_cell_totals,
            },
            "ss2_minus_ss3": {
                "cells_used": "MA cells of week 0",
                "ss2_cells": np.sum(is_MA_week_0 & is_ss2),
                "ss3_cells": np.sum(is_MA_week_0 & ~is_ss2),
                "before": ss2_minus_ss3["before"],
                "after": ss2_minus_ss3["after"],
            },
            "cell_counts": cell_counts.to_dict("records"),
            "histograms": {
                "number_of_bins": number_of_bins,
                "bin_edges": bin_edges,
                "counts": bin_counts,
                "zero_counts": zero_counts,
            },
        },
    )
    print("saved", path)


def fit_and_save_real_data_model(number_of_random_starts=20, max_iterations=2000, seed=0):
    """
    Fit the population model to the real cells: all 2175 MA, T and MU cells, their 46 gene values
    and their week. The fit never sees the labels, the batch or the gate (cell_labels).

        Step 1. Read the data file and turn it into X and weeks (cells_to_arrays).
        Step 2. EM from the Householder start and number_of_random_starts random starts
                (fit_from_several_starts); the best fit is the one with the highest final l.
        Step 3. Put the states of every fit in the order MA (a), MA (b), MU (order_fitted_states):
                the state highest on the MU genes last, the other two by the cells they hold, most first.
                No state is named T: the T genes are about equally high in all three fitted states.
        Step 4. Best fit: the modelled proportions p_t = pi A^t, and the observed soft proportions
                (the responsibilities of each week's cells, summed, divided by the cells in that week).
        Step 5. Save.

    Parameters
    ----------
    number_of_random_starts: int, random starts besides the Householder start (default 20, as for the toy)
    max_iterations:          int, upper limit on EM iterations per start (default 2000, as for the toy)
    seed:                    int, seeds k-means and every random start

    Returns
    -------
    None; writes results/real_data_fit.json with
        number_of_random_starts, max_iterations, seed, genes, cells_per_week
        state_names: FITTED_STATE_NAMES, the order of the states in every fit
        fits:        one per start: start, pi, A, means, variances, log_likelihoods
        best_index:  position in fits of the fit with the highest final l
        best:        proportions (p_t) and soft_proportions of the best fit, (weeks, states)
    """
    print(f"Real-data fit: Householder start + {number_of_random_starts} random starts, "
          f"max_iterations={max_iterations}")
    random_generator = np.random.default_rng(seed)

    # Step 1. The arrays the fit gets; the cell labels are not used
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Transforming to str index")  # anndata note on reading the file
        adata = anndata.read_h5ad(preprocessing.DATA_PATH)
    X, weeks, _ = preprocessing.cells_to_arrays(adata, preprocessing.MARKER_GENES)
    number_of_weeks = len(preprocessing.DAY_TO_WEEK)
    cells_per_week = np.bincount(weeks, minlength=number_of_weeks)   # 177, 505, 592, 901

    # Step 2. EM from the Householder start and the random starts
    fits, best_index = starting_values.fit_from_several_starts(
        X,
        weeks,
        len(preprocessing.STATES),
        number_of_weeks,
        number_of_random_starts,
        random_generator,
        max_iterations,
    )

    # Step 3. Put the states of every fit in the order MA (a), MA (b), MU
    mu_gene_columns = [preprocessing.MARKER_GENES.index(gene) for gene in preprocessing.MU_MARKER_GENES]
    for fit in fits:
        r, _ = population_model.e_step(
            X,
            weeks,
            number_of_weeks,
            fit["pi"],
            fit["A"],
            fit["means"],
            fit["variances"],
        )
        fit["pi"], fit["A"], fit["means"], fit["variances"] = population_model.order_fitted_states(
            fit["pi"],
            fit["A"],
            fit["means"],
            fit["variances"],
            r.sum(axis=0),   # Soft number of cells in each state, all weeks together
            mu_gene_columns,
        )
    best = fits[best_index]

    # Step 4. Best fit: modelled p_t, and observed soft proportions from its responsibilities
    proportions_best = population_model.get_proportions(best["pi"], best["A"], number_of_weeks)
    r_best, _ = population_model.e_step(
        X,
        weeks,
        number_of_weeks,
        best["pi"],
        best["A"],
        best["means"],
        best["variances"],
    )
    soft_proportions_best = population_model.soft_counts(r_best, weeks, number_of_weeks) / cells_per_week[:, None]

    print("start        iterations   l start -> l final")
    for k, fit in enumerate(fits):
        log_likelihoods = fit["log_likelihoods"]
        print(f"{k:>2} {fit['start']:<11} {len(log_likelihoods) - 1:>10}   "
              f"{log_likelihoods[0]:>10.2f} -> {log_likelihoods[-1]:>10.2f}"
              f"{'   <- best' if k == best_index else ''}")
    print("best fit A, rows from and columns to", FITTED_STATE_NAMES, ":\n", best["A"].round(3))

    # Step 5. Save
    path = save_results(
        RESULTS_DIR,
        "real_data_fit",
        {
            "number_of_random_starts": number_of_random_starts,
            "max_iterations": max_iterations,
            "seed": seed,
            "genes": preprocessing.MARKER_GENES,
            "cells_per_week": cells_per_week,
            "state_names": FITTED_STATE_NAMES,
            "fits": fits,
            "best_index": best_index,
            "best": {
                "proportions": proportions_best,
                "soft_proportions": soft_proportions_best,
            },
        },
    )
    print("saved", path)


def fit_and_save_label_count_model(
    number_of_random_starts=50,
    number_of_bootstrap_samples=100,
    random_starts_per_bootstrap_sample=10,
    seed=0,
):
    """
    Fit pi and A of p_t = pi A^t to the number of MA, T and MU cells in each week given by the cell
    labels, without the genes. The labels come from the lab's clustering of the cells by their genes
    after batch correction; the fit to the genes (fit_and_save_real_data_model) found no T state.

        Step 1. Read the data file; count the cells of each state in each week from the labels: all
                cells, and per batch.
        Step 2. Fit pi, A from the Householder start and number_of_random_starts random starts
                (fit_pi_A_to_counts_from_several_starts); the best fit is the one with the highest final Q.
        Step 3. Best fit: the fitted p_t; the highest Q possible (every p_t equal to the observed
                shares); the number of starts that end within 0.001 of the best Q, and the largest
                difference in an entry of A between them and the best fit.
        Step 4. Bootstrap: number_of_bootstrap_samples times, draw the cells of every week again
                (resample_counts_per_week) and refit (Householder start + random_starts_per_bootstrap_sample
                random starts). Per entry of A: the 5th and the 95th percentile.
        Step 5. Save.

    Parameters
    ----------
    number_of_random_starts:            int, random starts besides the Householder start (default 50)
    number_of_bootstrap_samples:        int, resampled count tables (default 100)
    random_starts_per_bootstrap_sample: int, random starts per resampled table, besides the Householder start
    seed:                               int, seeds every random start and every resampled table

    Returns
    -------
    None; writes results/real_data_label_count_fit.json with
        states, days, number_of_random_starts, number_of_bootstrap_samples,
        random_starts_per_bootstrap_sample, seed
        counts:           (weeks, states) cells of each state in each week, from the labels
        counts_per_batch: {"ss2": (weeks, states), "ss3": (weeks, states)}
        shares:           (weeks, states) counts divided by the cells of the week
        fits:             one per start: start, pi, A, q_values
        best_index:       position in fits of the fit with the highest final Q
        best:             pi, A, proportions (p_t), q (final Q), highest_possible_q,
                          starts_near_best, largest_A_difference_near_best
        bootstrap:        A_samples (samples, states, states), A_5th_percentile, A_95th_percentile
    """
    print(f"Fit of pi, A to the label counts: Householder start + {number_of_random_starts} random starts, "
          f"{number_of_bootstrap_samples} bootstrap samples")
    random_generator = np.random.default_rng(seed)
    number_of_weeks = len(preprocessing.DAY_TO_WEEK)

    # Step 1. Cells of each state in each week from the labels; the gene values are not used
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Transforming to str index")  # anndata note on reading the file
        adata = anndata.read_h5ad(preprocessing.DATA_PATH)
    _, weeks, cell_labels = preprocessing.cells_to_arrays(adata, preprocessing.MARKER_GENES)
    states = cell_labels["state"].to_numpy()
    batches = cell_labels["batch"].to_numpy()

    def count_cells(is_counted):
        table = pd.crosstab(weeks[is_counted], states[is_counted])
        return table.reindex(index=range(number_of_weeks), columns=preprocessing.STATES, fill_value=0).to_numpy()

    counts = count_cells(np.ones(len(states), dtype=bool))   # (weeks, states)
    counts_per_batch = {batch: count_cells(batches == batch) for batch in preprocessing.BATCHES}
    assert np.array_equal(sum(counts_per_batch.values()), counts), "the two batches must add up to all cells"
    shares = counts / counts.sum(axis=1, keepdims=True)

    # Step 2. Fit pi, A from the Householder start and the random starts
    fits, best_index = starting_values.fit_pi_A_to_counts_from_several_starts(
        counts,
        number_of_random_starts,
        random_generator,
    )
    best = fits[best_index]

    # Step 3. Best fit: p_t, the highest Q possible, and the starts that end at the same Q
    proportions_best = population_model.get_proportions(best["pi"], best["A"], number_of_weeks)
    q_best = best["q_values"][-1]
    highest_possible_q = np.sum(counts * np.log(shares))
    fits_near_best = [fit for fit in fits if q_best - fit["q_values"][-1] < 1e-3]
    largest_A_difference_near_best = max(np.abs(fit["A"] - best["A"]).max() for fit in fits_near_best)

    # Step 4. Bootstrap: refit to resampled count tables
    A_samples = []
    for _ in range(number_of_bootstrap_samples):
        resampled_counts = population_model.resample_counts_per_week(counts, random_generator)
        bootstrap_fits, bootstrap_best_index = starting_values.fit_pi_A_to_counts_from_several_starts(
            resampled_counts,
            random_starts_per_bootstrap_sample,
            random_generator,
        )
        A_samples.append(bootstrap_fits[bootstrap_best_index]["A"])
    A_samples = np.array(A_samples)   # (samples, states, states)
    A_5th_percentile = np.percentile(A_samples, 5, axis=0)
    A_95th_percentile = np.percentile(A_samples, 95, axis=0)

    print("cells per week (rows weeks 0-3, columns MA, T, MU):\n", counts)
    print(f"best Q {q_best:.3f}, highest possible Q {highest_possible_q:.3f}; "
          f"{len(fits_near_best)} of {len(fits)} starts within 0.001 of the best Q, "
          f"largest difference in A between them {largest_A_difference_near_best:.4f}")
    print("best fit A, rows from and columns to", preprocessing.STATES, ":\n", best["A"].round(3))
    print("bootstrap 5th percentile of A:\n", A_5th_percentile.round(3))
    print("bootstrap 95th percentile of A:\n", A_95th_percentile.round(3))

    # Step 5. Save
    path = save_results(
        RESULTS_DIR,
        "real_data_label_count_fit",
        {
            "states": preprocessing.STATES,
            "days": list(preprocessing.DAY_TO_WEEK),
            "number_of_random_starts": number_of_random_starts,
            "number_of_bootstrap_samples": number_of_bootstrap_samples,
            "random_starts_per_bootstrap_sample": random_starts_per_bootstrap_sample,
            "seed": seed,
            "counts": counts,
            "counts_per_batch": counts_per_batch,
            "shares": shares,
            "fits": fits,
            "best_index": best_index,
            "best": {
                "pi": best["pi"],
                "A": best["A"],
                "proportions": proportions_best,
                "q": q_best,
                "highest_possible_q": highest_possible_q,
                "starts_near_best": len(fits_near_best),
                "largest_A_difference_near_best": largest_A_difference_near_best,
            },
            "bootstrap": {
                "A_samples": A_samples,
                "A_5th_percentile": A_5th_percentile,
                "A_95th_percentile": A_95th_percentile,
            },
        },
    )
    print("saved", path)


if __name__ == "__main__":
    compute_and_save_real_data_summary()
    fit_and_save_real_data_model()
    fit_and_save_label_count_model()
