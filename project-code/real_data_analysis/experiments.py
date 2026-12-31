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
import scanpy as sc   # Only for ComBat in run_and_save_gene_fit_tests

import preprocessing   # preprocessing.DATA_PATH, preprocessing.MARKER_GENES, preprocessing.cells_to_arrays, ...
from model import population_model, starting_values
from model.utils import load_results, save_results

RESULTS_DIR = Path(__file__).resolve().parent / "results"  # created on first save
FITTED_STATE_NAMES = ["MA (a)", "MA (b)", "MU"]   # The order order_fitted_states gives, with the MU genes as marker genes
VARIANCE_FLOOR = 1e-3   # Smallest variance in the fit to the genes: the default of population_model.fit_population_model
SINGLE_GENES_SHOWN = ["Rgs5", "Acta2"]   # Two MU genes shown on their own in the gene-fit checks
SAME_Q = 1e-3       # Two fits of pi, A to counts end at the same solution if their final Q differ by less than this ...
SAME_A = 1e-2       # ... and no entry of their A differs by more than this
ZERO_ENTRY = 1e-3   # An entry of A below this counts as 0
CLEAR_T_GROUP_CELLS = 50    # A clear T group holds at least this many T cells ...
CLEAR_T_GROUP_SHARE = 0.8   # ... and at least this share of its cells are labelled T

# The fit to the label counts is run twice: the "free fit" (all nine entries of A from the data) and
# the "paper fit", with these entries held at 0. The paper finds the direction macrophage -> mural, not
# the reverse: lineage-traced macrophages turn on mural genes (Amoedo et al. 2024, Results p. 686), and
# T lies between macrophages and mural cells (p. 689). So in the paper fit mural cells do not become T or MA.
FIXED_ZERO_TRANSITIONS = [("MU", "T"), ("MU", "MA")]


def fixed_zero_mask(fixed_zero_transitions):
    """
    A list of (from, to) entries of A as the mask the fit to the label counts takes.

    Parameters
    ----------
    fixed_zero_transitions: list of (from state, to state) pairs, e.g. FIXED_ZERO_TRANSITIONS; may be empty

    Returns
    -------
    (N, N) bool array, True for each pair, rows and columns in the order preprocessing.STATES;
    None if the list is empty (nothing held)
    """
    if not fixed_zero_transitions:
        return None
    number_of_states = len(preprocessing.STATES)
    mask = np.zeros((number_of_states, number_of_states), dtype=bool)
    for from_state, to_state in fixed_zero_transitions:
        mask[preprocessing.STATES.index(from_state), preprocessing.STATES.index(to_state)] = True
    return mask


def distinct_solutions(fits):
    """
    The distinct end points of several fits of pi, A to counts (fit_pi_A_to_counts_from_several_starts):
    fits that end at the same Q (within SAME_Q) and the same A (within SAME_A) count as one solution.

    Parameters
    ----------
    fits: list of dicts with "pi", "A" and "q_values" (Q of the start, then one per iteration)

    Returns
    -------
    list of dicts, highest Q first: q (final Q), pi, A, starts (number of fits that end there)
    """
    solutions = []
    for fit in sorted(fits, key=lambda fit: -fit["q_values"][-1]):
        q = fit["q_values"][-1]
        for solution in solutions:
            if abs(solution["q"] - q) < SAME_Q and np.abs(solution["A"] - fit["A"]).max() < SAME_A:
                solution["starts"] += 1
                break
        else:
            solutions.append({"q": q, "pi": fit["pi"], "A": fit["A"], "starts": 1})
    return solutions


def most_likely_states(X, weeks, fit):
    """
    The most likely state of every cell under one fit of the population model (e_step).

    Parameters
    ----------
    X:     (n, d) values of each cell
    weeks: (n,) int, the week of each cell
    fit:   dict with "pi", "A", "means", "variances" (arrays or nested lists)

    Returns
    -------
    fitted_state: (n,) int, the state with the highest responsibility
    certainty:    (n,) that highest responsibility
    """
    r, _ = population_model.e_step(
        X,
        weeks,
        len(preprocessing.DAY_TO_WEEK),
        np.asarray(fit["pi"]),
        np.asarray(fit["A"]),
        np.asarray(fit["means"]),
        np.asarray(fit["variances"]),
    )
    return r.argmax(axis=1), r.max(axis=1)


def cells_per_state_and_label(fitted_state, labels, number_of_states):
    """
    Count the cells in each fitted state with each label.

    Parameters
    ----------
    fitted_state:     (n,) int, the fitted state of each cell
    labels:           (n,) str, the label of each cell (MA, T or MU)
    number_of_states: int, number of fitted states

    Returns
    -------
    (number_of_states, 3) int array; columns in the order preprocessing.STATES
    """
    table = pd.crosstab(fitted_state, labels)
    return table.reindex(index=range(number_of_states), columns=preprocessing.STATES, fill_value=0).to_numpy()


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
        Step 8. Per T gene: the mean of the T cells minus the mean of the MA cells, in all kept cells
                and in each batch.
        Step 9. Save.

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
        t_minus_ma:            genes (the T genes); per group "all cells", "ss2", "ss3": the mean of the
                               T cells minus the mean of the MA cells, per gene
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

    # Step 8. Per T gene: mean of the T cells minus mean of the MA cells, in all cells and in each batch
    t_columns = [genes.index(gene) for gene in preprocessing.T_MARKER_GENES]
    batches = cell_labels["batch"].to_numpy()
    groups_compared = [("all cells", np.ones(len(X), dtype=bool))]
    groups_compared += [(batch, batches == batch) for batch in preprocessing.BATCHES]
    t_minus_ma = {"genes": preprocessing.T_MARKER_GENES}
    for name, is_included in groups_compared:
        t_minus_ma[name] = (
            X[is_included & (states == "T")][:, t_columns].mean(axis=0)
            - X[is_included & (states == "MA")][:, t_columns].mean(axis=0)
        )

    # Step 9. Save everything the figures need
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
            "t_minus_ma": t_minus_ma,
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


def compute_and_save_gene_fit_checks():
    """
    Check the fit to the genes (fit_and_save_real_data_model) against the cell labels, after the fit.
    The fit never saw the labels; here they are only compared with the fitted states.

        Step 1. Read the data file (cells_to_arrays) and the best fit (results/real_data_fit.json).
        Step 2. E-step with the best fit; put every cell in its most likely state. How sure the fit
                is: per label, the lowest responsibility of a cell's chosen state.
        Step 3. Cells per fitted state and label: in total, and per batch.
        Step 4. The fitted means per state: averaged over the MU genes and over the T genes, and
                SINGLE_GENES_SHOWN on their own.
        Step 5. The genes at the variance floor in each state. The MU genes at the floor in the first
                state (MA (a)) are the "zero genes": the cells of that state are 0 or almost 0 on them.
        Step 6. Per fitted state and label: how many zero genes are above 0 in a cell, on average.
        Step 7. Save.

    Returns
    -------
    None; writes results/real_data_gene_fit_checks.json with
        state_names, labels, batches, variance_floor
        cells:                      (states, labels) cells in each fitted state with each label
        cells_per_batch:            {"ss2": (states, labels), "ss3": (states, labels)}
        lowest_certainty:           (labels,) per label, the lowest responsibility of a cell's chosen state
        gene_list_means:            rows (gene lists, then single genes), values (rows, states): fitted means
        genes_at_floor:             per state, the genes whose fitted variance is at the floor
        zero_genes:                 the MU genes at the floor in the first state
        largest_mean_on_zero_genes: (states,) per state, the largest fitted mean on the zero genes
        zero_genes_above_0:         (states, labels) mean number of zero genes above 0 in a cell; None
                                    where a state holds no cell with that label
    """
    print("Fit to the genes, checked against the cell labels")
    genes = preprocessing.MARKER_GENES

    # Step 1. The data and the best fit to the genes
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Transforming to str index")  # anndata note on reading the file
        adata = anndata.read_h5ad(preprocessing.DATA_PATH)
    X, weeks, cell_labels = preprocessing.cells_to_arrays(adata, genes)
    labels = cell_labels["state"].to_numpy()
    batches = cell_labels["batch"].to_numpy()
    fit_results = load_results(RESULTS_DIR, "real_data_fit")
    state_names = fit_results["state_names"]
    best = fit_results["fits"][fit_results["best_index"]]
    means, variances = np.array(best["means"]), np.array(best["variances"])

    # Step 2. Most likely state of every cell, and how sure the fit is
    fitted_state, certainty = most_likely_states(X, weeks, best)
    lowest_certainty = [certainty[labels == label].min() for label in preprocessing.STATES]

    # Step 3. Cells per fitted state and label: in total and per batch
    cells = cells_per_state_and_label(fitted_state, labels, len(state_names))
    cells_per_batch = {
        batch: cells_per_state_and_label(fitted_state[batches == batch], labels[batches == batch], len(state_names))
        for batch in preprocessing.BATCHES
    }
    assert cells.sum() == len(X), "every cell must be in exactly one fitted state"

    # Step 4. Fitted means per state: averaged over each gene list, and single genes
    mu_columns = [genes.index(gene) for gene in preprocessing.MU_MARKER_GENES]
    t_columns = [genes.index(gene) for gene in preprocessing.T_MARKER_GENES]
    gene_list_rows = [f"{len(mu_columns)} MU genes"] + SINGLE_GENES_SHOWN + [f"{len(t_columns)} T genes"]
    gene_list_values = (
        [means[:, mu_columns].mean(axis=1)]
        + [means[:, genes.index(gene)] for gene in SINGLE_GENES_SHOWN]
        + [means[:, t_columns].mean(axis=1)]
    )

    # Step 5. Genes at the variance floor in each state; the zero genes are the MU genes at the floor in MA (a)
    is_at_floor = variances <= VARIANCE_FLOOR * (1 + 1e-9)   # The fit stores the floor itself, up to rounding
    genes_at_floor = {
        name: [gene for gene, at_floor in zip(genes, is_at_floor[j]) if at_floor]
        for j, name in enumerate(state_names)
    }
    zero_columns = [column for column in mu_columns if is_at_floor[0, column]]
    largest_mean_on_zero_genes = means[:, zero_columns].max(axis=1)

    # Step 6. Per fitted state and label: zero genes above 0 in a cell, on average
    above_0 = (X[:, zero_columns] > 0).sum(axis=1)   # (cells,) zero genes above 0 in each cell
    zero_genes_above_0 = [
        [
            above_0[(fitted_state == j) & (labels == label)].mean() if cells[j, k] else None
            for k, label in enumerate(preprocessing.STATES)
        ]
        for j in range(len(state_names))
    ]

    print("cells per fitted state (rows", state_names, ") and label (columns", preprocessing.STATES, "):\n", cells)
    print("zero genes:", len(zero_columns), "of", len(mu_columns), "MU genes")

    # Step 7. Save
    path = save_results(
        RESULTS_DIR,
        "real_data_gene_fit_checks",
        {
            "state_names": state_names,
            "labels": preprocessing.STATES,
            "batches": preprocessing.BATCHES,
            "variance_floor": VARIANCE_FLOOR,
            "cells": cells,
            "cells_per_batch": cells_per_batch,
            "lowest_certainty": lowest_certainty,
            "gene_list_means": {
                "rows": gene_list_rows,
                "values": gene_list_values,
            },
            "genes_at_floor": genes_at_floor,
            "zero_genes": [genes[column] for column in zero_columns],
            "largest_mean_on_zero_genes": largest_mean_on_zero_genes,
            "zero_genes_above_0": zero_genes_above_0,
        },
    )
    print("saved", path)


def fit_and_save_label_count_model(
    fixed_zero_transitions=(),
    results_name="real_data_label_count_fit",
    number_of_random_starts=50,
    number_of_bootstrap_samples=100,
    random_starts_per_bootstrap_sample=10,
    seed=0,
):
    """
    Fit pi and A of p_t = pi A^t to the number of MA, T and MU cells in each week given by the cell
    labels, without the genes. The labels come from the lab's clustering of the cells by their genes
    after batch correction; the fit to the genes (fit_and_save_real_data_model) found no T state.
    Run twice: the free fit (default: all nine entries of A from the data, real_data_label_count_fit)
    and the paper fit (fixed_zero_transitions=FIXED_ZERO_TRANSITIONS, real_data_label_count_fit_paper),
    where those entries are held at 0 in every fit, the bootstrap refits too.

        Step 1. Read the data file; count the cells of each state in each week from the labels: all
                cells, and per batch. Per batch and week, the share of T: of the MA, T and MU cells,
                and of the macrophages (MA + T).
        Step 2. Fit pi, A from the Householder start and number_of_random_starts random starts
                (fit_pi_A_to_counts_from_several_starts); the best fit is the one with the highest final Q.
        Step 3. Best fit: the fitted p_t; the highest Q possible (every p_t equal to the observed
                shares); the number of starts that end within 0.001 of the best Q, and the largest
                difference in an entry of A between them and the best fit. All starts: their distinct
                end points (distinct_solutions).
        Step 4. Bootstrap: number_of_bootstrap_samples times, draw the cells of every week again
                (resample_counts_per_week) and refit (Householder start + random_starts_per_bootstrap_sample
                random starts). Per entry of A: the 5th and the 95th percentile. How many refits have
                MA -> T below ZERO_ENTRY, and their mean MU -> T.
        Step 5. Save.

    Parameters
    ----------
    fixed_zero_transitions:             (from, to) entries of A held at 0 (default none: the free fit)
    results_name:                       name of the results file (default "real_data_label_count_fit")
    number_of_random_starts:            int, random starts besides the Householder start (default 50)
    number_of_bootstrap_samples:        int, resampled count tables (default 100)
    random_starts_per_bootstrap_sample: int, random starts per resampled table, besides the Householder start
    seed:                               int, seeds every random start and every resampled table

    Returns
    -------
    None; writes results/<results_name>.json with
        states, days, number_of_random_starts, number_of_bootstrap_samples,
        random_starts_per_bootstrap_sample, seed
        fixed_zero_transitions: the (from, to) entries of A held at 0; empty for the free fit
        counts:           (weeks, states) cells of each state in each week, from the labels
        counts_per_batch: {"ss2": (weeks, states), "ss3": (weeks, states)}
        t_share_per_batch: per batch: of_all_three (weeks,) T / (MA + T + MU), of_macrophages (weeks,)
                          T / (MA + T); None in a week without cells
        shares:           (weeks, states) counts divided by the cells of the week
        fits:             one per start: start, pi, A, q_values
        best_index:       position in fits of the fit with the highest final Q
        best:             pi, A, proportions (p_t), q (final Q), highest_possible_q,
                          starts_near_best, largest_A_difference_near_best
        solutions:        the distinct end points of the starts, highest Q first: q, pi, A, starts
        bootstrap:        A_samples (samples, states, states), A_5th_percentile, A_95th_percentile,
                          samples_without_ma_to_t, mean_mu_to_t_in_those (None if there are none)
    """
    print(f"Fit of pi, A to the label counts ({results_name}; held at 0: {list(fixed_zero_transitions) or 'none'}): "
          f"Householder start + {number_of_random_starts} random starts, {number_of_bootstrap_samples} bootstrap samples")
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
    ma_column, t_column, mu_column = (preprocessing.STATES.index(state) for state in ["MA", "T", "MU"])
    t_share_per_batch = {}
    for batch, batch_counts in counts_per_batch.items():
        t_cells = batch_counts[:, t_column]
        all_three = batch_counts.sum(axis=1)
        macrophages = batch_counts[:, ma_column] + t_cells
        t_share_per_batch[batch] = {
            "of_all_three": [t / n if n else None for t, n in zip(t_cells, all_three)],
            "of_macrophages": [t / n if n else None for t, n in zip(t_cells, macrophages)],
        }

    # Step 2. Fit pi, A from the Householder start and the random starts, with the held entries at 0
    fixed_zero = fixed_zero_mask(fixed_zero_transitions)
    fits, best_index = starting_values.fit_pi_A_to_counts_from_several_starts(
        counts,
        number_of_random_starts,
        random_generator,
        fixed_zero=fixed_zero,
    )
    best = fits[best_index]

    # Step 3. Best fit: p_t, the highest Q possible, and the starts that end at the same Q
    proportions_best = population_model.get_proportions(best["pi"], best["A"], number_of_weeks)
    q_best = best["q_values"][-1]
    highest_possible_q = np.sum(counts * np.log(shares))
    fits_near_best = [fit for fit in fits if q_best - fit["q_values"][-1] < 1e-3]
    largest_A_difference_near_best = max(np.abs(fit["A"] - best["A"]).max() for fit in fits_near_best)
    solutions = distinct_solutions(fits)

    # Step 4. Bootstrap: refit to resampled count tables
    A_samples = []
    for _ in range(number_of_bootstrap_samples):
        resampled_counts = population_model.resample_counts_per_week(counts, random_generator)
        bootstrap_fits, bootstrap_best_index = starting_values.fit_pi_A_to_counts_from_several_starts(
            resampled_counts,
            random_starts_per_bootstrap_sample,
            random_generator,
            fixed_zero=fixed_zero,
        )
        A_samples.append(bootstrap_fits[bootstrap_best_index]["A"])
    A_samples = np.array(A_samples)   # (samples, states, states)
    A_5th_percentile = np.percentile(A_samples, 5, axis=0)
    A_95th_percentile = np.percentile(A_samples, 95, axis=0)
    is_without_ma_to_t = A_samples[:, ma_column, t_column] < ZERO_ENTRY
    samples_without_ma_to_t = int(is_without_ma_to_t.sum())
    mean_mu_to_t_in_those = (
        A_samples[is_without_ma_to_t, mu_column, t_column].mean() if samples_without_ma_to_t else None
    )

    print("cells per week (rows weeks 0-3, columns MA, T, MU):\n", counts)
    print(f"best Q {q_best:.3f}, highest possible Q {highest_possible_q:.3f}; "
          f"{len(fits_near_best)} of {len(fits)} starts within 0.001 of the best Q, "
          f"largest difference in A between them {largest_A_difference_near_best:.4f}")
    print("best fit A, rows from and columns to", preprocessing.STATES, ":\n", best["A"].round(3))
    print("bootstrap 5th percentile of A:\n", A_5th_percentile.round(3))
    print("bootstrap 95th percentile of A:\n", A_95th_percentile.round(3))
    print(f"{len(solutions)} distinct solutions; bootstrap refits with MA -> T = 0: "
          f"{samples_without_ma_to_t} of {number_of_bootstrap_samples}")

    # Step 5. Save
    path = save_results(
        RESULTS_DIR,
        results_name,
        {
            "states": preprocessing.STATES,
            "days": list(preprocessing.DAY_TO_WEEK),
            "number_of_random_starts": number_of_random_starts,
            "number_of_bootstrap_samples": number_of_bootstrap_samples,
            "random_starts_per_bootstrap_sample": random_starts_per_bootstrap_sample,
            "seed": seed,
            "fixed_zero_transitions": list(fixed_zero_transitions),
            "counts": counts,
            "counts_per_batch": counts_per_batch,
            "t_share_per_batch": t_share_per_batch,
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
            "solutions": solutions,
            "bootstrap": {
                "A_samples": A_samples,
                "A_5th_percentile": A_5th_percentile,
                "A_95th_percentile": A_95th_percentile,
                "samples_without_ma_to_t": samples_without_ma_to_t,
                "mean_mu_to_t_in_those": mean_mu_to_t_in_those,
            },
        },
    )
    print("saved", path)


def fit_and_save_label_count_subsets(
    fixed_zero_transitions=(),
    results_name="real_data_label_count_subsets",
    number_of_random_starts=50,
    seed=0,
):
    """
    The fit of pi, A to the label counts (as in fit_and_save_label_count_model) on two subsets of the
    cells, to see how A changes when part of the cells is left out. Run for the free fit (default,
    real_data_label_count_subsets) and the paper fit (fixed_zero_transitions=FIXED_ZERO_TRANSITIONS,
    real_data_label_count_subsets_paper):
        "ss3 only":                the ss3 cells
        "without the day-21 gate": every cell except those of DAY_21_ONLY_GATE (sorted only on day 21, in ss2)

        Step 1. Read the data file; per subset, count the cells of each state in each week.
        Step 2. Per subset: fit pi, A from the Householder start and number_of_random_starts random
                starts (fit_pi_A_to_counts_from_several_starts).
        Step 3. Per subset: the distinct end points of the starts (distinct_solutions), highest Q first.
        Step 4. Save.

    Parameters
    ----------
    fixed_zero_transitions:  (from, to) entries of A held at 0 (default none: the free fit)
    results_name:            name of the results file (default "real_data_label_count_subsets")
    number_of_random_starts: int, random starts besides the Householder start (default 50)
    seed:                    int, seeds every random start

    Returns
    -------
    None; writes results/<results_name>.json with
        states, days, number_of_random_starts, seed, fixed_zero_transitions (empty for the free fit)
        subsets: one per subset: name, counts (weeks, states), solutions (q, pi, A, starts)
    """
    print(f"Fit of pi, A to the label counts of two subsets ({results_name}): "
          f"Householder start + {number_of_random_starts} random starts")
    random_generator = np.random.default_rng(seed)
    number_of_weeks = len(preprocessing.DAY_TO_WEEK)

    # Step 1. Cells of each state in each week, per subset
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Transforming to str index")  # anndata note on reading the file
        adata = anndata.read_h5ad(preprocessing.DATA_PATH)
    _, weeks, cell_labels = preprocessing.cells_to_arrays(adata, preprocessing.MARKER_GENES)
    states = cell_labels["state"].to_numpy()
    subsets = [
        ("ss3 only", (cell_labels["batch"] == "ss3").to_numpy()),
        ("without the day-21 gate", (cell_labels["gate"] != preprocessing.DAY_21_ONLY_GATE).to_numpy()),
    ]

    results = []
    for name, is_kept in subsets:
        table = pd.crosstab(weeks[is_kept], states[is_kept])
        counts = table.reindex(index=range(number_of_weeks), columns=preprocessing.STATES, fill_value=0).to_numpy()

        # Steps 2 and 3. Fit from every start, then the distinct end points
        fits, _ = starting_values.fit_pi_A_to_counts_from_several_starts(
            counts,
            number_of_random_starts,
            random_generator,
            fixed_zero=fixed_zero_mask(fixed_zero_transitions),
        )
        solutions = distinct_solutions(fits)
        results.append({"name": name, "counts": counts, "solutions": solutions})
        print(f"{name}: best Q {solutions[0]['q']:.2f}, A rows from and columns to {preprocessing.STATES}:\n",
              np.round(solutions[0]["A"], 3))

    # Step 4. Save
    path = save_results(
        RESULTS_DIR,
        results_name,
        {
            "states": preprocessing.STATES,
            "days": list(preprocessing.DAY_TO_WEEK),
            "number_of_random_starts": number_of_random_starts,
            "seed": seed,
            "fixed_zero_transitions": list(fixed_zero_transitions),
            "subsets": results,
        },
    )
    print("saved", path)


def summarise_test_fit(name, fits, best_index, X, weeks, labels, batches, number_of_genes, variance_floor):
    """
    Summary of one test run of the fit to the genes, for run_and_save_gene_fit_tests: how its best fit
    compares with the labels.

    Parameters
    ----------
    name:            str, the name of the run
    fits, best_index: as returned by fit_from_several_starts (or one fit in a list, best_index 0)
    X, weeks:        the values and weeks the run was fitted on
    labels, batches: (n,) str, the label and the batch of each cell
    number_of_genes: int, columns of X
    variance_floor:  float, the variance floor of the run

    Returns
    -------
    dict: name, number_of_genes, variance_floor, number_of_states, final_log_likelihoods (one per start),
          best_log_likelihood, cells (states, labels), cells_per_batch {batch: (states, labels)},
          t_group: the state with the most T cells: state, cells (MA, T, MU), t_cells_per_batch
    """
    best = fits[best_index]
    number_of_states = len(best["pi"])
    fitted_state, _ = most_likely_states(X, weeks, best)
    cells = cells_per_state_and_label(fitted_state, labels, number_of_states)
    cells_per_batch = {
        batch: cells_per_state_and_label(fitted_state[batches == batch], labels[batches == batch], number_of_states)
        for batch in preprocessing.BATCHES
    }
    t_column = preprocessing.STATES.index("T")
    t_state = int(cells[:, t_column].argmax())
    return {
        "name": name,
        "number_of_genes": number_of_genes,
        "variance_floor": variance_floor,
        "number_of_states": number_of_states,
        "final_log_likelihoods": [fit["log_likelihoods"][-1] for fit in fits],
        "best_log_likelihood": best["log_likelihoods"][-1],
        "cells": cells,
        "cells_per_batch": cells_per_batch,
        "t_group": {
            "state": t_state,
            "cells": cells[t_state],
            "t_cells_per_batch": {batch: cells_per_batch[batch][t_state, t_column] for batch in preprocessing.BATCHES},
        },
    }


def run_and_save_gene_fit_tests(number_of_random_starts=20, max_iterations=2000, seed=0):
    """
    Test runs on the fit to the genes: does a change give T a state of its own? Every run fits the
    population model without the labels; the labels are only compared with its best fit afterwards.

        Step 1. Read the data file: the values of the 59 marker and paper genes (the first 46 columns
                are the marker genes), weeks and the cell labels.
        Step 2. ComBat (scanpy) on the 59 genes, told each cell's batch, label and week. Check: for the
                MA cells of week 0, Tpt1 in ss2 minus Tpt1 in ss3, before and after.
        Step 3. The runs, each from the Householder start and number_of_random_starts random starts:
                  "59 genes":             the 46 marker genes plus the 13 paper genes, floor 0.001
                  "59 genes, floor 0.1":  the same, with the variance floor raised to 0.1
                  "ComBat, floor 0.1":    the 59 genes after ComBat, floor 0.1
                  "4 states", "5 states": the 46 marker genes, floor 0.001
        Step 4. One more run, "start from the labels": EM from one start made from the labels (each
                state's mean and variance from its labelled cells; pi = the week-0 label shares, A the
                Householder start from the label shares of weeks 0 and 1); 46 genes, floor 0.001.
        Step 5. Every run: summarise_test_fit. The best final l of the main fit (results/real_data_fit.json),
                to compare with "start from the labels".
        Step 6. Save.

    Parameters
    ----------
    number_of_random_starts: int, random starts besides the Householder start (default 20, as the main fit)
    max_iterations:          int, upper limit on EM iterations per start (default 2000, as the main fit)
    seed:                    int, seeds k-means and every random start

    Returns
    -------
    None; writes results/real_data_gene_fit_tests.json with
        number_of_random_starts, max_iterations, seed, paper_genes_added
        tpt1_week_0_ma_ss2_minus_ss3: before and after ComBat
        main_fit_best_log_likelihood
        runs: one summarise_test_fit dict per run
    """
    print(f"Test runs on the fit to the genes: Householder start + {number_of_random_starts} random starts each")
    random_generator = np.random.default_rng(seed)
    number_of_weeks = len(preprocessing.DAY_TO_WEEK)
    number_of_marker_genes = len(preprocessing.MARKER_GENES)

    # Step 1. Values of the 59 genes, weeks and the cell labels
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Transforming to str index")  # anndata note on reading the file
        adata = anndata.read_h5ad(preprocessing.DATA_PATH)
    X_59, weeks, cell_labels = preprocessing.cells_to_arrays(adata, preprocessing.MARKER_AND_PAPER_GENES)
    X_46 = X_59[:, :number_of_marker_genes]   # The marker genes come first
    labels = cell_labels["state"].to_numpy()
    batches = cell_labels["batch"].to_numpy()

    # Step 2. ComBat on the 59 genes, told each cell's batch, label and week
    combat_data = anndata.AnnData(
        X=X_59.copy(),
        obs=pd.DataFrame(
            {
                "batch": batches,
                "label": labels,
                "week": weeks.astype(str),
            },
            index=cell_labels.index,
        ),
    )
    sc.pp.combat(
        combat_data,
        key="batch",
        covariates=["label", "week"],
    )
    X_combat = np.asarray(combat_data.X)
    tpt1_column = preprocessing.MARKER_AND_PAPER_GENES.index("Tpt1")
    is_ma_week_0 = (labels == "MA") & (weeks == 0)
    tpt1_gap = {
        name: values[is_ma_week_0 & (batches == "ss2"), tpt1_column].mean()
        - values[is_ma_week_0 & (batches == "ss3"), tpt1_column].mean()
        for name, values in [("before", X_59), ("after", X_combat)]
    }

    # Step 3. The runs from the Householder start and the random starts
    runs = [
        ("59 genes", X_59, 3, 1e-3),
        ("59 genes, floor 0.1", X_59, 3, 0.1),
        ("ComBat, floor 0.1", X_combat, 3, 0.1),
        ("4 states", X_46, 4, 1e-3),
        ("5 states", X_46, 5, 1e-3),
    ]
    summaries = []
    for name, X, number_of_states, variance_floor in runs:
        fits, best_index = starting_values.fit_from_several_starts(
            X,
            weeks,
            number_of_states,
            number_of_weeks,
            number_of_random_starts,
            random_generator,
            max_iterations,
            variance_floor,
        )
        summaries.append(summarise_test_fit(
            name,
            fits,
            best_index,
            X,
            weeks,
            labels,
            batches,
            X.shape[1],
            variance_floor,
        ))
        print(f"{name}: best l {summaries[-1]['best_log_likelihood']:.1f}; "
              f"state with the most T cells holds (MA, T, MU) {summaries[-1]['t_group']['cells']}")

    # Step 4. EM from one start made from the labels
    label_means = np.array([X_46[labels == label].mean(axis=0) for label in preprocessing.STATES])
    label_variances = np.array([X_46[labels == label].var(axis=0) for label in preprocessing.STATES])
    label_variances = np.maximum(label_variances, VARIANCE_FLOOR)
    label_shares = np.array([
        [np.mean(labels[weeks == t] == label) for label in preprocessing.STATES]
        for t in range(number_of_weeks)
    ])
    pi_start = np.maximum(label_shares[0], 0.01)   # The same floor as the Householder start of the label-count fit
    pi_start = pi_start / pi_start.sum()
    A_start = starting_values.householder_start(label_shares[0], label_shares[1])
    pi, A, means, variances, log_likelihoods = population_model.fit_population_model(
        X_46,
        weeks,
        number_of_weeks,
        pi_start,
        A_start,
        label_means,
        label_variances,
        max_iterations=max_iterations,
        variance_floor=VARIANCE_FLOOR,
    )
    label_start_fit = {"pi": pi, "A": A, "means": means, "variances": variances, "log_likelihoods": log_likelihoods}
    summaries.append(summarise_test_fit(
        "start from the labels",
        [label_start_fit],
        0,
        X_46,
        weeks,
        labels,
        batches,
        number_of_marker_genes,
        VARIANCE_FLOOR,
    ))
    print(f"start from the labels: final l {log_likelihoods[-1]:.1f}")

    # Step 5. The best l of the main fit, to compare with the start from the labels
    main_fit = load_results(RESULTS_DIR, "real_data_fit")
    main_fit_best_log_likelihood = main_fit["fits"][main_fit["best_index"]]["log_likelihoods"][-1]

    # Step 6. Save
    path = save_results(
        RESULTS_DIR,
        "real_data_gene_fit_tests",
        {
            "number_of_random_starts": number_of_random_starts,
            "max_iterations": max_iterations,
            "seed": seed,
            "paper_genes_added": preprocessing.PAPER_GENES_ADDED,
            "tpt1_week_0_ma_ss2_minus_ss3": tpt1_gap,
            "main_fit_best_log_likelihood": main_fit_best_log_likelihood,
            "runs": summaries,
        },
    )
    print("saved", path)


def run_and_save_scanorama_test(number_of_states=8, number_of_random_starts=9, max_iterations=500, seed=0):
    """
    The population model on Chiara's Scanorama coordinates instead of the genes: the space in which
    the labels were made (Leiden clustering on these coordinates). Does a group of T cells appear?
    Slow: several minutes per start.

        Step 1. Read the data file: the Scanorama coordinates of the MA, T and MU cells
                (scanorama_coordinates), weeks and the cell labels.
        Step 2. EM with number_of_states states from the Householder start and number_of_random_starts
                random starts (fit_from_several_starts).
        Step 3. Per start: the final l, and the state with the most T cells: its MA, T and MU cells, and
                whether it is a clear T group (at least CLEAR_T_GROUP_CELLS T cells, at least
                CLEAR_T_GROUP_SHARE of its cells labelled T).
        Step 4. Save.

    Parameters
    ----------
    number_of_states:        int, states of the model (default 8)
    number_of_random_starts: int, random starts besides the Householder start (default 9: 10 starts)
    max_iterations:          int, upper limit on EM iterations per start
    seed:                    int, seeds k-means and every random start

    Returns
    -------
    None; writes results/real_data_scanorama_test.json with
        number_of_states, number_of_random_starts, max_iterations, seed, coordinates (number of columns),
        clear_t_group_cells, clear_t_group_share, best_index
        starts: one per start: start, final_log_likelihood, t_group_cells (MA, T, MU), clear_t_group
    """
    print(f"Population model on the Scanorama coordinates: {number_of_states} states, "
          f"Householder start + {number_of_random_starts} random starts")
    random_generator = np.random.default_rng(seed)
    number_of_weeks = len(preprocessing.DAY_TO_WEEK)

    # Step 1. Scanorama coordinates, weeks and the cell labels
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Transforming to str index")  # anndata note on reading the file
        adata = anndata.read_h5ad(preprocessing.DATA_PATH)
    _, weeks, cell_labels = preprocessing.cells_to_arrays(adata, preprocessing.MARKER_GENES)
    Z = preprocessing.scanorama_coordinates(adata)
    labels = cell_labels["state"].to_numpy()

    # Step 2. EM from the Householder start and the random starts
    fits, best_index = starting_values.fit_from_several_starts(
        Z,
        weeks,
        number_of_states,
        number_of_weeks,
        number_of_random_starts,
        random_generator,
        max_iterations,
    )

    # Step 3. Per start: the state with the most T cells
    t_column = preprocessing.STATES.index("T")
    starts = []
    for fit in fits:
        fitted_state, _ = most_likely_states(Z, weeks, fit)
        cells = cells_per_state_and_label(fitted_state, labels, number_of_states)
        t_group_cells = cells[cells[:, t_column].argmax()]
        clear_t_group = bool(
            t_group_cells[t_column] >= CLEAR_T_GROUP_CELLS
            and t_group_cells[t_column] >= CLEAR_T_GROUP_SHARE * t_group_cells.sum()
        )
        starts.append({
            "start": fit["start"],
            "final_log_likelihood": fit["log_likelihoods"][-1],
            "t_group_cells": t_group_cells,
            "clear_t_group": clear_t_group,
        })
        print(f"{fit['start']:<11} l {fit['log_likelihoods'][-1]:>10.1f}  T group (MA, T, MU) {t_group_cells}"
              f"{'  clear' if clear_t_group else ''}")

    # Step 4. Save
    path = save_results(
        RESULTS_DIR,
        "real_data_scanorama_test",
        {
            "number_of_states": number_of_states,
            "number_of_random_starts": number_of_random_starts,
            "max_iterations": max_iterations,
            "seed": seed,
            "coordinates": Z.shape[1],
            "clear_t_group_cells": CLEAR_T_GROUP_CELLS,
            "clear_t_group_share": CLEAR_T_GROUP_SHARE,
            "best_index": best_index,
            "starts": starts,
        },
    )
    print("saved", path)


if __name__ == "__main__":
    compute_and_save_real_data_summary()
    fit_and_save_real_data_model()
    compute_and_save_gene_fit_checks()
    fit_and_save_label_count_model()
    fit_and_save_label_count_model(
        fixed_zero_transitions=FIXED_ZERO_TRANSITIONS,
        results_name="real_data_label_count_fit_paper",
    )
    fit_and_save_label_count_subsets()
    fit_and_save_label_count_subsets(
        fixed_zero_transitions=FIXED_ZERO_TRANSITIONS,
        results_name="real_data_label_count_subsets_paper",
    )
    run_and_save_gene_fit_tests()
    run_and_save_scanorama_test()
