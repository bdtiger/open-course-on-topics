"""
Checks for preprocessing.py on adata_final.h5ad: the arrays the fit gets, and the saved summary.
Skipped if the data file is not on this computer.
Also checks that need no data file: order_fitted_states (model/population_model.py) on a hand-made fit, and the
fit of pi, A to counts (fit_pi_A_to_counts_from_several_starts in model/starting_values.py) on hand-made counts.
Run after changing preprocessing.py, from real_data_analysis/:  ../../.venv/bin/python checks.py
"""
import warnings
from itertools import permutations

import anndata
import numpy as np
import pandas as pd

import experiments     # experiments.RESULTS_DIR
import preprocessing   # preprocessing.MARKER_GENES, preprocessing.cells_to_arrays, ...
from model import population_model, starting_values
from model.utils import load_results


def run_real_data_checks():
    """
    Real data (preprocessing.py): the arrays the fit gets from adata_final.h5ad (cells_to_arrays), and
    the scale fix on all cells of the file (rebuild_values). Skipped if the data file is not on this computer.
    Then the saved summary (compute_and_save_real_data_summary in experiments.py), if it exists.
    """
    if not preprocessing.DATA_PATH.exists():
        print("real-data checks skipped, data file not found:", preprocessing.DATA_PATH)
        return
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Transforming to str index")  # anndata note on reading the file
        adata = anndata.read_h5ad(preprocessing.DATA_PATH)
    raw_before = adata.raw.X.copy()
    X, weeks, cell_labels = preprocessing.cells_to_arrays(adata, preprocessing.MARKER_GENES)
    print("real data: X", X.shape, "| weeks", weeks.shape, "| cell labels", cell_labels.shape)

    # 46 genes, each once: 21 from the read-me's cluster-2 list and all 25 of its mural list
    assert len(preprocessing.T_MARKER_GENES) == 21 and len(preprocessing.MU_MARKER_GENES) == 25
    assert len(set(preprocessing.MARKER_GENES)) == 46
    assert X.shape == (2175, 46)

    # The 46 genes are exactly the read-me genes found in adata.raw, in the read-me order
    read_me_genes_in_file = [
        gene
        for gene in preprocessing.READ_ME_T_GENES + preprocessing.READ_ME_MU_GENES
        if gene in adata.raw.var_names
    ]
    assert read_me_genes_in_file == preprocessing.MARKER_GENES

    # Weeks only 0-3, and every week present
    assert set(np.unique(weeks)) == {0, 1, 2, 3}

    # Cells per state and week equal the counts of the file's labels (visualization.ipynb)
    cells_per_state_and_week = pd.crosstab(cell_labels["state"], weeks).reindex(index=preprocessing.STATES)
    print("cells per state (rows MA, T, MU) and week (columns 0-3):\n", cells_per_state_and_week.to_numpy())
    cells_per_state_and_week_expected = np.array([
        [144, 409, 502, 718],   # MA
        [3, 8, 11, 65],         # T
        [30, 88, 79, 118],      # MU
    ])
    assert np.array_equal(cells_per_state_and_week.to_numpy(), cells_per_state_and_week_expected)
    assert np.array_equal(np.bincount(weeks), [177, 505, 592, 901])

    # No missing values, and all values >= 0 (log1p of counts is never negative)
    assert not np.isnan(X).any()
    assert np.all(X >= 0)
    print("X: smallest value", X.min(), "| largest value", X.max().round(2))

    # Cell labels: one row per cell of X, and only the state, batch, gate and sex
    assert len(cell_labels) == len(X) == len(weeks)
    assert list(cell_labels.columns) == ["state", "batch", "gate", "sex"]

    # Scale fix on all cells of the file and all genes of adata.raw (rebuild_values)
    raw = adata.raw.X.astype(np.float64)
    values = preprocessing.rebuild_values(adata)
    batch_all = adata.obs["batch"].astype(str).to_numpy()

    # Before the fix: after undoing log1p once, the ss2 values are read counts, so whole numbers.
    # The gap allowed is 0.05, because the file stores float32.
    ss2_counts = raw[batch_all == "ss2"].expm1().data
    largest_gap = np.abs(ss2_counts - np.round(ss2_counts)).max()
    print(f"ss2 after one expm1: largest gap to a whole number {largest_gap:.3f}")
    assert largest_gap < 0.05

    # After the fix: undoing the final log1p, every cell sums to 10^4, in both batches
    totals = np.asarray(values.expm1().sum(axis=1)).ravel()
    print("per-cell total after the scale fix: smallest", totals.min().round(4), "| largest", totals.max().round(4))
    assert np.allclose(totals, 1e4)

    # A value is 0 after the fix exactly when it was 0 before
    assert ((values != 0) != (raw != 0)).nnz == 0

    # Scale fix against a direct calculation on the full row of 3 ss2 and 3 ss3 cells:
    # undo log1p (once for ss2, twice for ss3), scale to 10^4, log1p, then pick the marker genes
    gene_columns = adata.raw.var_names.get_indexer(preprocessing.MARKER_GENES)
    for batch, times_logged in [("ss2", 1), ("ss3", 2)]:
        for i in np.where(cell_labels["batch"] == batch)[0][:3]:
            cell_values = adata.raw[cell_labels.index[i]].X.toarray().ravel().astype(np.float64)
            for _ in range(times_logged):
                cell_values = np.expm1(cell_values)
            expected = np.log1p(1e4 * cell_values / cell_values.sum())[gene_columns]
            assert np.allclose(X[i], expected)

    # The data file in memory is not changed
    assert (adata.raw.X != raw_before).nnz == 0

    # The saved summary (compute_and_save_real_data_summary); skipped if experiments.py has not been run
    if not (experiments.RESULTS_DIR / "real_data_summary.json").exists():
        print("summary checks skipped, run experiments.py first")
        return
    summary = load_results(experiments.RESULTS_DIR, "real_data_summary")
    cell_counts = pd.DataFrame(summary["cell_counts"])
    bin_edges = np.array(summary["histograms"]["bin_edges"])
    bin_counts = np.array(summary["histograms"]["counts"])
    zero_counts = np.array(summary["histograms"]["zero_counts"])
    cells_per_state = np.array([np.sum(cell_labels["state"] == state) for state in preprocessing.STATES])

    # The read-me genes not in the file are the four left out of the marker genes
    assert summary["read_me_genes"]["not_in_file"] == preprocessing.GENES_NOT_IN_FILE

    # Every cell is in exactly one group, and the groups match the cell labels
    groups_from_cell_labels = cell_labels.assign(week=weeks).groupby(["week", "state", "batch", "gate"]).size()
    groups_from_file = cell_counts.set_index(["week", "state", "batch", "gate"])["cells"]
    assert groups_from_file.sort_index().equals(groups_from_cell_labels.sort_index())

    # The histograms of every gene hold all the cells of each state
    assert summary["genes"] == preprocessing.MARKER_GENES and summary["states"] == preprocessing.STATES
    assert np.all(bin_counts.sum(axis=2) == cells_per_state)

    # The bins start at 0, increase, and end at the gene's largest value in X
    assert np.all(bin_edges[:, 0] == 0) and np.all(np.diff(bin_edges, axis=1) > 0)
    assert np.allclose(bin_edges[:, -1], X.max(axis=0))

    # The cells at exactly 0 are part of the first bin
    assert np.all(zero_counts <= bin_counts[:, :, 0])
    print("summary:", len(cell_counts), "groups,", bin_counts.shape, "histogram counts (genes, states, bins)")


def run_state_order_checks():
    """
    order_fitted_states (model/population_model.py) on a hand-made fit: 3 states, 4 genes, columns 2
    and 3 the marker genes. All 6 orderings of the states must come back in the same order.
    """
    pi = np.array([0.5, 0.3, 0.2])
    A = np.array([
        [0.7, 0.2, 0.1],
        [0.1, 0.6, 0.3],
        [0.0, 0.1, 0.9],
    ])
    means = np.array([
        [1.0, 1.0, 0.1, 0.0],   # Most cells
        [1.0, 1.0, 0.0, 0.1],   # Fewer cells
        [1.0, 1.0, 2.0, 2.0],   # Highest on the marker genes (columns 2 and 3)
    ])
    variances = np.arange(1.0, 13.0).reshape(3, 4)   # Different in every state, so a wrong reorder shows
    cells_per_state = np.array([500.0, 300.0, 200.0])
    for order in permutations(range(3)):
        order = list(order)
        result = population_model.order_fitted_states(
            pi[order],
            A[order][:, order],
            means[order],
            variances[order],
            cells_per_state[order],
            [2, 3],
        )
        for got, expected in zip(result, [pi, A, means, variances]):
            assert np.array_equal(got, expected)
    print("order_fitted_states puts all 6 orderings back in the order: most cells, fewer cells, marked")


def run_label_count_fit_checks():
    """
    fit_pi_A_to_counts_from_several_starts (model/starting_values.py) on counts made from a hand-made
    pi, A, with 10^6 cells per week, so that the counts are the exact proportions p_t = pi A^t:
        1. Shares that change a lot from week to week: pi and A come back.
        2. Shares that hardly change (A close to the identity, as in the real data): the fitted p_t
           equal the exact ones, but A does not have to come back, because many A give almost the
           same shares. Its largest error is printed.
        3. Entries held at 0 (fixed_zero, as MU -> T and MU -> MA in the real-data fit): an A whose
           held entries are 0 comes back, and in every fit the held entries are exactly 0.
    Then resample_counts_per_week: every week keeps its number of cells.
    """
    pi = np.array([0.7, 0.2, 0.1])
    A_changing = np.array([
        [0.5, 0.3, 0.2],
        [0.1, 0.6, 0.3],
        [0.3, 0.1, 0.6],
    ])
    A_close_to_identity = np.array([
        [0.90, 0.04, 0.06],
        [0.10, 0.80, 0.10],
        [0.20, 0.10, 0.70],
    ])
    for name, A in [("shares that change a lot", A_changing), ("shares that hardly change", A_close_to_identity)]:
        proportions = population_model.get_proportions(pi, A, 4)
        fits, best_index = starting_values.fit_pi_A_to_counts_from_several_starts(
            1e6 * proportions,
            10,
            np.random.default_rng(0),
        )
        best = fits[best_index]
        proportions_fit = population_model.get_proportions(best["pi"], best["A"], 4)
        A_error = np.abs(best["A"] - A).max()
        assert np.allclose(proportions_fit, proportions, atol=1e-4)
        if A is A_changing:
            assert np.allclose(best["pi"], pi, atol=1e-4) and A_error < 1e-4
        print(f"fit to exact counts, {name}: fitted p_t equal the exact p_t; largest error in A {A_error:.4f}")

    A_with_held_zeros = np.array([
        [0.5, 0.3, 0.2],
        [0.1, 0.6, 0.3],
        [0.0, 0.0, 1.0],
    ])
    fixed_zero = A_with_held_zeros == 0   # MU -> MA and MU -> T held at 0
    fits, best_index = starting_values.fit_pi_A_to_counts_from_several_starts(
        1e6 * population_model.get_proportions(pi, A_with_held_zeros, 4),
        10,
        np.random.default_rng(0),
        fixed_zero=fixed_zero,
    )
    assert all(np.all(fit["A"][fixed_zero] == 0) for fit in fits), "a held entry of A moved away from 0"
    A_error = np.abs(fits[best_index]["A"] - A_with_held_zeros).max()
    assert A_error < 1e-4
    print(f"fit to exact counts, entries held at 0: they stay exactly 0 in all {len(fits)} fits; "
          f"largest error in A {A_error:.4f}")

    counts = np.array([[144, 3, 30], [409, 8, 88]])
    resampled = population_model.resample_counts_per_week(counts, np.random.default_rng(0))
    assert np.array_equal(resampled.sum(axis=1), counts.sum(axis=1))
    print("resample_counts_per_week keeps the number of cells of every week")


if __name__ == "__main__":
    run_real_data_checks()
    run_state_order_checks()
    run_label_count_fit_checks()
    print("all real-data checks passed")
