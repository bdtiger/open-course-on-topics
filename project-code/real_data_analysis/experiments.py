"""
Experiments on the real data. preprocessing.py turns the data file into X, weeks and the side table;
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
from model.utils import save_results

RESULTS_DIR = Path(__file__).resolve().parent / "results"  # created on first save


def run_real_data_summary(number_of_bins=30):
    """
    A look at the cells before fitting: how many cells there are in each group, and what the values
    of each gene look like in each state. Nothing is fitted.

        Step 1. Read the data file and turn it into X, weeks and the side table (cells_to_arrays).
        Step 2. Count the cells in every group of week, state, batch and gate.
        Step 3. Per gene: number_of_bins equal bins from 0 to the largest value of that gene over all
                kept cells. The three states share the bins, so their histograms can be compared.
        Step 4. Per gene and state: the number of cells in each bin, and the number of cells whose
                value is exactly 0 (the first bin also holds small values above 0).
        Step 5. Save.

    Parameters
    ----------
    number_of_bins: int, bins per gene histogram (default 30)

    Returns
    -------
    None; writes results/real_data_summary.json with
        states, weeks, genes:  the order of the arrays below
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
    X, weeks, side_table = preprocessing.cells_to_arrays(adata, genes)
    states = side_table["state"].to_numpy()

    # Step 2. Cells per group of week, state, batch and gate, in the state order MA, T, MU
    groups = side_table.assign(
        week=weeks,
        state=pd.Categorical(states, categories=preprocessing.STATES),
    )
    cell_counts = (
        groups.groupby(["week", "state", "batch", "gate"], observed=True)
        .size()
        .reset_index(name="cells")
    )
    assert cell_counts["cells"].sum() == len(X), "every cell must be in exactly one group"
    for batch in ["ss2", "ss3"]:
        is_batch = (side_table["batch"] == batch).to_numpy()
        table = pd.crosstab(states[is_batch], weeks[is_batch])
        table = table.reindex(index=preprocessing.STATES, columns=range(4), fill_value=0)
        print(f"cells in {batch} (rows MA, T, MU; columns week 0-3):\n", table.to_numpy())

    # Steps 3 and 4. Per gene: shared bins, then the cells of each state in each bin and at exactly 0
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

    # Step 5. Save everything the figures need
    path = save_results(
        RESULTS_DIR,
        "real_data_summary",
        {
            "data_file": preprocessing.DATA_PATH.name,
            "states": preprocessing.STATES,
            "weeks": sorted(preprocessing.DAY_TO_WEEK.values()),
            "genes": genes,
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


if __name__ == "__main__":
    run_real_data_summary()
