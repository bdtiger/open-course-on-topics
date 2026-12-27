"""
Checks for preprocessing.py on adata_final.h5ad: the arrays the fit gets.
Skipped if the data file is not on this computer.
Run after changing preprocessing.py, from real_data_analysis/:  ../../.venv/bin/python checks.py
"""
import warnings

import anndata
import numpy as np
import pandas as pd

import preprocessing   # preprocessing.MARKER_GENES, preprocessing.cells_to_arrays, ...


def run_real_data_checks():
    """
    Real data (preprocessing.py): the arrays the fit gets from adata_final.h5ad.
    Skipped if the data file is not on this computer.
    """
    if not preprocessing.DATA_PATH.exists():
        print("real-data checks skipped, data file not found:", preprocessing.DATA_PATH)
        return
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Transforming to str index")  # anndata note on reading the file
        adata = anndata.read_h5ad(preprocessing.DATA_PATH)
    raw_before = adata.raw.X.copy()
    X, weeks, side_table = preprocessing.cells_to_arrays(adata, preprocessing.MARKER_GENES)
    print("real data: X", X.shape, "| weeks", weeks.shape, "| side table", side_table.shape)

    # 46 genes, each once: 21 from the read-me's cluster-2 list and all 25 of its mural list
    assert len(preprocessing.T_MARKER_GENES) == 21 and len(preprocessing.MU_MARKER_GENES) == 25
    assert len(set(preprocessing.MARKER_GENES)) == 46
    assert X.shape == (2175, 46)

    # Weeks only 0-3, and every week present
    assert set(np.unique(weeks)) == {0, 1, 2, 3}

    # Cells per state and week equal the counts of the file's labels (visualization.ipynb)
    cells_per_state_and_week = pd.crosstab(side_table["state"], weeks).reindex(index=preprocessing.STATES)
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

    # Side table: one row per cell of X, and only the label, batch, gate and sex
    assert len(side_table) == len(X) == len(weeks)
    assert list(side_table.columns) == ["state", "batch", "gate", "sex"]

    # Scale fix: after undoing the final log1p, every cell sums to 10^4 over all genes, in both batches
    values = preprocessing.rebuild_values(adata[side_table.index])
    totals = np.asarray(values.expm1().sum(axis=1)).ravel()
    print("per-cell total after the scale fix: smallest", totals.min().round(4), "| largest", totals.max().round(4))
    assert np.allclose(totals, 1e4)

    # Scale fix against a direct calculation on the full row of 3 ss2 and 3 ss3 cells:
    # undo log1p (once for ss2, twice for ss3), scale to 10^4, log1p, then pick the marker genes
    gene_columns = adata.raw.var_names.get_indexer(preprocessing.MARKER_GENES)
    for batch, times_logged in [("ss2", 1), ("ss3", 2)]:
        for i in np.where(side_table["batch"] == batch)[0][:3]:
            cell_values = adata.raw[side_table.index[i]].X.toarray().ravel().astype(np.float64)
            for _ in range(times_logged):
                cell_values = np.expm1(cell_values)
            expected = np.log1p(1e4 * cell_values / cell_values.sum())[gene_columns]
            assert np.allclose(X[i], expected)

    # The data file in memory is not changed
    assert (adata.raw.X != raw_before).nnz == 0


if __name__ == "__main__":
    run_real_data_checks()
    print("all real-data checks passed")
