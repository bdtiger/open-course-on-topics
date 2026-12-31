"""
Real data: turn adata_final.h5ad into the arrays the population model is fitted on.

Preprocessing only: no fitting, no plots, no prints. The fit gets only X and weeks. The state, batch,
gate and sex of every cell go into a separate table, cell_labels, which is used only to check the
result afterwards, so the toy data and the real data go through the same fitting code.

The gene values come from adata.raw, with ss2 and ss3 put back on one scale first; rebuild_values explains why.

Use:
    adata = anndata.read_h5ad(DATA_PATH)
    X, weeks, cell_labels = cells_to_arrays(adata, MARKER_GENES)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

DATA_PATH = Path(__file__).resolve().parent.parent.parent / "course-topic-project/data-from-chiara/h5ad/adata_final.h5ad"

DAY_TO_WEEK = {"Healthy": 0, "D7": 1, "D14": 2, "D21": 3}  # The day of each cell is in obs["ischemia"]
STATES = ["MA", "T", "MU"]
BATCHES = ["ss2", "ss3"]

# The top 25 genes of cluster 2 (T) and the top 25 genes of the mural cells (MU), as listed in the
# dataset read-me, in its order
READ_ME_T_GENES = [
    "Ttn", "Sfi1", "Duxf3", "AW822073", "Fau-ps2", "Neb", "Gapdh", "Ilk", "Ppp1ca",
    "Tpt1", "Rac1", "Aldh2", "Cfl1", "Ubb", "Tmem50a", "Anxa5", "Taf10", "Rps3",
    "App", "Rpl13", "Eif4h", "Atp5c1", "Pdia3", "Eef1a1", "Hsp90b1",
]
READ_ME_MU_GENES = [
    "Notch3", "Gucy1a1", "Itga7", "Myl9", "Pdgfrb", "Cald1", "Cpe", "Mylk", "Myh11",
    "Rbpms", "Tinagl1", "Epas1", "Mcam", "Ndufa4l2", "Tpm1", "Rasl12", "Atp1b2",
    "Ano1", "Gucy1b1", "Rgs5", "Tpm2", "Pde3a", "Mfge8", "Dlc1", "Acta2",
]

# Marker genes: the read-me genes, without the four of the cluster-2 list that are not in the file
GENES_NOT_IN_FILE = ["Duxf3", "AW822073", "Rpl13", "Atp5c1"]
T_MARKER_GENES = [gene for gene in READ_ME_T_GENES if gene not in GENES_NOT_IN_FILE]   # 21 genes
MU_MARKER_GENES = list(READ_ME_MU_GENES)                                                # 25 genes
MARKER_GENES = T_MARKER_GENES + MU_MARKER_GENES  # 46 genes, always in this order

# The genes the paper names for T against macrophage cluster 0 (Amoedo et al. 2024, Results p. 689,
# Fig. 3a,b): mural genes higher in T, macrophage genes lower in T. Used only in the test runs.
PAPER_T_HIGHER_GENES = ["Pdgfrb", "Adamts2", "Ano1", "Sema5a", "Cacna1c", "Myh11"]
PAPER_T_LOWER_GENES = [
    "Ptprc", "Cx3cr1", "Tlr2", "Tlr7", "Cd68", "Mrc1", "Cd300lb", "Sirpa", "Anxa2", "Anxa5", "Anxa6",
]
PAPER_GENES_ADDED = [gene for gene in PAPER_T_HIGHER_GENES + PAPER_T_LOWER_GENES if gene not in MARKER_GENES]  # 13 genes
MARKER_AND_PAPER_GENES = MARKER_GENES + PAPER_GENES_ADDED   # 59 genes

# The sort gate (obs["cell_identity"]) that was sorted only on day 21, in ss2
DAY_21_ONLY_GATE = "tdtomato+_GFP+"


def label_cells(adata):
    """
    Label every cell of the file MA, T, MU or other, as in the dataset read-me:
        T     = cluster_ct "2" (PDGFRb+ macrophages),
        MA    = cell_type "Macrophages", except the T cells,
        MU    = cell_type "Mural cells",
        other = every other cell type (FAPs, APCs, T-cells, ...).

    Parameters
    ----------
    adata: AnnData read from DATA_PATH

    Returns
    -------
    state: (n_cells,) array of str, "MA", "T", "MU" or "other", in the order of adata.obs
    """
    obs = adata.obs
    is_T = (obs["cluster_ct"].astype(str) == "2").to_numpy()
    is_MA = (obs["cell_type"].astype(str) == "Macrophages").to_numpy() & ~is_T
    is_MU = (obs["cell_type"].astype(str) == "Mural cells").to_numpy()
    return np.select(
        [is_MA, is_T, is_MU],
        STATES,
        default="other",
    )


def rebuild_values(adata):
    """
    Put the gene values of ss2 and ss3 cells on one scale: log1p of counts per 10^4.

    Why adata.raw and not adata.X
        adata.X holds only the 6176 highly variable genes, so 30 of the 46 MARKER_GENES are missing from it.
        Its values are z-scores (total counts and mitochondrial share regressed out, then every gene scaled),
        not expression levels. adata.raw.X is the matrix of adata.raw: every cell x all 22600 genes.

    Why adata.raw cannot be used as it is
        Chiara's notebook 2025_Integration_of_SS2_and_SS3_v1.ipynb read two files (In[60]):
            SS2_normalized_v2.h5ad: read counts
            SS3_normalized_v2.h5ad: log1p(counts per 10^4)
        It joined them (In[63]), applied log1p to all cells and saved the result as adata.raw (In[67]),
        with no normalisation in between. So adata.raw holds
            ss2 cells: log1p(read counts)
            ss3 cells: log1p(log1p(counts per 10^4))
        and the same gene looks much higher in ss2 cells than in ss3 cells. The notebook's later steps
        (highly variable genes, regress_out, scale, Scanorama) change only adata.X and an embedding, not adata.raw.

    Why undo the log and then take it again
        Cells can be scaled to the same total only as counts, not as logs. So the log is undone first, every
        cell is scaled to 10^4, and then log1p is taken again. Both batches end on the same scale,
        log1p(counts per 10^4), the scale the ss3 data already had before joining. Counts are very skewed
        (many zeros, a few very large values); the log scale is the usual one for single-cell values.

    For every cell:
        Step 1. Undo log1p: once for ss2 cells, twice for ss3 cells. Now every cell holds counts
                (ss2: read counts, ss3: counts per 10^4).
        Step 2. Scale the cell to a total of 10^4 over all genes of adata.raw.
        Step 3. Take log1p again.

    Parameters
    ----------
    adata: AnnData with .raw (cells x all genes) and obs["batch"], each cell "ss2" or "ss3"

    Returns
    -------
    values: sparse CSR matrix (cells x genes of adata.raw), log1p(counts per 10^4);
            same cell and gene order as adata.raw. adata itself is not changed.
    """
    batch = adata.obs["batch"].astype(str).to_numpy()
    assert set(batch) <= {"ss2", "ss3"}, "every cell must be in batch ss2 or ss3"
    values = sparse.csr_matrix(adata.raw.X).astype(np.float64)  # All 22600 genes; astype makes a copy

    # Only the non-zero entries are stored, in values.data. Since expm1(0) = 0 and log1p(0) = 0, steps 1
    # and 3 only need to change the stored entries. They are stored row by row:
    # the entries of cell i are values.data[values.indptr[i]:values.indptr[i + 1]].

    # Step 1. Undo log1p once for every cell, then a second time for the ss3 cells
    values.data = np.expm1(values.data)
    entry_is_ss3 = np.repeat(
        batch == "ss3",
        np.diff(values.indptr),
    )  # One entry per stored value: is its cell an ss3 cell?
    values.data[entry_is_ss3] = np.expm1(values.data[entry_is_ss3])

    # Step 2. Scale every cell to a total of 10^4
    totals = np.asarray(values.sum(axis=1)).ravel()
    assert np.all(totals > 0), "a cell has no counts"
    values = (sparse.diags(1e4 / totals) @ values).tocsr()  # Row i times 10^4 / total of cell i

    # Step 3. Take log1p again
    values.data = np.log1p(values.data)
    return values


def cells_to_arrays(adata, genes):
    """
    Turn the data file into the arrays the population model is fitted on.

        Step 1. Label every cell MA, T, MU or other (label_cells).
        Step 2. Keep the MA, T and MU cells, in the order of the file.
        Step 3. Put ss2 and ss3 on one scale (rebuild_values).
        Step 4. Keep only the given genes.
        Step 5. Day -> week: Healthy 0, D7 1, D14 2, D21 3.
        Step 6. Cell labels: state, batch, gate and sex of every kept cell. The fit never sees them.

    Parameters
    ----------
    adata: AnnData read from DATA_PATH
    genes: list of gene names, e.g. MARKER_GENES; every name must be in adata.raw

    Returns
    -------
    X:          (n_cells, d) float array, log1p(counts per 10^4); column k is genes[k]
    weeks:      (n_cells,) int array, the week (0-3) of every cell
    cell_labels: pandas DataFrame, row i is cell i of X, indexed by cell name; columns
                state (MA / T / MU), batch (ss2 / ss3), gate (FACS sort gate, from obs["cell_identity"]), sex
    """
    # Step 1. Label every cell
    state = label_cells(adata)

    # Step 2. Keep the MA, T and MU cells
    keep = state != "other"
    cells = adata[keep]

    # Step 3. One scale for both batches
    values = rebuild_values(cells)

    # Step 4. Keep only the given genes
    missing = [gene for gene in genes if gene not in cells.raw.var_names]
    assert not missing, f"genes not in adata.raw: {missing}"
    gene_columns = cells.raw.var_names.get_indexer(genes)
    X = values[:, gene_columns].toarray()

    # Step 5. Day -> week
    weeks = np.array([DAY_TO_WEEK[day] for day in cells.obs["ischemia"].astype(str)])

    # Step 6. Cell labels
    cell_labels = pd.DataFrame(
        {
            "state": state[keep],
            "batch": cells.obs["batch"].astype(str).to_numpy(),
            "gate": cells.obs["cell_identity"].astype(str).to_numpy(),
            "sex": cells.obs["sex"].astype(str).to_numpy(),
        },
        index=cells.obs_names,
    )
    return X, weeks, cell_labels


def scanorama_coordinates(adata):
    """
    The batch-corrected coordinates of the MA, T and MU cells, in the order of cells_to_arrays.
    Chiara's integration notebook made them with Scanorama from ss2 and ss3 (adata.obsm["Scanorama"])
    and clustered the cells on them; the labels come from that clustering.

    Parameters
    ----------
    adata: AnnData read from DATA_PATH

    Returns
    -------
    (n_cells, 50) float array, row i is the same cell as row i of X from cells_to_arrays
    """
    keep = label_cells(adata) != "other"
    return np.asarray(adata.obsm["Scanorama"])[keep]
