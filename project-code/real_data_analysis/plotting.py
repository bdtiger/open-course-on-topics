"""
Plot style and panels for the real-data figures (plots.py): the colours, the matplotlib defaults,
saving a figure, and the probability-matrix heatmap (for the fitted A). The same style as the toy
figures in toy/toy_plots.py, so both parts of the report look alike.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

FIGURES_DIR = Path(__file__).resolve().parent.parent.parent / "progress-report" / "figures"

# Colours. Categorical: fixed order, one per restart. Magnitude: one hue, light to dark.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
STATE_COLOURS = {"MA": SERIES[0], "T": SERIES[1], "MU": SERIES[2]}   # Blue, orange, green
FITTED_STATE_COLOURS = {"MA (a)": SERIES[0], "MA (b)": SERIES[4], "MU": SERIES[2]}   # Blue, pink, green: never T's orange
BATCH_COLOURS = {"ss2": SERIES[6], "ss3": SERIES[3]}   # Violet and amber: never the colour of a state
GRAY = "#52514e"
GRID = "#e7e6e1"
BLUES = LinearSegmentedColormap.from_list("blues", ["#fcfcfb", "#2a78d6", "#0d3b73"])


def apply_style():
    """Set the matplotlib defaults used by every figure (serif font, small text, light axes)."""
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8,
        "axes.edgecolor": "#b3b2ad", "axes.linewidth": 0.5,
        "xtick.color": GRAY, "ytick.color": GRAY,
        "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
    })


def save_figure(fig, name):
    """
    Save a figure as figures/<name>.pdf (for the report) and figures/<name>.png (to look at).

    Parameters
    ----------
    fig: matplotlib Figure
    name: str, file name without extension

    Returns
    -------
    pathlib.Path of the pdf written
    """
    FIGURES_DIR.mkdir(exist_ok=True)
    path = FIGURES_DIR / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("saved", path)
    return path


def plot_matrix(matrix, row_labels, col_labels, ax, title=""):
    """
    Panel: one probability matrix as a heatmap with the value written in every cell.

    Parameters
    ----------
    matrix: (R, C) values in [0, 1]
    row_labels: list of str, length R
    col_labels: list of str, length C
    ax: matplotlib Axes to draw on
    title: str, optional

    Returns
    -------
    ax
    """
    matrix = np.asarray(matrix)
    ax.imshow(matrix, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=5.8,
                color="white" if matrix[i, j] > 0.5 else "#0b0b0b",
            )
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=7.5)
    return ax
