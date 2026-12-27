"""
Shared helpers for the toy example (toy/) and the real-data analysis (real_data_analysis/).

Currently: saving and loading experiment results.
Every experiment saves one JSON file, <results_dir>/<name>.json; the toy uses toy/toy_results/, the real data
real_data_analysis/results/. That file is the single source of truth: plots and the numbers quoted in the
report are made from it, never from a live run. To refresh a figure after changing values, rerun the
experiment (rewrites the JSON), then the plot file.
"""
import json

import numpy as np


def _to_builtin(value):
    """
    Convert numpy arrays and scalars to plain Python (lists, float, int) so json can write them.
    Works recursively through dicts and lists, so a whole results dict can be passed in.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {k: _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


def save_results(results_dir, name, results):
    """
    Save a results dict as <results_dir>/<name>.json (overwrites an existing file).

    Parameters
    ----------
    results_dir: pathlib.Path, the folder for the JSON files; created on first save
    name: str, file name without extension, e.g. "baum_welch_restarts"
    results: dict; may contain numpy arrays, numpy scalars, nested dicts and lists

    Returns
    -------
    pathlib.Path of the file written
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{name}.json"
    with open(path, "w") as f:
        json.dump(_to_builtin(results), f, indent=2)
    return path


def load_results(results_dir, name):
    """
    Load <results_dir>/<name>.json. Raises FileNotFoundError if the experiment has not been run.

    Parameters
    ----------
    results_dir: pathlib.Path, the folder given to save_results
    name: str, the name given to save_results

    Returns
    -------
    dict, the saved results; arrays come back as nested lists
    """
    with open(results_dir / f"{name}.json") as f:
        return json.load(f)
