"""Paper figures derived from C++ checkpoint files."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DATA_DIR, PLOTS_DIR
from dataset_utils import C_PER_DOMAIN
from simulation_comparisons import COMBINATIONS, LABELS, compare_conditions, plot_mse_decomposition_grid, plot_simulation_mse_heatmap
from simulation_plots import plot_mse_over_N_all_statistics

DATA = Path(DATA_DIR)
PLOTS = Path(PLOTS_DIR) / "simulations"


def plot_task_mse_heatmap(results=None):
    results = Path(results or DATA / "empirical-100")
    spec = json.loads((results / "run.json").read_text(encoding="utf-8"))
    users, reps, checkpoints = spec["users"], spec["replications"], spec["checkpoints"]
    rows = []
    for line in (results / "task_inputs.txt").read_text(encoding="ascii").splitlines():
        domain, task, *_ = line.split()
        row = {"task_id": int(task)}
        for (condition, statistic), label in zip(COMBINATIONS, LABELS, strict=True):
            path = results / domain / task / f"checkpoint_errors_{users}_{condition}_{statistic}.bin"
            errors = np.fromfile(path, dtype="<f8").reshape(reps, len(checkpoints))
            row[label] = np.mean(errors[:, -1] ** 2)
        rows.append(row)
    scores = pd.DataFrame(rows).set_index("task_id")
    comparison = compare_conditions(scores, metric="mse", title="", show_tables=False)
    plt.close(comparison["figure"])
    return plot_simulation_mse_heatmap(
        comparison["win_percentages"], saveto=PLOTS / f"task_mse_pairwise_heatmap_N{users}.png",
    )["figure"]


def plot_normalized_variance(results=None):
    results = Path(results or DATA / "empirical-20000")
    spec = json.loads((results / "run.json").read_text(encoding="utf-8"))
    users, checkpoints = spec["users"], spec["checkpoints"]
    domains = sorted(spec["domains"], key=C_PER_DOMAIN.__getitem__)
    markers = {50, 150, 500, 1750, 5000, users}
    figures_before = set(plt.get_fignums())
    plot_mse_over_N_all_statistics(
        domains=domains, Ns=checkpoints, mask=[n in markers for n in checkpoints],
        saveto=str(PLOTS / f"mse_curves_all_domains_{checkpoints[0]}-{users}_cpp"),
        results_dir=results, x_ticks=(100, 1000, 5000, users) if users > 5000 else (50, users),
    )
    bias, variance, mse = sorted(set(plt.get_fignums()) - figures_before)
    plt.close(bias)
    plt.close(mse)
    return plt.figure(variance)


def plot_mse_decomposition(results=None):
    results = Path(results or DATA / "empirical-20000")
    spec = json.loads((results / "run.json").read_text(encoding="utf-8"))
    users = spec["users"]
    return plot_mse_decomposition_grid(
        sorted(spec["domains"], key=C_PER_DOMAIN.__getitem__), N=users, results_dir=results,
        horizontal=True, ylabel=None, saveto=PLOTS / f"mse_decomposition_grid_N{users}_cpp_horizontal.png",
    )["figure"]

