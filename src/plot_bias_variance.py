"""Summarize C++ checkpoints and render the existing empirical simulation figures."""

import numpy as np
import pandas as pd

from general_utils import DisplayProgressBar
from simulation_comparisons import COMBINATIONS


METRICS = ("bias", "bias2", "variance", "mse")


def summarize_errors(errors, weights):
    bias = errors.mean(axis=0)
    centered = errors - bias
    count = errors.shape[0]
    boot_shift = (weights @ centered) / count
    boot_second = (weights @ (centered**2)) / count
    boot_bias = bias + boot_shift
    boot_variance = np.maximum(boot_second - boot_shift**2, 0) * count / (count - 1)
    boot_mse = boot_second + 2 * boot_shift * bias + bias**2

    values = np.stack((bias, bias**2, errors.var(axis=0), (errors**2).mean(axis=0)))
    if not np.allclose(values[1] + values[2], values[3], rtol=1e-12, atol=1e-15):
        raise ValueError("MSE does not equal squared bias plus variance")
    metrics = dict(zip(METRICS, values))
    for name, samples in zip(METRICS, (boot_bias, boot_bias**2, boot_variance, boot_mse)):
        metrics[f"{name}_ci_low"], metrics[f"{name}_ci_high"] = np.percentile(
            samples, [2.5, 97.5], axis=0
        )
    return metrics


def summarize_run(results_dir, manifest, bootstrap_samples, *, methods=COMBINATIONS):
    users = manifest["users"]
    reps = manifest["replications"]
    checkpoints = manifest["checkpoints"]
    # Reuse the same resampled runs at each checkpoint within a task and method.
    probabilities = np.full(reps, 1 / reps)
    tasks = {}
    for line in (results_dir / "task_inputs.txt").read_text(encoding="ascii").splitlines():
        domain, task, *_ = line.split()
        tasks.setdefault(domain, []).append(int(task))

    selected = [(index, condition, statistic)
                for index, (condition, statistic) in enumerate(COMBINATIONS)
                if (condition, statistic) in methods]
    progress = DisplayProgressBar(len(tasks), prefix='Summarizing domains')
    for domain, task_ids in tasks.items():
        rows = []
        for task_id in task_ids:
            for index, condition, statistic in selected:
                name = f"{users}_{condition}_{statistic}"
                folder = results_dir / domain / str(task_id)
                errors = np.fromfile(folder / f"checkpoint_errors_{name}.bin", dtype=np.float64)
                errors = errors.reshape(reps, len(checkpoints))
                if not np.isfinite(errors).all():
                    raise ValueError(f"Nonfinite checkpoint errors for {domain}/{task_id}/{name}")
                rng = np.random.default_rng([manifest["seed"], task_id, index])
                weights = rng.multinomial(reps, probabilities, size=bootstrap_samples).astype(float)
                rows.append(pd.DataFrame({
                    "N": checkpoints, "task_id": task_id, "config_id": manifest["config_id"],
                    "condition": condition, "statistic": statistic,
                    **summarize_errors(errors, weights),
                }))
        summary = pd.concat(rows, ignore_index=True)
        summary = summary.groupby(["N", "condition", "statistic"], as_index=False).mean(numeric_only=True)
        summary["label"] = summary["condition"] + "\n" + summary["statistic"]
        for n, frame in summary.groupby("N"):
            path = results_dir / domain / f"mse_split_N{n}.pkl"
            partial = path.with_suffix(".pkl.partial")
            frame.drop(columns="N").reset_index(drop=True).to_pickle(partial)
            partial.replace(path)
        progress.update()


