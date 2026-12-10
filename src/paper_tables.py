"""Data summaries for the two tables in the PDF."""
import numpy as np
import pandas as pd

import dataset_utils as du
from regression import compute_stats_for_regression, regression_line


def domain_summary():
    counts = (
        du.df.loc[du.df.experimental_condition.isin(["Control", "Consensus"])]
        .groupby(["domain_name", "task_id", "experimental_condition"], observed=True)
        .size().unstack("experimental_condition").groupby(level="domain_name").mean()
    )
    rows = []
    for domain, index in du.ORDERED_DOMAINS.items():
        subset = du.df.loc[du.df.domain_name == domain]
        example = subset.sort_values("task_id").iloc[0].prompt
        rows.append((index, domain.replace("_", " "), du.C_PER_DOMAIN[domain],
                     example, counts.loc[domain, "Control"], counts.loc[domain, "Consensus"]))
    frame = pd.DataFrame(rows, columns=["ID", "Domain", "Copying rate", "Example prompt",
                                        "Mean control count", "Mean social influence count"])
    return frame.set_index("ID").round({"Copying rate": 2, "Mean control count": 0,
                                         "Mean social influence count": 0})


def copying_thresholds():
    params = du.TASK_PARAMS_DICT
    correct_fraction = {
        task: np.mean(np.asarray(row["ctrl_ans"], dtype=float) == float(row["correct"]))
        for task, row in params.items()
    }
    rows = []
    for threshold in (0.10, 0.01, 0.0):
        data = compute_stats_for_regression(
            func_x=lambda task: params[task]["c"],
            func_y=lambda task: params[task]["scores"][1] - params[task]["scores"][0],
            filter=lambda task: correct_fraction[task] <= threshold,
        )
        domain_slope, _, _, domain_p, _ = regression_line(data, fit_on="means", cluster=False)["main"]
        task_slope, _, _, task_p, _ = regression_line(data, fit_on="all", cluster=False)["main"]
        rows.append((100 * threshold, len(data["X_all"]), domain_slope, task_slope, domain_p, task_p))
    return pd.DataFrame(rows, columns=["Threshold (%)", "Retained tasks", "Domain slope",
                                       "Task slope", "Domain p", "Task p"]).round(4)

