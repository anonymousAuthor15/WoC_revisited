"""Data preparation and notebook setup."""
from pathlib import Path

from config import EXPERIMENT_DIR, PLOTS_DIR


def prepare():
    from data_cleaning import main as clean
    from data_processing import main as process

    experiment = Path(EXPERIMENT_DIR)
    if not (experiment / "crowd_full.pkl").exists():
        if not (experiment / "crowd.pkl").exists():
            process()
        clean()
    for folder in ("WOC", "theory", "simulations"):
        (Path(PLOTS_DIR) / folder).mkdir(parents=True, exist_ok=True)



def render(draw):
    from io import BytesIO
    from IPython.display import Image, display
    import matplotlib.pyplot as plt
    import numpy as np

    # Keep visual jitter deterministic and independent of cell execution order.
    random_state = np.random.get_state()
    np.random.seed(123)
    try:
        figure = draw()
        try:
            with BytesIO() as preview:
                figure.savefig(preview, format="png", dpi=300, bbox_inches="tight")
                display(Image(data=preview.getvalue(), width=650))
            if hasattr(figure, "convergence_summary"):
                summary = figure.convergence_summary.rename(columns={
                    "statistic": "Statistic",
                    "c": "Copying rate (c)",
                    "lambda": "Social weight (lambda)",
                    "tolerance": "Tolerance",
                    "n_sims": "Runs",
                    "median_time": "Median time (timesteps)",
                    "p95_time": "95% time (timesteps)",
                })
                print("95% time is the first timestep by which at least 95% of runs have converged.")
                display(summary.style.hide(axis="index").format(precision=2))
        finally:
            plt.close(figure)
    finally:
        np.random.set_state(random_state)


def render_simulation(mode, draw):
    from config import DATA_DIR
    from itertools import product

    directory = Path(DATA_DIR) / mode
    if mode == "convergence":
        paths = [
            directory / f"sim_{statistic}_c{copying:.2f}_lambda{weight:.2f}.pkl"
            for statistic, copying, weight in product(
                ("mean", "median"), (0.0, 0.15, 0.30, 0.45), (0.0, 0.2, 0.5, 0.8)
            )
        ]
    else:
        filename = {
            "trajectories": "trajectories.pkl",
            "experimental-convergence": "experimental_convergence.csv",
            "empirical-100": "run.json",
            "empirical-20000": "run.json",
        }[mode]
        paths = [directory / filename]
    if all(path.is_file() for path in paths):
        render(draw)
    else:
        print(f"Generate the inputs with: python src/run_simulations.py {mode}")

