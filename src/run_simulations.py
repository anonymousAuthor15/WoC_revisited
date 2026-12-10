"""Export empirical inputs, run the C++ engine, and summarize checkpoints."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from config import AUXILIARY_DIR, DATA_DIR, ROOT
from general_utils import load_from_file

DATA = Path(DATA_DIR)
DEFAULT_EXE = ROOT / "build" / ("simulations.exe" if os.name == "nt" else "simulations")
CHECKPOINTS = (50, 150, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2500,
               3000, 3500, 4000, 4500, 5000, 7500, 10000, 12500, 15000, 17500, 20000)
MODES = ("trajectories", "convergence", "experimental-convergence", "empirical-100", "empirical-20000")


def export_empirical_inputs(path, *, convergence=False, domain=None):
    import dataset_utils as du

    lambdas = load_from_file(f"{AUXILIARY_DIR}/lambda_fitting_per_domain_and_task.json")
    domains = [domain] if domain else list(du.ORDERED_DOMAINS)
    if convergence:
        # Match the order of task, copying-rate, and lambda settings in the source notebook.
        rows = du.df.loc[du.df.domain_name.isin(domains), ["task_id", "domain_name"]]
        tasks = rows.drop_duplicates("task_id").itertuples(index=False, name=None)
    else:
        tasks = ((task_id, name) for name in domains
                 for task_id in sorted(du.df.loc[du.df.domain_name == name, "task_id"].unique()))

    lines = []
    for task, name in tasks:
        control = np.asarray(du.get_answers(task), dtype=float)
        copying = du.C_PER_DOMAIN[name]
        fitted = lambdas[name][task]["wasserstein"]
        if convergence:
            for copy_key, c in (("c_task", du.TASK_PARAMS_DICT[task]["c"]), ("c_domain", copying)):
                for lambda_key, value in (("lambda_zero", 0), ("lambda_wass", fitted)):
                    numbers = [c, value, len(control), *control]
                    lines.append(f"{task} {copy_key} {lambda_key} " + format_values(numbers))
        else:
            numbers = [copying, fitted, du.get_correct_answer(task),
                       np.std(control), len(control), *control]
            lines.append(f"{name} {task} " + format_values(numbers))
    content = "\n".join(lines) + "\n"
    if path.exists() and path.read_text(encoding="ascii") != content:
        raise ValueError(f"Existing task inputs differ at {path}")
    path.write_text(content, encoding="ascii")
    return domains


def format_values(numbers):
    return " ".join(format(value, ".17g") for value in numbers)


def run_experiment(exe, mode, *, output, threads, domain=None, smoke=False, recompute=False):
    from setup_replication import prepare

    output.mkdir(parents=True, exist_ok=True)
    spec = output / "settings.json"
    settings = {"mode": mode, "smoke": smoke, "domain": domain}
    if spec.exists() and json.loads(spec.read_text(encoding="utf-8")) != settings:
        raise ValueError(f"Settings differ at {spec}. Use a separate output directory.")
    spec.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    args = [str(exe), mode]

    if mode == "trajectories":
        with TemporaryDirectory(dir=output) as temp:
            fresh = Path(temp) / "trajectories.pkl"
            subprocess.run([*args, "100" if smoke else "10000", "3" if smoke else "100", "123", str(fresh)],
                           check=True)
            fresh.replace(output / fresh.name)
    elif mode == "convergence":
        with TemporaryDirectory(dir=output) as temp:
            subprocess.run(
                [*args, "--users", "100" if smoke else "100000", "--sims", "3" if smoke else "1000",
                 "--threads", str(min(threads, 32)), "--seed", "123", "--median-tol", "0.01",
                 "--mean-tol", "0.01", "--summary-only", "--out", temp],
                check=True,
            )
            for fresh in sorted(Path(temp).glob("*.pkl")):
                fresh.replace(output / fresh.name)
    elif mode == "experimental-convergence":
        prepare()
        dest = output / "experimental_convergence.csv"
        if recompute or not dest.exists():
            with TemporaryDirectory(dir=output) as temp:
                inputs = Path(temp) / "task_inputs.txt"
                export_empirical_inputs(inputs, convergence=True, domain=domain)
                fresh = Path(temp) / dest.name
                subprocess.run([*args, str(inputs), str(fresh), "125",
                                "3" if smoke else "500", "123"], check=True)
                inputs.replace(output / inputs.name)
                fresh.replace(dest)
    else:
        prepare()
        users = 100 if smoke else int(mode.split("-")[1])
        reps = 4 if smoke else 200
        checkpoints = [50, users] if users == 100 else list(CHECKPOINTS)
        with TemporaryDirectory(dir=output) as temp:
            staged = Path(temp)
            inputs = staged / "task_inputs.txt"
            domains = export_empirical_inputs(inputs, domain=domain)
            manifest = {
                "users": users, "replications": reps, "seed": 123, "config_id": 0,
                "checkpoints": checkpoints, "domains": domains,
                "corrected_wait_for_non_copiers": False,
            }
            subprocess.run([str(exe), "empirical", str(inputs), str(staged), str(users),
                            str(reps), str(threads), "123", "--fixed-arrivals",
                            *map(str, checkpoints)], check=True)
            if mode == "empirical-20000":
                from plot_bias_variance import summarize_run
                summarize_run(staged, manifest, 4 if smoke else 2000)
            (staged / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            for fresh in sorted(staged.rglob("*")):
                if fresh.is_file() and fresh.name != "run.json":
                    target = output / fresh.relative_to(staged)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    fresh.replace(target)
            (staged / "run.json").replace(output / "run.json")


def load_experimental_convergence(path):
    frame = pd.read_csv(path)
    return {
        copy_type: {
            lambda_type: by_lambda.set_index("task_id")["convergence"].to_dict()
            for lambda_type, by_lambda in by_copy.groupby("lambda")
        }
        for copy_type, by_copy in frame.groupby("copying")
    }


def figure8_convergence(*, recompute=False):
    """Load Figure 8 predictions, or rerun the model with seed 123."""
    output = DATA / "experimental-convergence"
    path = output / "experimental_convergence.csv"
    if recompute or not path.is_file():
        if not DEFAULT_EXE.is_file():
            raise FileNotFoundError(f"Build the simulation executable first: {DEFAULT_EXE}")
        run_experiment(DEFAULT_EXE, "experimental-convergence", output=output,
                       threads=1, recompute=recompute)
    return load_experimental_convergence(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 1), help="Worker count for multithreaded recipes.")
    parser.add_argument("--domain", help="Limit an empirical run to one domain in a separate output folder")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.threads <= 128:
        parser.error("--threads must be between 1 and 128")
    if (args.smoke or args.domain) and args.out is None:
        parser.error("--smoke and --domain require a separate --out")
    if args.domain and args.mode not in {"experimental-convergence", "empirical-100", "empirical-20000"}:
        parser.error("--domain is only available for empirical simulations")
    if not args.exe.is_file():
        parser.error(f"Build the simulation executable first: {args.exe}")
    run_experiment(args.exe.resolve(), args.mode, output=args.out or DATA / args.mode,
                   threads=args.threads, domain=args.domain, smoke=args.smoke, recompute=True)


if __name__ == "__main__":
    main()

