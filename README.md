
# Social influence and collective wisdom in sequential estimation

Replication package for "Social influence and collective wisdom in sequential estimation". File `replication.ipynb` reproduces the full statistical analysis.

## Data
The project uses the dataset introduced by Simoiu, Sumanth, Mysore, and Goel (2019), *Studying the “Wisdom of Crowds” at Scale*. (available here https://github.com/stanford-policylab/wisdom-of-crowds/tree/master/data/original)..

Place these files in `experiment_data/original/`, keeping the filenames shown:

`answers.csv.zip`
`domains.csv.zip`
`tasks.csv.zip`
`users.csv`
`predicted_ranks.csv`.
The first three files are read directly as ZIP archives; `users.csv` and `predicted_ranks.csv` must be extracted.

## Setup

Create a virtual environment with Python 3.14. The dependency versions below were verified together. Each command is run from the project root.

```sh
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell.

```sh
python -m pip install -r requirements.txt
```

The notebook prepares the experimental data on first run. To prepare it separately, run `python src/data_processing.py` followed by `python src/data_cleaning.py`.

## Simulation build and runs

GCC or Clang on Linux or macOS

```sh
mkdir -p build
g++ -std=c++17 -O3 -DNDEBUG -ffp-contract=off -pthread src/simulations.cpp -o build/simulations
```

MSVC in an x64 Developer PowerShell or Developer Command Prompt

```powershell
mkdir build
cl /nologo /O2 /EHsc /std:c++17 /utf-8 /fp:strict /Fo:build\simulations.obj /Fe:build\simulations.exe src\simulations.cpp
```

Generate the simulation inputs for Figures 1, 4, 8, and 22–24.

```sh
python src/run_simulations.py trajectories
python src/run_simulations.py convergence
python src/run_simulations.py experimental-convergence
python src/run_simulations.py empirical-100
python src/run_simulations.py empirical-20000
```

`src/run_simulations.py` exports control pools, invokes the executable, and summarizes the simulated errors. The C++ program has four modes listed by `simulations --help`. The two empirical recipes call the same C++ mode with different horizons. See `python src/run_simulations.py --help` for `--exe` and `--out`. For a quick run use `--smoke --out src/data/smoke/<mode>`.

| Recipe | Horizon and replications | Seed | Output |
| --- | --- | --- | --- |
| `trajectories` | 10,000 users, 100 runs per aggregator and influence condition | 123 | Beta(2, 3) trajectories |
| `convergence` | 100,000 users, 1,000 runs for each of 32 statistic × c × λ settings | 123 | Convergence times at a tolerance of 0.01 |
| `experimental-convergence` | 125 users, 100 runs per task and parameterization, initialized from the control pool | 123 | Mean last update time and terminal median |
| `empirical-100` | 399 tasks, 100 arrivals, 200 runs per task and method | 123 | Normalized checkpoint errors for pairwise wins |
| `empirical-20000` | 399 tasks, 20,000 arrivals, 200 runs per task and method | 123 | Normalized checkpoint errors and domain mean decompositions |

The trajectory and Figure 8 simulations seed one random-number stream with 123 and consume it in a fixed order. The Figure 21 bootstrap likewise seeds one stream with 123. The multithreaded recipes retain separate streams for each job. Normal-belief convergence seeds each setting with 123 plus its setting index. The empirical runs derive each task and method stream from 123, the task ID, and the method index. Use `--threads` to set the worker count on those recipes.

The 100,000-user convergence run and the 20,000-user empirical run can take several minutes or longer. The recipes write only the output needed by their figures. The empirical executable supports `--full-trajectories` when full vote and aggregation paths are needed. 

Figure 8 uses C++ simulations regenerated with seed 123. Set `recompute = True` in the Figure 8 cell to rerun them. The original task averages are retained in `src/auxiliary/figure08_convergence_times.json` for comparison.

## Notebook

```sh
python -m notebook replication.ipynb
```

Select the project environment’s Python kernel and run all cells. Each simulation figure cell reports its input-generation command when the corresponding outputs are absent. Run the five commands above before a complete notebook run.

| PDF figure | Panel content | Simulation recipe |
| --- | --- | --- |
| 1 (p. 7) | Beta trajectories and influence curves | `trajectories` |
| 2 (p. 8) | Influence curves as copying varies | — |
| 3 (p. 12) | Influence curves as social weight varies | — |
| 4 (p. 13) | Time to convergence in normal-belief simulations | `convergence` |
| 5 (p. 17) | Social influence curve and trajectories for task 10004 | — |
| 6 (p. 19) | Control median versus control mean | — |
| 7 (p. 21) | Median percentile score versus copying rate | — |
| 8 (p. 23) | Observed and predicted convergence times | `experimental-convergence` |
| 9 (p. 24) | Median percentile scores by starting accuracy | — |
| 10 (p. 51) | Task-level differences in percentile scores | — |
| 11 (p. 52) | Percentile scores by control-response skewness | — |
| 12 (p. 53) | Control median versus control geometric mean | — |
| 13 (p. 54) | Control median versus social influence median | — |
| 14 (p. 55) | Domain-level and task-level regressions | — |
| 15 (p. 57) | Sensitivity to coincidental agreement | — |
| 16 (p. 58) | Leave-one-domain-out sensitivity | — |
| 17 (p. 59) | Normalized absolute and root mean squared errors | — |
| 18 (p. 61) | Predicted equilibrium intervals by domain | — |
| 19 (p. 62) | Equilibrium intervals and trajectories for calorie questions | — |
| 20 (p. 63) | Fitted social weights by domain | — |
| 21 (p. 64) | Bootstrap check of fitted social weights | — |
| 22 (p. 67) | Pairwise MSE wins after 100 users | `empirical-100` |
| 23 (p. 69) | Normalized variance through 20,000 users | `empirical-20000` |
| 24 (p. 70) | Normalized MSE decomposition after 20,000 users | `empirical-20000` |

The notebook also computes the exclusion regressions for Table 2.

## Files and structure
- `src/auxiliary/` supplies the source checkout’s estimated task statistics, domain ordering, copying rates, and fitted social weights. 
- `build/`, processed experimental pickles, simulation outputs, and plots should be generated locally



