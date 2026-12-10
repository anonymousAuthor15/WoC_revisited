"""Paths anchored to the replication checkout."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN_DIR = ROOT.as_posix() + "/"
EXPERIMENT_DIR = MAIN_DIR + "experiment_data/"
AUXILIARY_DIR = MAIN_DIR + "src/auxiliary/"
DATA_DIR = MAIN_DIR + "src/data/"
PLOTS_DIR = MAIN_DIR + "src/plots/"
