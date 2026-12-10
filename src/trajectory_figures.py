"""Observed task trajectories, equilibrium intervals, and lambda fits."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import dataset_plots as dp
import dataset_utils as du
import palette as pal
from config import AUXILIARY_DIR, DATA_DIR, PLOTS_DIR
from general_utils import load_from_file

task_params_dict = du.TASK_PARAMS_DICT
ordered_domains = du.ORDERED_DOMAINS
c_per_domain = du.C_PER_DOMAIN
df = du.df

from pathlib import Path
from regression import all_tasks_regression


def plot_task_trajectory():
    fig, ax = plt.subplots(figsize=(4, 4.5))
    dp.plot_sic_with_traj(
        10004, vertical=False, ax=ax, plot_conf_int=True,
        title="Estimate the price in USD as listed in Amazon\nof an Apple iPad Air 2 9.7-inch 32GB",
    )
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(f"{PLOTS_DIR}WOC/10004_sic.png", bbox_inches="tight", dpi=300)
    return fig


def plot_equilibrium_intervals():
    fig, ax = plt.subplots(figsize=(12, 4))
    dp.boxplot_domains(ax=ax)
    fig.savefig(f"{PLOTS_DIR}all_domains_prediction.png", dpi=300)
    return fig


def plot_calorie_trajectories():
    return dp.multi_task_plot_norm_horizontal(
        "calories", normalization="perc1_1", plot=False,
        saveto=Path(PLOTS_DIR) / "calories_perc1_1.png",
    )


def plot_lambda_distribution():
    lambdas = load_from_file(f"{AUXILIARY_DIR}/lambda_fitting_per_domain_and_task.json")
    fig, axes = plt.subplots(4, 5, figsize=(12, 6.5), sharex=True, sharey=True)
    for domain, ax in zip(ordered_domains, axes.flat, strict=True):
        values = [values["wasserstein"] for task, values in lambdas[domain].items()
                  if isinstance(task, int)]
        ax.hist(values, bins=np.linspace(0, 1, 11), color=pal.PREDICTION,
                edgecolor="0.35", linewidth=0.6)
        mean = np.mean(values)
        ax.axvline(mean, ls="--", color="0.4", lw=1)
        ax.text(0.97, 0.96, f"mean = {mean:.2f}", ha="right", va="top", fontsize=8,
                transform=ax.transAxes, bbox={"facecolor": "white", "edgecolor": "0.7"})
        ax.set_title(domain.replace("_", " "), fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6))
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency")
    fig.supxlabel(r"Estimated $\lambda$")
    fig.tight_layout()
    fig.savefig(f"{PLOTS_DIR}lambdas_per_domain.png", dpi=300)
    return fig


def estimate_lambda_bootstrap(repetitions=1000, seed=123):
    """Compare fitted and resampled control distributions by Wasserstein distance."""
    from scipy.stats import wasserstein_distance

    fits = load_from_file(f"{AUXILIARY_DIR}/lambda_fitting_per_domain_and_task.json")
    rng = np.random.default_rng(seed)
    results = {}
    for domain in ordered_domains:
        results[domain] = {}
        for task_id, fit in fits[domain].items():
            if not isinstance(task_id, int):
                continue
            control = np.asarray(du.get_answers(task_id), dtype=float)
            fitted = du.compute_ctrl_lambda(task_id, fit["wasserstein"])
            observed = wasserstein_distance(fitted, control)
            samples = rng.choice(control, size=(repetitions, len(fitted)), replace=True)
            wins = sum(observed < wasserstein_distance(sample, control) for sample in samples)
            results[domain][task_id] = wins / repetitions
    return results


def plot_lambda_bootstrap(recompute=False):
    results = (
        estimate_lambda_bootstrap() if recompute
        else load_from_file(f"{DATA_DIR}/bootstrap_pvalues_per_domain_wasserstein.json")
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    dp.plot_domain_boxplot(
        results, title=None, logy=False, ax=ax,
        path=f"{PLOTS_DIR}bootstrap_pvalues_boxplot.png",
    )
    return fig


def plot_observed_convergence(last_update_dict=None):
    if last_update_dict is None:
        last_update_dict = load_from_file(f"{AUXILIARY_DIR}/figure08_convergence_times.json")
    fig = plt.figure(figsize=(8, 5), constrained_layout=True)

    outer = fig.add_gridspec(
        1, 3,
        width_ratios=[0.95, 0.15, 0.7],
    )

    left = outer[0, 0].subgridspec(
        3, 1,
        height_ratios=[0.15, 0.70, 0.15],
    )

    right = outer[0, 2].subgridspec(
        2, 1,
        height_ratios=[1, 1],
        hspace=0.12,
    )

    ax1 = fig.add_subplot(left[1, 0])
    ax2 = fig.add_subplot(right[0, 0], sharey=ax1)
    ax3 = fig.add_subplot(right[1, 0], sharex=ax2, sharey=ax1)

    for axis in (ax1, ax2, ax3):

        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    base=dict(
        show_tasks=1,
        show_fit=1,
        fit_on='means',
        legend_args={
            'fontsize': 8,
        },
        xx='default',
        xlabel_args={
            'fontsize': 13,
        },
        ylabel_args={
            'fontsize': 13,
        },
        mean_label_args={
            'alpha': 0.7,
            'fontsize': 9,
        },
        conf_int=1,
        fit_label=1,
        box_fit_label=False,
        fit_label_scatter=0,
    )

    ax = [ax1, ax2, ax3]
    color_sim = "#421B8F"

    res00 = all_tasks_regression(
        **{**base, 'fit_on': 'means'},
        func_x=lambda task_id: task_params_dict[task_id]['c'],
        func_y=lambda task_id: task_params_dict[task_id]['last_median_update'][1],
        xlabel=None,
        color=pal.CONSENSUS,
        return_data=True,
        ax=ax[0],
        task_args={'alpha': 0.05},
        mean_args={
            's': 40,
            'alpha': 0.7,
        },
    )

    res01 = all_tasks_regression(
        **base,
        func_y=lambda task_id: task_params_dict[task_id]['last_median_update'][1],
        func_x=lambda task_id: last_update_dict['c_domain']['lambda_wass'][task_id],
        show_r_squared=True,
        return_data=True,
        ax=ax[1],
        mean_args={
                'marker': 'h',
                'color': color_sim,
                'alpha': 0.7,
        },
        task_args={'alpha':0.0},
        annotate_domain_means=False,
        xlabel=None,
    )

    res02 = all_tasks_regression(
        **base,
        func_y=lambda task_id: task_params_dict[task_id]['last_median_update'][1], 
        func_x=lambda task_id: last_update_dict['c_domain']['lambda_zero'][task_id],
        xlabel=None,
        show_r_squared=True,
        return_data=True,
        ax=ax[2],
        mean_args={
            'marker': 'o',
            'color': color_sim,
            'alpha': 0.7,
        },
        task_args={'alpha':0.0},
        annotate_domain_means=False,
    )

    for axis in (ax1, ax2, ax3):
        axis.set_ylim(0, 80)
        axis.set_yticks(np.arange(0, 81, 20))

    ax2.set_xlim(0, 80)
    ax3.set_xlim(0, 80)

    ax1.set_xlabel(r"copying probability", fontsize=12)

    ax3.set_xlabel("Model prediction", fontsize=11)

    fig.supylabel(
        "Observed convergence time",
        fontsize=13,
    )

    ax2.set_ylabel(None)
    ax3.set_ylabel(None)

    for axis in (ax2, ax3):
        axis.plot(
            [0, 80],
            [0, 80],
            color="gray",
            linestyle="--",
            linewidth=1.2,
            alpha=0.5,
            zorder=0,
        )

    for axis, label in zip((ax1, ax2, ax3), (r"$\mathbf{(A)}$", r"$\mathbf{(B)}$                 General", "                        Simple")):
        axis.text(
            -0.13 if axis == ax1 else -0.2,
            1.04,
            label,
            transform=axis.transAxes,
            fontsize=13,
            va="bottom",
            ha="left",
        )

    ax2.tick_params(axis="x", labelbottom=False)
    ax1.legend(loc="upper right", fontsize=9, frameon=False)
    ax2.legend(loc="lower right", fontsize=9, frameon=False)
    ax3.legend(loc="lower right", fontsize=9, frameon=False)

    fig.text(
        0.61,
        0.25,
        "Observed convergence time",
        rotation="vertical",
        fontsize=13,
    )

    plt.savefig(
        f"{PLOTS_DIR}WOC/convergenceTime.png",
        dpi=300,
        bbox_inches="tight",
    )

    print(f"General model (fitted lambda) R² = {res01['fitting']['r_squared']:.4f}")
    print(f"Simple model (lambda = 0) R² = {res02['fitting']['r_squared']:.4f}")
    return fig
