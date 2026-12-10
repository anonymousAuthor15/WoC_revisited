import numpy as np
import pandas as pd

import matplotlib.pyplot as plt


import os
from pathlib import Path

from general_utils import *
import palette as pal
from config import *
from dataset_utils import get_answers, get_correct_answer, TASK_PARAMS_DICT, C_PER_DOMAIN, df, ORDERED_DOMAINS

# ==================================================================
conditions = {0: "Control", 1: "Consensus", 2: "Most recent", 3: "Most confident"}
conditions_idx = {key: i for i, key in conditions.items()}
colors = {
    ("control", "mean"): pal.CONTROL_MEAN,
    ("control", "median"): pal.CONTROL,
    ("consensus", "mean"): pal.CONSENSUS_MEAN,
    ("consensus", "median"): pal.CONSENSUS,
    ("consensus_fix", "median"): pal.CONSENSUS_FIX # "#314AC7"
}

markers = {
    ("control", "mean"): "o",
    ("control", "median"): "*",
    ("consensus", "mean"): "s",
    ("consensus", "median"): "D",
    ("consensus_fix", "median"): "^"
}
# =================================================================

def plot_mse_curves(domain, 
                    Ns=[50, 150, 250, 500, 750, 1000, 1250, 1500, 1750, 2000], 
                    mask=[True, True, True, True, True, True, True, True, True, True],
                    conditions=["control", "consensus", "consensus_fix"],
                    statistics=["mean", "median"],
                    title1='default',
                    title2=None,
                    title3=None,
                    variance_percentage=None,
                    ax=None,
                    save=False,
                    results_dir="data/evaluation_results"):
    if ax is None:
        fig, ax = plt.subplots(3, 1, figsize=(7, 15), sharex=True)
    else:
        fig = ax[0].get_figure()

    for condition in conditions:
        for statistic in statistics:
            if statistic == "mean" and condition == "consensus_fix":
                continue  # skip this combination, as it is not relevant
            bias2_means = []
            variance_means = []
            mse_means = []
            Ns_final = []
            
            for N in Ns:
                # load from pickle if exists
                pickle_path = Path(results_dir) / domain / f"mse_split_N{N}.pkl"
                if os.path.exists(pickle_path):
                    df_main = pd.read_pickle(pickle_path)
                else:
                    print(f"Pickle not found for {domain} N={N}, skipping...")
                    continue

                Ns_final.append(N)
                # df_main = df_help.groupby(['condition', 'statistic'], as_index=False).mean(numeric_only=True)


                # compute avg bias^2 and variance across conditions/statistics
        
                row = df_main[(df_main['condition'] == condition) & (df_main['statistic'] == statistic)]
                if not row.empty:
                    bias2_means.append(row['bias2'].values[0])
                    variance_means.append(row['variance'].values[0])
                    mse_means.append(row['mse'].values[0])
                else:
                    bias2_means.append(np.nan)
                    variance_means.append(np.nan)
                    mse_means.append(np.nan)

            lbl = f"{condition.replace('consensus_fix', 'corrected').replace('consensus', 'historical')}-{statistic}",
            
            ax[0].plot(Ns_final, bias2_means, 
                        # marker=markers[condition, statistic],
                        label=lbl, 
                        color=colors[condition, statistic],
                        alpha=0.8)
            ax[0].scatter(np.array(Ns_final)[mask], np.array(bias2_means)[mask],
                        marker=markers[condition, statistic],
                        color=colors[condition, statistic],
                        alpha=0.8)
            ax[1].plot(Ns_final, variance_means,
                        # marker=markers[condition, statistic],
                        label=lbl, 
                        color=colors[condition, statistic],
                        alpha=0.8)
            ax[1].scatter(np.array(Ns_final)[mask], np.array(variance_means)[mask],
                        marker=markers[condition, statistic],
                        color=colors[condition, statistic],
                        alpha=0.8)
            ax[2].plot(Ns_final, mse_means,
                        # marker=markers[condition, statistic],
                        label=lbl, 
                        color=colors[condition, statistic],
                        alpha=0.8)
            ax[2].scatter(np.array(Ns_final)[mask], np.array(mse_means)[mask],
                        marker=markers[condition, statistic],
                        color=colors[condition, statistic],
                        alpha=0.8)
            
    # ax[0].plot(Ns_final, bias2_means, label=domain, color=color)
    # ax[1].plot(Ns_final, variance_means, label=domain, color=color)

    ax[0].set_ylabel("Average Bias²")
    ax[0].set_title(f"Average Bias² vs N for {domain}" if title1 == 'default' else title1)

    ax[1].set_ylabel("Average Variance")
    ax[1].set_title(f"Average Variance vs N for {domain}" if title2 == 'default' else title2)

    ax[2].set_ylabel("Average MSE")
    ax[2].set_title(f"Average MSE vs N for {domain}" if title3 == 'default' else title3)

    for i in range(3):
        if variance_percentage is not None:
            variance_share = variance_percentage.get(domain, 0)
            caption = f"c={C_PER_DOMAIN[domain]:.2f}, VE={variance_share:5.2f}%"
            y = .1 if i == 2 and domain == "prediction_business" else .92
            ax[i].text(
                .45, y, caption, transform=ax[i].transAxes, fontsize=9,
                verticalalignment="center",
                bbox=dict(facecolor="white", alpha=.5, edgecolor="grey"),
            )
        ax[i].legend()
        ax[i].grid(axis='y', alpha=0.3)
        ax[i].set_xlabel("N")

    if save:
        plt.savefig(f"plots/simulations/mse_curves.png", bbox_inches='tight', dpi=300)
    # plt.show()


# 5x4
def plot_mse_over_N_all_statistics(domains=ORDERED_DOMAINS, 
                                   Ns=[50, 150, 250, 500, 750, 1000, 1250, 1500, 1750, 2000],
                                   mask=[True, True, True, True, True, True, True, True, True, True], 
                                   saveto=None, variance_percentage=None,
                                   results_dir="data/evaluation_results", x_ticks=None):
    cols = min(4, len(domains))
    rows = (len(domains) + cols - 1) // cols
    fig1, ax1 = plt.subplots(rows, cols, squeeze=False,
                             figsize=(3 * cols, 3 * rows),
                             sharex=True, sharey=True)

    fig2, ax2 = plt.subplots(rows, cols, squeeze=False,
                             figsize=(3 * cols, 3 * rows),
                             sharey='row', sharex=True)

    fig3, ax3 = plt.subplots(rows, cols, squeeze=False,
                             figsize=(3 * cols, 3 * rows),
                            sharey='row', sharex=True)

    for i, domain in enumerate(domains):
        # title = f'{domain}\nc={c_per_domain[domain]:.2f} VE={variance_percentage.get(domain, 0):.2f}%'
        title=domain.replace('_', ' ')
        plot_mse_curves(
            domain=domain,
            title1=title,
            title2=title,
            title3=title,
            Ns=Ns,
            mask=mask,
            # ax=ax[:, i],
            variance_percentage=variance_percentage,
            ax=[ax1[i//4, i%4], ax2[i//4, i%4], ax3[i//4, i%4]],
            save=False,
            results_dir=results_dir)
        ax1[i//4, i%4].set_xscale('log')
        ax2[i//4, i%4].set_xscale('log')
        ax3[i//4, i%4].set_xscale('log')
        
        ax1[i//4, i%4].set_ylabel(None)
        ax2[i//4, i%4].set_ylabel(None)
        ax3[i//4, i%4].set_ylabel(None)

        if i != cols - 1:
            ax1[i//4, i%4].legend_.remove()
            ax2[i//4, i%4].legend_.remove()
            ax3[i//4, i%4].legend_.remove()
        
        if i + cols < len(domains):
            ax1[i//4, i%4].set_xlabel(None)
            ax2[i//4, i%4].set_xlabel(None)
            ax3[i//4, i%4].set_xlabel(None)

    for axes in (ax1, ax2, ax3):
        for ax in axes.flat[len(domains):]:
            ax.set_visible(False)
        if x_ticks is not None:
            ticks = sorted({n for n in x_ticks if min(Ns) <= n <= max(Ns)})
            axes[0, 0].set_xticks(ticks, labels=[f"{n:,}" for n in ticks])
            axes[0, 0].set_xlim(min(Ns) / 1.15, max(Ns) * 1.15)
            for ax in axes.flat:
                ax.tick_params(axis="x", labelsize=8)
                labels = ax.get_xticklabels()
                if len(labels) >= 2 and ticks[-1] <= 2 * ticks[-2]:
                    labels[-2].set_horizontalalignment("right")

    if x_ticks is not None:
        for fig, label in ((fig1, "Average squared bias"), (fig2, "Average variance"),
                           (fig3, "Average MSE")):
            fig.supylabel(label, x=.005)

    # fig2.suptitle("Average Variance vs N for all domains")

    # fig1.suptitle("Average Bias² vs N for all domains", y=0.99)
    # fig2.suptitle("Average Variance vs N for all domains", y=0.99)
    # fig3.suptitle("Average MSE vs N for all domains", y=0.99)

    # plt.tight_layout()
    fig1.tight_layout()
    fig2.tight_layout()
    fig3.tight_layout()

    for fig in [fig1, fig2, fig3]:
        fig.subplots_adjust(wspace=.14 if x_ticks is not None else .07, hspace=.15)

    if saveto:
        os.makedirs(os.path.dirname(saveto), exist_ok=True)
        fig1.savefig(f"{saveto}_bias.png", bbox_inches='tight', dpi=300)
        fig2.savefig(f"{saveto}_variance.png", bbox_inches='tight', dpi=300)
        fig3.savefig(f"{saveto}_mse.png", bbox_inches='tight', dpi=300)
    else:
        plt.show()

