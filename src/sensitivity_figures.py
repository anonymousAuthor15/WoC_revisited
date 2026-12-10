"""Copying-rate and domain-exclusion sensitivity figures."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import dataset_utils as du
import palette as pal
from config import PLOTS_DIR
from general_utils import freq, get

task_params_dict = du.TASK_PARAMS_DICT
ordered_domains = du.ORDERED_DOMAINS
c_per_domain = du.C_PER_DOMAIN
df = du.df
from regression import (
    all_tasks_regression, compute_stats_for_regression, main_result, regression_line,
)


def plot_copying_adjustments():
    def stat_frequency(task_id, stat='mode'):
        params = task_params_dict[task_id]
        control = params['ctrl_ans']
        cons = params['cons_ans']
        cons_med = params['cons_meds']
        mode = params['ctrl_mode']
        correct = params['correct']

        if stat == 'correct':
            mode = correct
        elif stat == 'equilibrium' or stat == 'final_median':
            mode = params['final_median']
        elif stat != 'mode' and stat != 'ctrl_mode':
            raise ValueError(f"Unknown stat: {stat}")

        modified_cons = [cons[i] if (i!=0 and cons[i]==mode and cons_med[i-1] == cons[i]) else -1 for i in range(len(cons))]
        assert len(cons) == len(cons_med), "Not equal lengths"
        assert freq(mode, cons) >= freq(mode, modified_cons), "Not greater freq"
        return {
            "frq_ctrl": freq(mode, control),
            "frq_cons": freq(mode, cons),
            "frq_copy": freq(mode, modified_cons)
        }

    STAGES = ['correct', 'ctrl_mode', 'final_median']

    reduce_c_pantelis = {stage: {} for stage in STAGES}

    for task_id in df["task_id"].unique():
        for i, stage in enumerate(STAGES):
            params = task_params_dict[task_id]
            try:
                if (i > 0 and params[stage] == params[STAGES[i-1]]) or (i > 1 and params[stage] == params[STAGES[i-2]]):
                    reduce_c_pantelis[stage][task_id] = reduce_c_pantelis[STAGES[i-1]][task_id]
                    continue
            except KeyError: pass  # first stage, no previous stage to compare
            freq_ctrl = stat_frequency(task_id, stage)['frq_ctrl']
            cons_ans = np.asarray(params["cons_ans"])
            cons_meds = np.asarray(params["cons_meds"])

            copied = (
                (cons_ans == np.concatenate(([None]*3, cons_meds[2:-1])))
            )
            copied_target = (cons_ans == params[stage]) & copied
            copied_rest = sum(copied & (cons_ans != params[stage]))
            n_copied_new = int((copied_target).sum())*freq_ctrl
            assert abs(sum(copied) - params['c']*(len(cons_ans) -3)) <= 1e-12, f"Task {task_id} stage {stage}: copied fraction {sum(copied)} != {params['c']*(len(cons_ans) -3)}"
            reduce_c_pantelis[stage][task_id] = (get(reduce_c_pantelis[STAGES[i-1]][task_id], params['c']) if i > 0 else params['c']) - n_copied_new/(len(cons_ans) - 3)

    base = dict(
        task_args={'alpha':0.0},
        func_y=lambda task_id: task_params_dict[task_id]['scores'][1] - task_params_dict[task_id]['scores'][0], 
        show_zero_line=1,
        return_data=0,
        annotate_domain_means=True,
        mean_args={
            'alpha':0.5, 's':15, 'marker': 'h'
        },
        fit_args={
            'lw':1.5
        },
        mean_label_args={
            'fontsize': 8
        },
        cluster=0,
        fit_on='means',
        box_fit_label=False,
        fit_label_scatter=0,
        xx=np.linspace(0.1, 0.65, 200),
    )

    labels = ["Original", "Correct-adjusted", "Mode-adjusted", "Equilibrium-adjusted"]

    f, ax = plt.subplots(1, 4, figsize=(13, 4), sharey=True, sharex=True)

    d = reduce_c_pantelis

    for i, c_dict in enumerate([c_per_domain, d['correct'], d['ctrl_mode'], d['final_median']]):
        all_tasks_regression(
            **base, 
            ax=ax[i],
            func_x=lambda task_id: task_params_dict[task_id]['c'] if i == 0 else c_dict[task_id],
            ylabel="Consensus - Control\nPercentile score difference" if i == 0 else None,
            title=f"{labels[i]}",
            color='darkblue',
            )

    ax[0].set_xlim(0.1, 0.65)

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}WOC/WOC_error_per_c_sensitivity_independent.png', dpi=300, bbox_inches="tight")
    return f


def plot_leave_one_domain_out():
    def leave_one_domain_out(base, fit_on, cluster, ax, title, n_label=5,
                             show_direction=True):
        """Refit dropping one domain at a time; plot slope vs p-value.

        Requires compute_stats_for_regression and regression_line,
        plus ordered_domains and task_params_dict.
        """
        rt = dict(fit_on=fit_on, cluster=cluster)

        rows = []
        for domain in ordered_domains:
            if domain == "spatial_reasoning":
                continue

            res = compute_stats_for_regression(
                **base,
                filter=lambda t, d=domain: task_params_dict[t]["domain"] != d,
            )
            slope, _, _, p, _ = regression_line(res, **rt)["main"]
            rows.append((ordered_domains[domain], abs(slope), p))

        labels = [r[0] for r in rows]
        slopes = np.array([r[1] for r in rows], dtype=float)
        pvals = np.array([r[2] for r in rows], dtype=float)

        res_full = compute_stats_for_regression(**base)
        s0, _, _, p0, _ = regression_line(res_full, **rt)["main"]
        s0 = abs(s0)

        ax.scatter(
            pvals, slopes, s=30,
            color=pal.OLIVE, zorder=2
        )
        ax.scatter(
            p0, s0, marker="*", s=120,
            color="purple", zorder=3,
            label="Full sample"
        )

        ax.axvline(
            0.05, color="gray", ls="--",
            lw=1.2, alpha=0.7, zorder=1
        )

        dx = (slopes - s0) / (slopes.std() or 1.0)
        dy = (pvals - p0) / (pvals.std() or 1.0)

        idx = np.argsort(np.hypot(dx, dy))[::-1][:n_label]

        texts = [
            ax.text(
                pvals[i] - (0.004 if labels[i] == 18 else 0),
                slopes[i],
                str(labels[i]),
                fontsize=8,
                fontweight="bold",
                alpha=0.8,
                clip_on=True
            )
            for i in idx
        ]

        ax.fill_between(
            [0.05, 1], -2, 2,
            color="lightgray", alpha=0.5, zorder=0
        )

        n_sig = int((pvals < 0.05).sum())

        arrow_color = "#328477"

        if show_direction:
            ax.annotate(
                "Stronger evidence",
                xy=(0.12, -0.17),
                xytext=(0.65, -0.17),
                xycoords="axes fraction",
                textcoords="axes fraction",
                arrowprops=dict(
                    arrowstyle="->",
                    color=arrow_color,
                    lw=1.5,
                    mutation_scale=12
                ),
                fontsize=9,
                color=arrow_color,
                ha="center", va="center",
                fontweight="bold",
                annotation_clip=False
            )

            ax.annotate(
                "Stronger effect",
                xy=(-0.19, 0.12),
                xytext=(-0.19, 0.75),
                xycoords="axes fraction",
                textcoords="axes fraction",
                arrowprops=dict(
                    arrowstyle="<-",
                    color=arrow_color,
                    lw=1.5,
                    mutation_scale=12
                ),
                fontsize=9,
                color=arrow_color,
                rotation=90,
                ha="center", va="center",
                fontweight="bold",
                annotation_clip=False
            )

        ax.set_xlabel("p-value of slope", fontsize=10)
        ax.set_ylabel("Absolute slope of regression line", fontsize=10)
        ax.set_title(title)

        return dict(
            labels=labels,
            slopes=slopes,
            pvals=pvals,
            full=(s0, p0)
        )

    base = dict(
        func_x=lambda t: task_params_dict[t]["c"],
        func_y=lambda t: task_params_dict[t]["scores"][1] - task_params_dict[t]["scores"][0],
    )

    fig1, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True, sharex=True)

    out_mean = leave_one_domain_out(base, "means", False, axes[0], "Domain-level")
    out_task = leave_one_domain_out(base, "all", False, axes[1], "Task-level", show_direction=0)

    axes[0].set_ylim(0, 0.8)
    axes[0].set_xlim(0, 0.12)
    axes[1].set_ylabel(None)
    axes[0].legend(loc="upper right", fontsize=9)

    fig1.tight_layout()
    plt.savefig(f'{PLOTS_DIR}WOC/leave_one_domain_out_sensitivity_analysis.png', dpi=300, bbox_inches="tight")
    return fig1

def plot_domain_and_task_fits():
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    stats = compute_stats_for_regression(
        func_x=lambda task: task_params_dict[task]["c"],
        func_y=lambda task: task_params_dict[task]["scores"][1] - task_params_dict[task]["scores"][0],
    )
    for ax, unit, fit in zip(axes, ("Domain-level", "Task-level"), ("means", "all")):
        base2 = {"fit_on": fit, "fit_label": False, "empty_negatives": False}
        if fit == "all":
            base2["annotate_domain_means"] = False
        main_result(
            ax, task_params_dict,
            base2=base2,
            color_diff=pal.COLOR_DIFF,
        )
        slope, _, _, p_value, _ = regression_line(stats, fit, False)["main"]
        ax.text(0.03, 0.97, rf"$\beta$={slope:.2f}, $p$={p_value:.3f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "0.7"})
        ax.set_title(unit)
        ax.spines[["top", "right"]].set_visible(False)
        legend = ax.get_legend()
        if legend:
            legend.remove()
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(f"{PLOTS_DIR}WOC/WOC_error_per_c_task_domain.png", dpi=300)
    return fig
