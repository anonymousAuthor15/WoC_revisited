"""Empirical percentile-score and normalized-error figures."""

import matplotlib.pyplot as plt
import numpy as np

import dataset_plots as dp
import dataset_utils as du
import palette as pal
from config import PLOTS_DIR

from regression import all_tasks_regression, main_result, main_result_MSE, start_cuttoff

task_params_dict = du.TASK_PARAMS_DICT
df = du.df


def plot_copying_and_accuracy():
    f, ax = plt.subplots(1, 1, figsize=(4.7, 4))

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    main_result(ax, task_params_dict=task_params_dict, color_diff="#1A0350")

    handles, labels = ax.get_legend_handles_labels()
    split = 2  # number of entries in the first legend

    legend1 = ax.legend(handles[:split], labels[:split], 
                        loc="upper right", fontsize=9, 
                        frameon=True, edgecolor="none",
                        markerfirst=False,
                        )
    ax.add_artist(legend1)

    ax.legend(handles[split:], labels[split:], 
              loc="lower right", fontsize=9, 
              frameon=True, edgecolor="none",
              markerfirst=False,
              )  

    ax.set_xlim(0.1,0.75)

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}WOC/WOC_error_per_c.png', dpi=300, bbox_inches="tight")
    return f


def plot_starting_accuracy():
    f, ax = plt.subplots(2, 3, figsize=(9, 5.5), sharey=True, sharex=True)
    ps = [1/3, 2/3]
    start_cuttoff(task_params_dict=task_params_dict, ps=ps,
                  common_kwargs={'func_y': lambda task: task_params_dict[task]['scores'][0], 
                                 'color': pal.CONTROL, 
                                 'fit_on' : 'means',
                                 'func_x': lambda task: task_params_dict[task]['c'],
                                 'conf_int': 0.95, 'annotate_domain_means': 0, 'box_fit_label': 0, 'fit_label': 1}, 
                  ax=ax[0],
                  condition = 0,
                  label="Control")
    start_cuttoff(task_params_dict=task_params_dict, ps=ps,
                  common_kwargs={'func_y': lambda task: task_params_dict[task]['scores'][1], 
                                 'color': pal.CONSENSUS, 
                                 'func_x': lambda task: task_params_dict[task]['c'],
                                 'fit_on' : 'means',
                                 'conf_int': 0.95, 'annotate_domain_means': 0, 'box_fit_label': 0, 'fit_label': 1}, 
                  ax=ax[1],
                  condition = 1,
                  label="Social influence")

    for axis in ax[1]:
        axis.set_title(None)

    ax[0][0].set_xlim(0.1, 0.7)

    f.supylabel('percentile score', fontsize=16)
    f.supxlabel('copying parameter', fontsize=16)

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}WOC/initial_accuracy_0.33.png', dpi=300)

    print(f"Tasks per bin in the control")
    print("[0, 0.33]:", sum(1 for t in task_params_dict if task_params_dict[t]['starting_accuracy'][0] <= ps[0]))
    print("(0.33, 0.67]:", sum(1 for t in task_params_dict if ps[0] < task_params_dict[t]['starting_accuracy'][0] <= ps[1]))
    print("(0.67, 1]:", sum(1 for t in task_params_dict if task_params_dict[t]['starting_accuracy'][0] > ps[1]), "\n")

    print(f"Tasks per bin in the social influence condition")
    print("[0, 0.33]:", sum(1 for t in task_params_dict if task_params_dict[t]['starting_accuracy'][1] <= ps[0]))
    print("(0.33, 0.67]:", sum(1 for t in task_params_dict if ps[0] < task_params_dict[t]['starting_accuracy'][1] <= ps[1]))
    print("(0.67, 1]:", sum(1 for t in task_params_dict if task_params_dict[t]['starting_accuracy'][1] > ps[1]))
    return f


def plot_replication_scores():
    f, ax = plt.subplots(1, 1, figsize=(5, 4))
    positions=[0, 1, 1.5, 2.5, 3]

    box_results = dp.plot_avg_score_boxplot_with_points_and_ci(
        alpha=0.95,
        only_consensus=1,
        title="Consensus - Control Percentile Scores",
        scores_types=["scores", "accurate_start", "inaccurate_start", "low_copying", "high_copying"],
        colors=["#E294C4", "#6374A2", "#6374A2", "#986DA8", "#986DA8"],
        save_path=None,
        ax=ax,
        point_alpha=0.15,
        positions=positions
    )

    line_height = 0.7
    vertical_line_height = 0.05
    args = dict(color='black', linestyle='-', linewidth=1.2, alpha=1)

    ax.hlines(line_height, positions[1], positions[2], **args)
    ax.hlines(line_height, positions[3], positions[4], **args)

    ax.vlines(positions[1], line_height - vertical_line_height, line_height, **args)
    ax.vlines(positions[2], line_height - vertical_line_height, line_height, **args)
    ax.vlines(positions[3], line_height - vertical_line_height, line_height, **args)
    ax.vlines(positions[4], line_height - vertical_line_height, line_height, **args)

    ax.text(positions[1] + (positions[2] - positions[1]) / 2, line_height + 0.02, "★★★★", fontsize=10, ha='center', va='bottom')
    ax.text(positions[3] + (positions[4] - positions[3]) / 2, line_height + 0.02, "★★★★", fontsize=10, ha='center', va='bottom')
    ax.text(positions[0], line_height + 0.01, "★★", fontsize=10, ha='center', va='bottom')

    ax.set_ylabel("Percentile score", fontsize=12)
    ax.set_ylim(-0.9, 0.9)
    ax.set_yticks(np.arange(-0.8, 0.81, 0.4))
    ax.legend(loc='lower right', fontsize=6)

    plt.savefig(f'{PLOTS_DIR}WOC/simpleWOC_boxplot_ci.png', dpi=300, bbox_inches="tight")
    return f


def plot_skewness():
    def skewness_plot_condition(ax=None, title=None,
                                color='navy', color_diff='darkred',
                                func_y1=lambda task_id: task_params_dict[task_id]['scores'][0],
                                func_y2=lambda task_id: task_params_dict[task_id]['scores_avg'][0],
                                base=dict(), ret_base=False):

        my_base = dict(func_x=lambda task: abs(task_params_dict[task]['skewness']),
                        show_means=False, 
                        annotate_domain_means=False, 
                        task_args=dict(color='gray', s=8, alpha=0.2),
                        grid_args=dict(alpha=0),
                        fit_on="all",
                        conf_int=1,
                        show_fit=1,
                        xx='default',
                        box_fit_label=0,
                        legend_args=dict(fontsize=8, loc='lower left'),
                        fit_label_scatter=0,
                        fit_args=dict(linewidth=3)
                        )
        my_base.update(base)

        if ret_base: 
            return my_base

        if ax is None:
                f, ax = plt.subplots(2, 1, figsize=(4, 6), sharex=True)

        all_tasks_regression(**my_base,
                           func_y=func_y2, title=title,
                            ax=ax[0] if len(ax) == 2 else ax[1], color=color)
    
        all_tasks_regression(**my_base,
                           func_y=lambda x: func_y2(x) - func_y1(x),
                            ax=ax[1] if len(ax) == 2 else ax[2], color=color_diff, show_zero_line=1,)

    f, ax = plt.subplots(2, 4, figsize=(11, 5), sharex=True, sharey='row')

    size = 8
    fontsize=13

    my_base = skewness_plot_condition(ret_base=True)
    all_tasks_regression(**my_base, title="Control median",
                        func_y=lambda task_id: task_params_dict[task_id]['scores'][0],
                        ax=ax[0,0], color=pal.CONTROL)

    skewness_plot_condition(ax=ax[:,1], color=pal.CONTROL_MEAN,
                            base=dict(xlabel=None),
                            title="Control mean"
                            )

    skewness_plot_condition(ax=ax[:,2], color=pal.CONTROL_GMEAN,
                            func_y2=lambda task_id: task_params_dict[task_id]['scores_gmean'][0],
                            base=dict(xlabel=None),
                            title="Control geometric mean"
                            )

    skewness_plot_condition(ax=ax[:,3], color=pal.CONSENSUS,
                            func_y2=lambda task_id: task_params_dict[task_id]['scores'][1],
                            base=dict(xlabel=None),
                            title="Social influence"
                            )

    plt.tight_layout()
    ax[0,0].set_ylabel('percentile score', fontsize=fontsize)
    ax[0,0].set_xlabel('absolute skewness', fontsize=fontsize)
    ax[1,2].set_xlabel('absolute skewness', fontsize=fontsize)

    ax[1,1].set_ylabel('difference', fontsize=fontsize)

    ax[0,0].set_xlim(-1, 12)
    ax[0,0].set_ylim(-0.2, 1.2)

    ax[1,0].remove()

    f.savefig(f"{PLOTS_DIR}WOC/skewness_vs_scores_2x4.png", dpi=300, bbox_inches='tight')
    return f


def plot_normalized_errors():
    def my_func_y(id, task_id):
            foo = lambda task_id: np.array(task_params_dict[task_id]['absolute_error'])/task_params_dict[task_id]['std_dev']
            if id < 2:
                return foo(task_id)[id]
            return np.array([foo(task_id)[0], foo(task_id)[1]])

    f, ax = plt.subplots(2, 2, figsize=(8, 8), sharey=True, sharex=True)

    color_diff= "#0C0053"
    for col in range(2):
        main_result_MSE(ax[0][col], 
                        task_params_dict=task_params_dict,
                        base2 = {'fit_on': 'all' if col == 1 else 'means', 
                                'title': 'Task-level' if col == 1 else 'Domain-level', 
                                'ylabel': 'Mean Absolute Error' if col == 0 else None,
                                'xlabel': None,
                                'annotate_domain_means': 0, 'show_tasks': 0}, 
                        func_y=my_func_y, color_diff=color_diff)
        main_result_MSE(ax[1][col], 
                        task_params_dict=task_params_dict,
                        base2 = {'fit_on': 'all' if col == 1 else 'means', 'label': None,
                                'annotate_domain_means': 0,                                    
                                'ylabel': 'Root Mean Squared Error' if col == 0 else None,
                                'mae':0, 'show_tasks': 0}, 
                        func_y=my_func_y, color_diff=color_diff)

    ax[0][0].legend().remove()
    ax[0][1].legend(fontsize=10)
    ax[1][0].set_ylim(-.5, 2.5)

    # remove subplot [1,1]
    ax[1][1].remove()

    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}WOC/error_metrics_vs_mu_c.png', dpi=300)
    return f

def plot_aggregator_comparison(comparison):
    score_key, index, label, color, filename = {
        "mean": ("scores_avg", 0, "Control mean", pal.CONTROL_MEAN, "control_median_vs_mean.png"),
        "geometric_mean": ("scores_gmean", 0, "Control geometric mean", pal.CONTROL_GMEAN,
                           "control_median_vs_gmean.png"),
        "social_influence": ("scores", 1, "Social influence", pal.CONSENSUS,
                             "control_median_vs_consensus.png"),
    }[comparison]

    def scores(domain, key, arm):
        ids = df.loc[df["domain_name"] == domain, "task_id"].unique()
        return [task_params_dict[task][key][arm] for task in ids]

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    dp.condition_differences_full(
        lambda domain: scores(domain, "scores", 0),
        lambda domain: scores(domain, score_key, index),
        ax=axes, color1=pal.CONTROL, color2=color, label2=label,
    )
    fig.savefig(f"{PLOTS_DIR}WOC/{filename}", dpi=300)
    return fig
