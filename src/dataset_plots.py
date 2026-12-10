"""Plots of empirical scores and task or domain dynamics."""
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.patches import Patch
import seaborn as sns
from scipy.stats import linregress, norm

from config import PLOTS_DIR
from dataset_utils import C_PER_DOMAIN, ORDERED_DOMAINS, TASK_PARAMS_DICT, conditions, df, get_answers, get_prompt
from general_utils import *
import palette as pal

# ---- PLOTTING FUNCTIONS ----
def plot_answers_over_time(task_id, conds=conditions.keys(), df=df,
                           ans=True, avg=True, median=True,
                           ax=None):
    """
    Function to plot the evolution of answers over time for a given task and conditions.
    
    :param task_id: id of the task to plot
    :param conds: list of condition indices to include in the plot (default: [0,1,2,3] -> all conditions)
    :param df: DataFrame containing the data to plot (default: global df)
    :param ans: Whether to plot individual answers (default: True)
    :param avg: Whether to plot the average answer over time (default: True)
    :param median: Whether to plot the median answer over time (default: True)
    :param ax: Matplotlib axis to plot on (optional)
    """

    task_data = df[(df['task_id'] == task_id) & (df["experimental_condition"].isin([conditions[i] for i in conds]))].copy()

    # Compute mean and median over time for each condition
    task_data['avg'] = task_data['answer'].expanding().mean()
    task_data['median'] = task_data['answer'].expanding().median()

    if ax is None:
        f, ax = plt.subplots(figsize=(8, 4))

    # plot correct answer line
    correct_answer = task_data['correct_answer'].iloc[0]
    ax.axhline(y=correct_answer, color='red', linestyle='--', alpha=0.7)

    if ans:
        sns.lineplot(data=task_data, x='start_time_index', y='answer', 
                    hue='experimental_condition', palette=pal.EXPERIMENT,
                    marker='o', markersize=4, alpha=0.7, ax=ax)
    if avg:
        sns.lineplot(data=task_data, x='start_time_index', y='avg', 
                     hue='experimental_condition', palette=pal.EXPERIMENT,
                     linestyle='--', legend=False, ax=ax)
    if median:
        sns.lineplot(data=task_data, x='start_time_index', y='median', 
                     hue='experimental_condition', palette=pal.EXPERIMENT,
                     linestyle=':', legend=False, ax=ax)
        
    ax.set_title(task_data['prompt'].iloc[0])
    ax.set_xlabel('Start Time')
    ax.set_ylabel('Answer')
    ax.legend(title='Condition')
    ax.grid(True)
    # plt.show()

def influence_curve_task(task_id, task_params_dict=TASK_PARAMS_DICT, saveto=None):
    """
    Function to plot the influence curve for a given task.
    
    :param task_id: id of the task to plot
    :param saveto: file path to save the plot (optional, if None will show the plot instead)
    """
    params = task_params_dict[task_id]
    consensus_ans = sorted(params['cons_ans'])
    control_ans = sorted(params['ctrl_ans'])
    
    _, f = influence_curve_new(
        params['L'], params['U'],
        (params['conf_minus'], params['conf_plus']),
        eq=params['final_median'],
        x_range=(control_ans[5], control_ans[-5]),
        correct=params['correct'],
        correct_perc=params['correct_perc'],
        medians=get_answers(task_id, 'Consensus', 'median'),
        title=f"[{task_id}] {params['prompt']} {params['c']:.2f}",
        control_medians=(consensus_ans[5], consensus_ans[-5]), 
        median=params['median'],
    )

    if saveto:
        plt.savefig(saveto, dpi=300)
    else:
        plt.show()
    plt.close()

def influence_curve_domain(dom):
    os.makedirs(f"./plots/{dom}", exist_ok=True)
    for task_id in df[df['domain_name'] == dom]['task_id'].unique():
        # print(f"Task ID: {task_id} - Domain: {get_domain_name(task_id)}")
        influence_curve_task(task_id, saveto=f"./plots/{dom}/sic_{task_id}.")


# ----------- WoC PLOTTING FUNCTIONS -----------

def chosen_stats(params, score_type, c_per_domain=C_PER_DOMAIN, task_params_dict=TASK_PARAMS_DICT):
    """
    Determine if a task should be included in the analysis based on its parameters and the specified score type.
    """
    median_domain_c = np.median([c_per_domain[dom] for dom in df['domain_name'].unique()])
    median_task_c = np.median([params['c'] for params in task_params_dict.values()])
    if "inaccurate" in score_type and params['starting_accuracy'][1] >= 0.5:
        return False
    if "accurate" in score_type and "in" not in score_type and params['starting_accuracy'][1] < 0.5:
        return False
    if "high_copying_domains" in score_type and c_per_domain[params['domain']] <= median_domain_c:
        return False
    if "low_copying_domains" in score_type and c_per_domain[params['domain']] > median_domain_c:
        return False
    if "high" in score_type and "domains" not in score_type and params['c'] < median_task_c:
        return False
    if "low" in score_type and "domains" not in score_type and params['c'] >= median_task_c:
        return False
    if "participants" in score_type:
        number = int(score_type.split("_")[0])
        if len(params['cons_ans']) < number:
            return False
    # if "med" in score_type and "domains" not in score_type and (params['c'] < 0.2 or params['c'] > 0.25):
    #     return False
    return True

def plot_avg_score_boxplot_with_points_and_ci(
    alpha=0.95,
    only_consensus=False,
    title=None,
    save_path="plots/WOC/simpleWOC_boxplot_points_ci.png",
    jitter=0.045,
    point_alpha=0.65,
    point_size=18,
    seed=0,
    scores_types = ["scores", "accurate_start_(high)", "accurate_start_(low)", "inaccurate_start_(high)", "inaccurate_start_(low)"],
    colors = [colormaps["Set2"](i) for i in range(10)],
    func=[lambda p: p['scores']],
    ax=None, positions=None,
    task_params_dict=TASK_PARAMS_DICT,
    c_per_domain=C_PER_DOMAIN,
):
    """
    Same data as plot_avg_score_with_ci, shown as:
        - box plots
        - all underlying points
        - mean ± 95% CI

    Values are condition score - control score, multiplied by 100.
    Colors match the previous plot: one Set2 color per score_type.
    """

    assert len(func) == 1 or len(func) >= len(scores_types), "func must be a single function or a list of functions of length >= length of scores_types\nlen(func) = {}, len(scores_types) = {}".format(len(func), len(scores_types))

    if ax is None:
        fig, ax = plt.subplots(figsize=(len(scores_types)*0.8, 3) if only_consensus else (8, 4))

    labels_full = {
        "scores": "Question-level",
        "domain_level_score": "Domain-level",
        "scores_avg": "Question-level (avg)",
    }

    labels = {
        "scores": "all tasks", # "per\nquestion",
        "domain_level_score": "per\ndomain",
        "scores_avg": "Question-level (avg)",
    }

    box_data = []
    box_labels = []
    box_colors = []
    rng = np.random.default_rng(seed)

    for i, score_type in enumerate(scores_types):
        score_list = []

        if "domains" in score_type:
            for dom in df["domain_name"].unique():
                tasks = df[df["domain_name"] == dom]["task_id"].unique()
                flag = 0

                scores = np.zeros(4)
                for task in tasks:
                    params = task_params_dict[task]
                    if not chosen_stats(params, score_type, c_per_domain, task_params_dict):
                        flag=1
                        break
                    scores += np.array(func[0](params) if len(func) == 1 else func[i](params), dtype=float)
                
                if flag==1:
                    continue
                scores = scores / len(tasks)
                scores = scores[1:(2 if only_consensus else 4)] - scores[0]
                score_list.append(scores)

        elif "domain" in score_type:
            for dom in df["domain_name"].unique():
                task = df[df["domain_name"] == dom]["task_id"].unique()[0]
                params = task_params_dict[task]

                try:
                    scores = np.array(params[score_type], dtype=float)
                except:
                    scores = np.array(
                        [params[score_type][cond] for cond in conditions.values()],
                        dtype=float
                    )

                scores = scores[1:(2 if only_consensus else 4)] - scores[0]
                score_list.append(scores)

        else:
            for task_id, params in task_params_dict.items():
                if not chosen_stats(params, score_type, c_per_domain, task_params_dict):
                    continue

                scores = np.array(func[0](params) if len(func) == 1 else func[i](params), dtype=float)
                scores = scores[1:(2 if only_consensus else 4)] - scores[0]
                score_list.append(scores)


        score = np.vstack(score_list)

        if only_consensus:
            box_data.append(score[:, 0])
            box_labels.append(labels[score_type] if score_type in labels else score_type.replace("_", " "))
            box_colors.append(colors[i])
        else:
            for j, cond in enumerate(list(conditions.values())[1:4]):
                box_data.append(score[:, j])
                box_labels.append(f"{labels_full[score_type]}\n{cond}")
                box_colors.append(colors[i])

    if positions is None:
        positions = np.arange(1, len(box_data) + 1)

    bp = ax.boxplot(
        box_data,
        positions=positions,
        tick_labels=box_labels,
        showmeans=False,
        patch_artist=True,
        showfliers=False,
        widths=0.3,
    )

    # Color boxes using the same Set2 color per score type
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
        patch.set_edgecolor(color)

    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.3)
        median.set_visible(False)

    for whisker in bp["whiskers"]:
        whisker.set_color("gray")
        whisker.set_visible(False)

    for cap in bp["caps"]:
        cap.set_color("gray")
        cap.set_visible(False)

    # z critical value for alpha confidence interval
    delta = 1 - alpha
    z_crit = norm.ppf(1 - delta / 2)

    means = []
    conf_lows = []
    conf_highs = []

    # Overlay every point + mean ± CI
    for x, vals, color in zip(positions, box_data, box_colors):
        vals = np.asarray(vals, dtype=float)
        vals = vals[~np.isnan(vals)]

        # all points
        x_jittered = x + rng.uniform(-jitter, jitter, size=len(vals))
        ax.scatter(
            x_jittered,
            vals,
            s=point_size,
            color=color, # color 
            facecolor=None,
            alpha=point_alpha,
            edgecolors="#A4B5C7",
            zorder=3
        )

        # mean and 95% CI
        n = len(vals)
        mean = np.mean(vals)
        se = np.std(vals, ddof=1) / np.sqrt(n) if n > 1 else 0
        ci = z_crit * se

        means.append(mean)
        conf_lows.append(mean - ci)
        conf_highs.append(mean + ci)

        ax.errorbar(
            x,
            mean,
            yerr=[[ci], [ci]],
            fmt="o",
            color="black",
            capsize=3,
            markersize=5,
            markerfacecolor="white",
            markeredgecolor="black",
            linewidth=1.1,
            zorder=4,
            label=f"{int(alpha * 100)}% CI" if x == positions[0] else None
        )

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Relative Score (%)")
    # ax.set_title(title or f'{"Consensus " if only_consensus else ""}Percentile Scores: Box Plot')
    ax.legend(loc='upper right', fontsize=7)

    ax.set_xticks(positions, box_labels, rotation=45, ha="right")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()

    return {
        "box_data": box_data,
        "box_labels": box_labels,
        "box_colors": box_colors,
        "means": means,
        "conf_low": conf_lows,
        "conf_high": conf_highs,
        "z_crit": z_crit,
        "alpha": alpha
    }

# lambda fitting utilities

# Task SIC with trajectory
def plot_sic_with_traj(task, task_params_dict=TASK_PARAMS_DICT,
                       vertical=True, saveto=None, ax=None, 
                       title=None, offset=0, bounds=None,
                       plot_conf_int=0):
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4.5))

    params = task_params_dict[task]
    # L, U = params['L'], params['U']
    k_dom = min(1, C_PER_DOMAIN[params['domain']] / (1 - C_PER_DOMAIN[params['domain']] + 1e-5))
    L, U, c1, c2 = find_ms(params['ctrl_ans'], min(1, k_dom), confidence=0.9)
    ctrl_ans = sorted(params['ctrl_ans'])
    color_dom = "#BAA6EFFF"
    # color_dom = pal.PREDICTION
    old_color = "#88C5AEFF"

    if plot_conf_int:
        L_conf = L - c1[0]
        U_conf = U + c2[1]
        ax.fill_between(ctrl_ans, L_conf, U_conf, color="#C7B5C7", alpha=0.1)

    if bounds is None: 
        bounds = (ctrl_ans[offset], ctrl_ans[-1-offset])

    # plot_influence_curve(params['L'], params['U'], ax=ax, color="#88C5AEFF", 
    #                      xs=np.linspace(ctrl_ans[0], ctrl_ans[-1], 100), show_identity=2)

    ax.plot([bounds[0], bounds[1]], [bounds[0], bounds[1]], '--', color='lightgray', linewidth=1, alpha=0.5)

    ax.hlines(L, bounds[0], L, color=color_dom, linewidth=3, alpha=0.8)
    ax.hlines(U, U, bounds[1], color=color_dom, linewidth=3, alpha=0.8)
    ax.plot([L, U], [L, U], color=color_dom, linewidth=3, alpha=0.8)
        
    ax.plot(U, U, 'v', color=color_dom, label=f'U = {U:.2f}', markersize=6)
    ax.plot(L, L, '^', color=color_dom, label=f'L = {L:.2f}', markersize=6)

    max_T = np.round(max(len(params['ctrl_ans']), len(params['cons_ans'])), -1)
    max_ctrl = len(params['ctrl_ans'])/max_T*(bounds[1] - bounds[0]) + bounds[0]
    max_cons = len(params['cons_ans'])/max_T*(bounds[1] - bounds[0]) + bounds[0]
    timesteps1 = np.linspace(bounds[0], max_ctrl, len(params['ctrl_ans']))
    timesteps2 = np.linspace(bounds[0], max_cons, len(params['cons_ans']))

    # timesteps1 = np.linspace(bounds[0], bounds[1], len(params['ctrl_ans']))
    # timesteps2 = np.linspace(bounds[0], bounds[1], len(params['cons_meds']))
    
    if vertical:
        ax.plot(params['ctrl_meds'], timesteps1[::-1], color="black", label="Control", alpha=0.6)
        ax.plot(params['cons_meds'], timesteps2[::-1], color="hotpink", label="Social influence", alpha=0.6)
        ax.plot(params['median'], bounds[0], 's', color='purple', alpha=0.6)
        ax.plot(params['final_median'], bounds[0], 'D', color='hotpink', alpha=0.6)
        ax.plot(params['correct'], bounds[0], '*', color='black', alpha=0.6,
                label=f'Correct = {params["correct"]:.2f}', markersize=8)
    else:
        # shade area between y=L and y=U
        ax.fill_between(ctrl_ans, L, U, color=color_dom, alpha=0.25)
        ax.plot(timesteps1, params['ctrl_meds'], color=pal.CONTROL, linewidth=1.5,
                label="Control", alpha=0.8)
        ax.plot(timesteps2, params['cons_meds'], color=pal.CONSENSUS, linewidth=1.5,
                label="Social influence", alpha=1)

        # ax.plot(ctrl_ans[-1], params['median'], 's', color='purple', alpha=0.8)
        # ax.plot(ctrl_ans[-1], params['final_median'], 'D', color='hotpink', alpha=0.8)
        # ax.plot(ctrl_ans[-1], params['correct'], '*', color='black', alpha=0.8,
        #         label=f'Correct = {params["correct"]:.2f}', markersize=8)



    ax.plot(np.linspace(bounds[0], bounds[1], 5) , [params['correct'] for _ in range(5)], color='black', 
            alpha=0.2, linestyle='--', marker='*', label=f'Correct = {params["correct"]:.2f}')

    ax.legend(loc='lower right', fontsize=9)

    ax.set_ylim(bounds[0], bounds[1])
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_title(title if title else f'[{task}] {params["prompt"]} [{params["c"]:.2f}]', fontsize=14)

    ax.set_ylabel("Answer value", fontsize=12)
    ax.set_xlabel("Observed answer", fontsize=12)

     # use a second xaxis on top to show the actual answer values corresponding to the timesteps
    secax = ax.secondary_xaxis('top')
    secax.set_xlim(ax.get_xlim())
    secax.set_xticks(np.linspace(bounds[0], bounds[1], 5))
    secax.set_xticklabels([f"{i*max_T/4:.0f}" for i in range(5)], rotation=45, fontsize=8)
    # secax.set_xlabel("Timesteps", fontsize=8)

    # xticklabels = range(0, len(ctrl_ans), 25)
    # xticks = [bounds[0] + (bounds[1]-bounds[0]) * (i-1)/(len(ctrl_ans)-1) for i in xticklabels]
    # ax.set_xticks(xticks)
    # ax.set_xticklabels(xticklabels)

   
    # yticks = ax.get_yticks()
    # yticklabels = ax.get_yticklabels()
    # ax.set_yticks(list(yticks) + [params['correct']])
    # ax.set_yticklabels(yticklabels + ['★'])
    # print(len(ctrl_ans), len(params['ctrl_meds']), len(params['cons_meds']))
    
    plt.tight_layout()
    if saveto:
        plt.savefig(saveto, dpi=300, bbox_inches="tight")
        # plt.close()


def get_short_prompt(task_id):
    """
    Function to extract a short prompt from the full prompt for a given task for the 'calories' domain
    
    :param task_id: id of the task
    """
    prompt = get_prompt(task_id)
    # prompt = re.split(r'[" contain]"["does" ]', prompt)[1]
    # split by 'contain' or 'does'
    prompt = re.split(r' contain|does ', prompt)[1]
    prompt = prompt.split('(')[0] + prompt.split(') ')[1] if ')' in prompt else prompt
    return prompt

# domain SIC with trajectories
def multi_task_plot_norm_horizontal(
    dom,
    N=20,
    cutoff=5,
    normalization="perc",
    conf=None,
    plot=False,
    task_params_dict=TASK_PARAMS_DICT,
    c_per_domain=C_PER_DOMAIN,
    saveto=None,
):
    """
    Plot (normalized) trajectories and predictions for multiple tasks in a domain (horizontal layout).

    - Tasks are on the x-axis; (normalized) answer values on the y-axis.
    - Shows control/consensus median trajectories, final median, correct answer,
      and the theory-predicted interval per task.

    Parameters
    ----------
    dom : str
        Domain name.
    N : int
        Max number of tasks to plot.
    cutoff : int
        Passed to normalization helper.
    normalization : {"perc","linear",...}
        Normalization mode.
    plot : bool
        If True, show the plot; otherwise save to disk.
    """
    task_ids = df[df["domain_name"] == dom]["task_id"].unique()

    fig, ax = plt.subplots(figsize=(min(len(task_ids), N) * 0.6, 5))

    # Domain-level predicted band (in percentile space)
    k_domain = c_per_domain[dom] / (1 - c_per_domain[dom] + 1e-6)
    dom_lower, dom_upper = 0.5 - k_domain / 2, 0.5 + k_domain / 2
    ax.fill_between(
        [-1, min(N, len(task_ids))],
        dom_lower,
        dom_upper,
        color=pal.LIGHT_PURPLE,
        alpha=0.25,
        label="Theory prediction range",
    )

    ticklabels = []
    corrects = outside_init = pred_outside = correct_ctrl = dom_corrects = 0

    for idx, task_id in enumerate(sorted(task_ids)):
        if idx >= N:
            break

        params = task_params_dict[task_id]
        ans = sorted(params["ctrl_ans"])
        normalize = normalize_func(normalization, ans, cutoff)

        try:
            ctrl_med = normalize(params["ctrl_meds"][3:])
            cons_med = normalize(params["cons_meds"][3:])
            final_median = normalize(params["final_median"])
        except Exception as e:
            print(f"Error normalizing task {task_id} in domain {dom}: {e}")
            continue

        # Task-level theory prediction (interval + confidence)

        # Percentile-length interval implied by c
        k = params["k"]
        lower, upper = 0.5 - k / 2, 0.5 + k / 2

        # Correctness accounting
        if lower <= final_median <= upper:
            corrects += 1

        if cons_med[0] < lower or cons_med[0] > upper:
            outside_init += 1
            if lower <= final_median <= upper:
                pred_outside += 1

        if dom_lower <= final_median <= dom_upper:
            dom_corrects += 1

        if min(ctrl_med) <= final_median <= max(ctrl_med):
            correct_ctrl += 1

        x = idx

        # Plot theory interval (from predict_task) as a thick vertical segment
        ax.vlines(x, lower, upper, color="gray", linewidth=5, alpha=0.3)

        # Plot control median trajectory 
        xvals_ctrl = np.linspace(x - 0.5, x, len(ctrl_med))

        ax.plot(
            xvals_ctrl,
            ctrl_med,
            "-",
            color=pal.CONTROL,
            alpha=0.7,
            linewidth=0.7,
            label="Control" if idx == 0 else "",
        )

        # Plot consensus median trajectory
        xvals_cons = np.linspace(x - 0.5, x, len(cons_med))
        ax.plot(
            xvals_cons,
            cons_med,
            "-",
            color=pal.CONSENSUS,
            alpha=0.7,
            linewidth=0.7,
            label="Social influence" if idx == 0 else "",
        )

        # Correct answer marker (not log-transformed)
        ax.plot(
            x,
            normalize(params["correct"]),
            "*",
            color="#0C031B",
            alpha=0.7,
            markersize=7,
            label="Correct" if idx == 0 else "",
        )

        # Final median marker (not log-transformed): hollow if outside domain band
        is_correct = dom_lower <= final_median <= dom_upper
        ax.plot(
            x,
            final_median,
            "o",
            markerfacecolor="none" if not is_correct else pal.CONSENSUS,
            markeredgecolor=pal.CONSENSUS,
            alpha=0.7,
            markersize=7,
        )

        # Annotate c near the top of the interval
        ax.text(
            x+0.15,
            min(upper, 0.9) + 0.02,
            f"{params['c']:.2f}",
            fontsize=8,
            va="bottom",
            ha="center",
            rotation=45,
        )

        ticklabels.append(str(task_id) if dom != "calories" else get_short_prompt(task_id))

    # Reference line
    if normalization == "perc":
        ax.hlines(
            0.5, -0.5, min(N, len(task_ids)) - 0.5,
            linestyles="--", color="lightgray", linewidth=1, alpha=0.5
        )

    # Axes and labels
    ax.set_ylim(0, 1)
    ax.set_xlim(-1, min(N, len(task_ids)) - 0.5)
    ax.set_ylabel(
        f"Normalized Answer", fontsize=13
    )
    ax.set_xticks(range(min(N, len(task_ids))))
    ax.set_xticklabels(ticklabels[:N], rotation=45, ha="right", fontsize=13)
    # ax.set_xlabel("Task ID" if dom != "calories" else "Prompt")

    ax.legend()
    plt.grid(False)
    plt.tight_layout()

    if saveto:
        fig.savefig(saveto, dpi=300, bbox_inches="tight")
    if plot:
        plt.show()
    return fig

def boxplot_domains(normalization='perc1_1', 
                    plot_final_median=True, plot_correct=False, plot_text=False,
                    ax=None,
                    task_params_dict=TASK_PARAMS_DICT,
                    c_per_domain=C_PER_DOMAIN,):
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4))
    
    ax.plot([0, 21], [0.5, 0.5], '--', color='lightgray', linewidth=1, alpha=0.5)
    w = 0.5
    cs, stds = [], []
    for (dom, idx) in ORDERED_DOMAINS.items():
        task_ids = df[df['domain_name'] == dom]['task_id'].unique()
        c = c_per_domain[dom]
        k = min(1, c/(1 - c + 1e-6))
        L, U = 1/2 - k/2, 1/2 + k/2
        ax.bar(idx, U - L, bottom=L, facecolor=pal.PREDICTION, edgecolor="#560598FF", 
               alpha=0.3, width=w, label='prediction range' if idx == 0 else "")

        meds = []
        for task_id in task_ids:
            params = task_params_dict[task_id]
            ans = sorted(params['ctrl_ans'])
            normalize = normalize_func(normalization, ans)
            try:
                final_median = normalize(params['final_median'])
                correct = normalize(params['correct'])
                # plot final median
                if plot_final_median:
                    ax.scatter(idx - w/2 + np.random.random() * w, final_median, marker='o', 
                            edgecolor=pal.CONSENSUS, facecolor='none' if not (L <= final_median <= U) else pal.CONSENSUS,
                            alpha=0.8, s=20)
                # plot correct answer as a black x
                if plot_correct:
                    ax.scatter(idx - w/2 + np.random.random() * w, correct, marker='x', 
                            color='black', alpha=0.6, s=20)
            except Exception as e:
                print(f"Error normalizing task {task_id} in domain {dom}: {e}")
                continue
            meds.append(final_median)

        cs.append(c)
        # stds.append(np.std(meds, ddof=1))
        stds.append(sum((m - np.mean(meds))**2 for m in meds) / len(meds))
        if plot_text:
           ax.text(idx, 1.02, f"{np.std(meds):.2f}", fontsize=8, ha='center', va='bottom')

    print("Correlation between domain-level c and median std dev:", np.corrcoef(cs, stds)[0,1])
    # regression line for p-value
    slope, intercept, r_value, p_value, std_err = linregress(cs, stds)
    print(f"Regression line: std = {slope:.2f} * c + {intercept:.2f}, p-value = {p_value:.4f}, r^2 = {r_value**2:.4f}")

    ax.set_xticks(list(ORDERED_DOMAINS.values()))
    ax.set_xticklabels([x.replace('_', ' ') for x in ORDERED_DOMAINS.keys()], rotation=45, ha='right', fontsize=12)

    ax.set_ylabel(f"Normalized Answer Value")
    ax.set_ylim(0, 1)
    ax.set_xlim(0.5, len(ORDERED_DOMAINS)+0.5)
    plt.tight_layout()


def plot_domain_boxplot(
    full_results_by_domain,
    *,
    title="Bootstrap p-values per Domain",
    ylabel="p-value",
    logy=False,
    path=None,
    ax=None,
):
    """
    full_results_by_domain: dict like {domain: {task_id: p_value, ...}, ...}
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10,4))
    else:
        fig = ax.figure

    # order domains
    domains = list(ORDERED_DOMAINS.keys())

    # gather data
    data = []
    labels = []
    for d in domains:
        vals = list(full_results_by_domain[d].values())
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        if len(vals) == 0:
            continue
        data.append(vals)
        labels.append(d.replace("_", " "))

    # significance threshold line
    ax.hlines(0.05, xmin=0.5, xmax=len(data)+0.5, colors='darkred', linestyles="dashed", 
              label="Significance Threshold (0.05)", alpha=0.7)


    # boxplot 
    bp = ax.boxplot(
    data,
    tick_labels=labels,
    patch_artist=True,
    boxprops=dict(facecolor="#A4DBF4C1", edgecolor="#0E5FB5B4", alpha=0.3),
    medianprops=dict(color="black", linewidth=2),
    whiskerprops=dict(color="gray", linewidth=1.5),
    capprops=dict(color="gray", linewidth=1.5),
    flierprops=dict(marker="x", markerfacecolor="gray", markeredgecolor="gray", markersize=3, alpha=0.7),
    meanprops=dict(marker="o", markerfacecolor="white", markeredgecolor="black"),
    showmeans=False,
    )

    for w in bp["whiskers"]:
        w.set_visible(False)
    for c in bp["caps"]:
        c.set_visible(False)

    # overlay all points except fliers
    for i, vals in enumerate(data, start=1):          # box positions are 1..N
        # x = np.random.normal(i, 0.06, size=len(vals)) # jitter around the box center
        # ax.scatter(x, vals, s=12, alpha=0.5, linewidths=0)
        keep, out, lo, hi = non_fliers(vals, whis=1.5)
        x = np.random.normal(i, 0.06, size=len(keep))  # jitter
        ax.scatter(x, keep, s=12, alpha=0.5, linewidths=0)


    if logy:
        ax.set_yscale("log")
        ax.set_ylim(bottom=max(1e-6, min(min(d) for d in data if len(d) > 0) * 0.8))

    legend_handles = [
    Patch(color="#6FC9E0", alpha=0.3, label="25th–75th percentile"),
    plt.Line2D([0], [0], color="black", linewidth=1.5, label="Median"),
    plt.Line2D([0], [0], color="darkred", linestyle="dashed", label="Significance Threshold (0.05)", alpha=0.7),
    ]

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelsize=10)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(handles=legend_handles, loc="upper left", frameon=True)
    fig.tight_layout()

    if path is not None:
        fig.savefig(path, dpi=300, bbox_inches="tight")

    return ax

def condition_differences_full(func1, func2,
                               color1="black", color2="navy", diff_color=pal.COLOR_DIFF,
                               label1="Control median", label2="Control mean",
                               ylabel1="percentile score", ylabel2="difference in percentile score",
                               axis_mods=None, ax=None,
                               saveto=None):
    
    if ax is None:
        f, ax = plt.subplots(2, 1, figsize=(9,6), sharex=True)
    else:
        f = ax[0].figure    

    domain_names = list(ORDERED_DOMAINS.keys())
    x = [3*i for i in range(len(domain_names))]

    myboxplot(x=x, vals=domain_names,
            func=func1,
            xlabels=None, ax=ax[0], box_color=color1, dots_colors=color1, label=label1)
    myboxplot(x=np.array(x) + 0.8, vals=domain_names,
            func=func2,
            xlabels=None, ax=ax[0], box_color=color2, dots_colors=color2, ylabel=ylabel1, label=label2)

    myboxplot(x=np.array(x) + 0.4, vals=domain_names,
            func=lambda d: np.array(func2(d)) - np.array(func1(d)),
            xlabels=[d.replace("_", " ") for d in domain_names], ax=ax[1], box_color=diff_color, dots_colors=diff_color, show_zero_line=True, ylabel=ylabel2,
            label="Difference", mark_means=False)

    if axis_mods is not None:
        axis_mods(ax)
    plt.tight_layout()
    if saveto is not None:
        plt.savefig(saveto, dpi=300)
        plt.show()

