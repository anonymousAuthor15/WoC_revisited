"""Compare matched experimental percentile scores and cached simulation MSEs."""

import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import palette as pal


COMBINATIONS = [
    ("control", "median"), ("control", "mean"),
    ("consensus", "median"), ("consensus", "mean"),
    ("consensus_fix", "median"),
]
LABELS = [f"{condition.replace('_', ' ').capitalize()} {statistic}"
          for condition, statistic in COMBINATIONS]

# Same condition/statistic colors as simulations.py's MSE curves.
CONDITION_COLORS = {
    "Control median": pal.CONTROL,
    "Control mean": pal.CONTROL_MEAN,
    "Control gmean": pal.CONTROL_GMEAN,
    "Consensus median": pal.CONSENSUS,
    "Consensus mean": pal.CONSENSUS_MEAN,
    "Consensus fix median": pal.CONSENSUS_FIX,
}


def _method_label(condition, statistic, separator=""):
    condition_initials = {"control": "C", "consensus": "H", "consensus_fix": "F"}
    statistic_initials = {"mean": "M", "median": "Md"}
    return condition_initials[condition] + separator + statistic_initials[statistic]


def plot_mse_decomposition_grid(domains=None, *, N=5000, results_dir=None, saveto=None,
                                horizontal=False, method_colors=False, method_separator="",
                                ylabel=None):
    """Plot cached domain-level squared bias, variance, and MSE in a 5×4 grid.

    By default, domains follow the project's saved domain order. Pass an iterable
    of up to 20 domain names to select or reorder the panels. Each panel has a
    zero-based error axis scaled to that domain. Set horizontal=True for horizontal
    bars. Set method_colors=True to color squared bias by method and identify
    the methods in the legend. Returns the figure and axes in a dict.
    """
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    from matplotlib.transforms import ScaledTranslation

    src = Path(__file__).resolve().parent
    if domains is None:
        with (src / "auxiliary" / "ordered_domains.json").open(encoding="utf-8") as file:
            domain_ranks = json.load(file)
        domains = sorted(domain_ranks, key=domain_ranks.get)
    else:
        domains = list(domains)
    if not 1 <= len(domains) <= 20 or len(set(domains)) != len(domains):
        raise ValueError("Provide one to twenty distinct domains")
    results_dir = Path(results_dir) if results_dir is not None else src / "data" / "evaluation_results"

    methods = [
        ("control", "mean"), ("consensus", "mean"), ("control", "median"),
        ("consensus_fix", "median"), ("consensus", "median"),
    ]
    ticks = [_method_label(condition, statistic, method_separator)
             for condition, statistic in methods]
    columns = ["bias2", "variance"]
    results = []
    for domain in domains:
        cache = results_dir / domain / f"mse_split_N{N}.pkl"
        summary = pd.read_pickle(cache).set_index(["condition", "statistic"])
        results.append(summary.loc[methods, columns].to_numpy(dtype=float))

    bias_color = "#8494D1"
    variance_style = dict(facecolor=pal.CONSENSUS, edgecolor="none", linewidth=0)
    legend_handles = [Patch(facecolor=bias_color, edgecolor="none", label="Bias²")]
    if method_colors:
        labels_by_method = dict(zip(COMBINATIONS, LABELS))
        bias_color = [
            tuple(.5 * channel + .5 for channel in to_rgb(CONDITION_COLORS[labels_by_method[method]]))
            for method in methods
        ]
        variance_style = dict(facecolor="#6A7F9B", edgecolor="#384B65", linewidth=.55)
        legend_handles = [
            Patch(facecolor=color, edgecolor="none", label=label)
            for color, label in zip(bias_color, (
                "Control mean", "Historical mean", "Control median",
                "Corrected median", "Historical median",
            ))
        ]
    legend_handles.append(Patch(label="Variance", **variance_style))
    positions = np.arange(len(methods))
    fig, axes = plt.subplots(5, 4, figsize=(10.6, 9.3) if horizontal else (14, 10.3), sharey=horizontal)

    legend_alignment = "center" if method_colors else "center right"
    fig.legend(handles=legend_handles, loc=legend_alignment,
               bbox_to_anchor=(.5 if method_colors else .98, .984),
               ncols=len(legend_handles), frameon=False)

    label_average_mse = horizontal and not method_colors
    if label_average_mse:
        fig.supxlabel("Average MSE", fontsize=17)
    if ylabel is not None:
        fig.supylabel(ylabel)

    for i, (ax, domain, values) in enumerate(zip(axes.flat, domains, results)):
        bias2, variance = values.T
        if horizontal:
            ax.barh(positions, bias2, height=.56, color=bias_color, linewidth=0)
            variance_bars = ax.barh(positions, variance, left=bias2, height=.56, **variance_style)
            ax.set_ylim(len(methods) - .5, -.5)
            ax.set_xlim(left=0)
            ax.set_yticks([] if method_colors else positions, [] if method_colors else ticks)
            ax.tick_params(axis="x", length=0, labelsize=9)
            error_axis = ax.xaxis
        else:
            ax.bar(positions, bias2, width=.38, color=bias_color, linewidth=0)
            variance_bars = ax.bar(positions, variance, bottom=bias2, width=.38, **variance_style)
            ax.set_xlim(-.5, len(methods) - .5)
            ax.set_ylim(bottom=0)
            if method_colors:
                ax.set_xticks([])
            else:
                ax.set_xticks(positions, ticks, fontsize=9, rotation=45, ha="right", rotation_mode="anchor")
            ax.tick_params(axis="x", length=0, pad=6, labelbottom=i + 4 >= len(domains))
            error_axis = ax.yaxis
        if method_colors:
            for bar in variance_bars:
                # Keep the centered edge stroke inside the segment.
                bar.set_clip_path(bar)
        title = domain.replace("_", " ").lower()
        ax.set_title(title, fontsize=14)
        error_axis.set_major_locator(MaxNLocator(nbins=4))
        formatter = ScalarFormatter(useOffset=False, useMathText=True if label_average_mse else None)
        formatter.set_powerlimits((-3, 4))
        error_axis.set_major_formatter(formatter)
        if label_average_mse:
            offset = error_axis.get_offset_text()
            offset.set(fontsize=6, ha="right", va="center")
            offset.set_transform(
                offset.get_transform() + ScaledTranslation(0, 8 / 72, fig.dpi_scale_trans)
            )
        ax.tick_params(axis="y", length=0, labelsize=14 if horizontal else 13)
        ax.set_axisbelow(True)
        ax.grid(False, axis="x")
        if not horizontal:
            ax.grid(axis="y", alpha=.3)

    for ax in axes.flat[len(domains):]:
        ax.set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, .965), pad=.6, w_pad=.65, h_pad=.55)
    if saveto is not None:
        path = Path(saveto)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    return {"figure": fig, "axes": axes}


def plot_task_optimality_grid(mse, task_domains, *, domain_order=None,
                             title="Best condition per task", saveto=None, atol=1e-12,
                             ve_arrow=False):
    """Stack tasks by task ID within each domain; blank cells are padding.

    Return the grid plus an ID lookup: row positions refer to different tasks
    in each domain. Only complete, finite comparisons can have a winner.
    """
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch

    if mse.empty or mse.index.duplicated().any() or mse.columns.duplicated().any():
        raise ValueError("Require nonempty MSE data with unique tasks and conditions")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    domains = pd.Series(task_domains).reindex(mse.index)
    if domains.isna().any():
        raise ValueError("Every task must have a domain")
    available = list(pd.unique(domains))
    order = available if domain_order is None else [d for d in dict.fromkeys(domain_order) if d in available]
    order += [d for d in available if d not in order]
    groups = {d: sorted(domains.index[domains == d]) for d in order}
    height = max(map(len, groups.values()))
    labels = list(mse.columns) + ["Tied best", "Incomplete results"]
    colors = [CONDITION_COLORS[label.capitalize()] for label in mse.columns]
    colors += ["#bdbdbd", "#333333"]
    grid = np.full((height, len(order)), np.nan)
    task_lookup = pd.DataFrame(index=pd.RangeIndex(1, height + 1, name="Task within domain"),
                               columns=order, dtype=object)
    winners = []
    for col, domain in enumerate(order):
        for row, task_id in enumerate(groups[domain]):
            values = mse.loc[task_id].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                code = len(mse.columns) + 1
            else:
                best = np.flatnonzero(np.abs(values - values.min()) <= atol)
                code = int(best[0]) if len(best) == 1 else len(mse.columns)
            grid[row, col] = code
            task_lookup.iloc[row, col] = task_id
            winners.append({"task_id": task_id, "domain": domain,
                            "row": row + 1, "best_condition": labels[code]})
    cmap = ListedColormap(colors)
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(max(8, len(order) * .45), max(5, height * .20)),
                           constrained_layout=True)
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap,
              norm=BoundaryNorm(np.arange(len(labels) + 1) - .5, len(labels)),
              aspect="equal", interpolation="nearest", origin="upper")
    ax.set_xticks(np.arange(len(order)), [str(d).replace('_', ' ') for d in order],
                  rotation=60, ha="right", fontsize=8)
    # Image row zero is task 1, so task 5 is centered at coordinate 4.
    task_ticks = np.arange(5, height + 1, 5)
    ax.set_yticks(task_ticks - 1, task_ticks)
    ax.set_xticks(np.arange(-.5, len(order), 1), minor=True)
    ax.set_yticks(np.arange(-.5, height, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlabel("Domain")
    ax.set_ylabel("Task within domain (sorted by task ID)")
    ax.set_title(title, pad=42 if ve_arrow else 6)
    if ve_arrow:
        ax.annotate("", xy=(1, 1.025), xytext=(0, 1.025),
                    xycoords="axes fraction", annotation_clip=False,
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.5))
        ax.text(.5, 1.045, "Increasing variance (VE)", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=10)
    present_codes = set(grid[np.isfinite(grid)].astype(int))
    ax.legend(handles=[Patch(facecolor=color, label=label)
                       for code, (color, label) in enumerate(zip(colors, labels))
                       if code in present_codes],
              loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    if saveto is not None:
        path = Path(saveto)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    return {"figure": fig, "axes": ax, "grid": grid,
            "task_ids": task_lookup, "winners": pd.DataFrame(winners)}


def compare_conditions(scores, *, metric, title, saveto=None, atol=1e-12,
                       show_tables=True, heatmap_percentages=True,
                       heatmap_cmap="Blues", lower_triangle=False):
    """Compare conditions across matched tasks or domains.

    Use metric="percentile" to rank higher scores first or metric="mse" to
    rank lower errors first. The pie chart uses rows complete across all
    conditions. Pairwise counts use rows with finite scores for both
    conditions. Absolute differences up to atol are treated as ties.
    Set heatmap_percentages=False to display win counts. Use lower_triangle
    to show only comparisons below the diagonal.
    """
    if metric not in ("mse", "percentile"):
        raise ValueError('metric must be "mse" or "percentile"')
    higher_is_better = metric == "percentile"
    direction = 1 if higher_is_better else -1
    metric_label = "Percentile Score" if higher_is_better else "MSE"
    best_label = "Highest" if higher_is_better else "Lowest"
    comparison_label = "higher" if higher_is_better else "lower"

    scores = scores.astype(float).replace([np.inf, -np.inf], np.nan)
    if scores.columns.duplicated().any() or scores.index.duplicated().any():
        raise ValueError("Comparison rows and columns must be unique")
    if len(scores.columns) < 2 or atol < 0 or not np.isfinite(atol):
        raise ValueError("Require at least two conditions and finite atol >= 0")
    complete = scores.dropna()
    if complete.empty:
        raise ValueError("No complete rows for an optimality pie chart")
    values = direction * complete.to_numpy()
    best = values.max(axis=1, keepdims=True) - values <= atol
    unique = best.sum(axis=1) == 1
    optimality = pd.Series((best & unique[:, None]).sum(axis=0),
                           index=scores.columns, name="count")
    optimality.loc["Tied best"] = int((~unique).sum())
    optimality = optimality.to_frame()
    optimality["percent"] = optimality["count"] / len(complete) * 100

    wins = pd.DataFrame(0, index=scores.columns, columns=scores.columns)
    win_percentages = pd.DataFrame(np.nan, index=scores.columns, columns=scores.columns)
    pairs = []
    for a, b in combinations(scores.columns, 2):
        matched = scores[[a, b]].dropna()
        difference = direction * (matched[a] - matched[b])
        a_wins = int((difference > atol).sum())
        b_wins = int((difference < -atol).sum())
        matched_count = len(matched)
        ties = matched_count - a_wins - b_wins
        a_win_percent = 100 * a_wins / matched_count
        b_win_percent = 100 * b_wins / matched_count
        wins.loc[a, b], wins.loc[b, a] = a_wins, b_wins
        win_percentages.loc[a, b], win_percentages.loc[b, a] = a_win_percent, b_win_percent
        pairs.append({"A": a, "B": b, "A wins": a_wins, "Ties": ties,
                      "B wins": b_wins, "Matched": matched_count, "A win %": a_win_percent})
    pairwise = pd.DataFrame(pairs)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    nonzero = optimality.loc[optimality["count"] > 0, "count"]
    colors = {label: CONDITION_COLORS[label.capitalize()] for label in scores.columns}
    colors["Tied best"] = "#bdbdbd"
    wedges, _, _ = axes[0].pie(nonzero, autopct="%1.1f%%", startangle=90,
                                colors=[colors[label] for label in nonzero.index])
    axes[0].legend(wedges, [f"{label}: {count}" for label, count in nonzero.items()],
                   loc="upper center", bbox_to_anchor=(0.5, -0.03), fontsize=8)
    axes[0].set_title(f"{best_label} {metric_label} ({len(complete)} complete cases)")
    if heatmap_percentages:
        heatmap_values = win_percentages.to_numpy()
        heatmap_max, title_suffix = 100, " (%)"
    else:
        heatmap_values = wins.to_numpy()
        heatmap_max, title_suffix = heatmap_values.max(), " (count)"
    if lower_triangle:
        hidden = np.triu(np.ones_like(heatmap_values, dtype=bool))
        heatmap_values = np.ma.array(heatmap_values, mask=hidden)
    axes[1].imshow(heatmap_values, cmap=heatmap_cmap, vmin=0, vmax=heatmap_max)
    axes[1].set_xticks(range(len(wins)), wins.columns, rotation=45, ha="right", fontsize=8)
    axes[1].set_yticks(range(len(wins)), wins.index, fontsize=8)
    for i, row in enumerate(heatmap_values):
        for j, value in enumerate(row):
            if lower_triangle and j >= i:
                continue
            if i == j:
                label = "—"
            else:
                label = f"{value:.1f}%" if heatmap_percentages else f"{value:d}"
            axes[1].text(j, i, label, ha="center", va="center",
                         color="white" if value > 0.7 * heatmap_max else "black")
    axes[1].set_title(f"Row has {comparison_label} {metric_label} than column{title_suffix}")
    fig.suptitle(title)
    if saveto is not None:
        path = Path(saveto)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    if show_tables:
        from IPython.display import display

        print(f"{title} ({len(complete)}/{len(scores)} complete cases for optimality). "
              f"An absolute {metric_label} difference of {atol:g} or less is a tie.")
        print("Optimality counts")
        display(optimality)
        print(f"Pairwise counts across matched rows ({comparison_label} {metric_label} wins)")
        display(pairwise)
    return {"scores": scores, "optimality": optimality, "pairwise": pairwise,
            "wins": wins, "win_percentages": win_percentages, "figure": fig, "axes": axes}


def plot_simulation_mse_heatmap(win_percentages, *, saveto=None):
    """Plot pairwise MSE win percentages with the simulation trajectory labels."""
    from matplotlib.patches import Rectangle

    methods = [
        ("control", "mean"), ("control", "median"), ("consensus", "mean"),
        ("consensus", "median"), ("consensus_fix", "median"),
    ]
    labels_by_method = dict(zip(COMBINATIONS, LABELS))
    score_labels = [labels_by_method[method] for method in methods]
    percentages = win_percentages.loc[score_labels, score_labels].to_numpy()
    condition_names = {"control": "control", "consensus": "historical", "consensus_fix": "corrected"}
    labels = [f"{condition_names[condition]}\n{statistic}" for condition, statistic in methods]
    cmap = plt.get_cmap("BuPu")
    fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=.02, h_pad=.02)

    for i in range(len(labels)):
        ax.add_patch(Rectangle((i - .5, i - .5), 1, 1, facecolor="#e8e8e8",
                               edgecolor="#8b799f", linewidth=.65, clip_on=False,
                               hatch="//", hatchcolor="#b8b8b8", hatch_linewidth=.5))

    for i, j in zip(*np.nonzero(~np.eye(len(labels), dtype=bool))):
        value = percentages[i, j]
        if not np.isfinite(value):
            continue
        if value <= 50:
            color_position = np.interp(value, [0, 20, 40, 50], [.04, .13, .39, .50])
        else:
            color_position = np.interp(value, [50, 54, 67, 78, 100], [.56, .60, .75, .89, .97])
        rgb = np.asarray(cmap(color_position)[:3])
        pale_rgb = 0.55 + 0.45 * rgb
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=pale_rgb,
                               edgecolor="#8b799f", linewidth=.65, clip_on=False))
        ax.text(j, i, f"{value:.1f}%", ha="center", va="center", fontsize=9)

    ax.set_xticks(range(len(labels)), labels, rotation=45,
                  ha="right", rotation_mode="anchor", multialignment="center")
    ax.set_yticks(range(len(labels)), labels, rotation=45,
                  ha="right", va="center", rotation_mode="anchor", multialignment="center")
    ax.tick_params(length=0, pad=2, labelsize=9)
    ax.tick_params(axis="y", pad=6)
    ax.set_xlim(-.5, len(labels) - .5)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.set_aspect("equal")
    ax.spines[:].set_visible(False)
    ax.grid(False)
    if saveto is not None:
        path = Path(saveto)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300)
    return {"figure": fig, "axes": ax}


def compare_simulation_mse(mse, *, title, saveto=None, atol=1e-12,
                           heatmap_percentages=True):
    """Compare conditions by lowest simulation MSE."""
    result = compare_conditions(mse, metric="mse", title=title, saveto=saveto, atol=atol,
                                heatmap_percentages=heatmap_percentages)
    return {"mse": result.pop("scores"), **result}


def compare_percentile_scores(percentiles, *, title, saveto=None, atol=1e-12,
                              heatmap_percentages=True):
    """Plot comparisons of conditions by highest percentile score."""
    compare_conditions(percentiles, metric="percentile", title=title,
                       saveto=saveto, atol=atol, show_tables=False,
                       heatmap_percentages=heatmap_percentages)
